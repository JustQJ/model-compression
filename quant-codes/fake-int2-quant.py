"""OSCAR INT2 KV cache 伪量化模拟（PyTorch reference，CPU 可跑）。

来自：https://github.com/FutureMLS-Lab/OSCAR.git

非对称仿射量化，4 电平（2 bit），实际量化到 {0,1,2,3}，每组一对 (scale, zero)，每组 128 维（默认部署配置）。

语义对齐 sglang-research 的 Triton kernel，三处关键细节：

1. 量化数学（kv_quant_kernels.py:207-214 / oscar_rotation_clip_int2_kv.py:163-177）::

       s = max(max - min, 1e-8) / 3     # 每组一对 (scale, zero)，非对称仿射，4 电平
       z = -min / s
       q = uint8(v / s + z + 0.5)       # 截断取整 == 正数 round-half-up，q ∈ {0,1,2,3}
       deq = (q - z) * s                # 反量化（kv_quant_kernels.py:96 oracle 同式）

2. clip 发生在 min/max 之前（oscar_rotation_clip_int2_kv.py:100-108）：
   每行 |x| 升序排序，取 floor(clip_ratio * n) 位置作阈值做对称 clamp。
   官方配置 K=0.96 / V=0.92。

3. 打包位序：byte j = q[j] | q[j+Q]<<2 | q[j+2Q]<<4 | q[j+3Q]<<6，Q = head_dim//4
   （4 个 crumb 来自跨距位置 d, d+Q, d+2Q, d+3Q，不是连续 4 维）。

分组约束与 kernel 一致（_can_use_triton_groupwise）：group_size 与 num_groups
均为 2 的幂，且 num_groups % 4 == 0，合法取值 {head_dim, head_dim/4, head_dim/8, ...}。
默认 group_size=128 且 head_dim=128 → num_groups=1 → 每 (token, head) 一对 scale/zero。

注：Lloyd-Max 变体（SGLANG_LLOYD_MAX=1）不在本模拟范围内。
"""

import torch


def sylvester_hadamard(head_dim: int) -> torch.Tensor:
    """递归 Sylvester Hadamard，与 rotation/compute_kv_rotation.py 的 build_hadamard 一致。"""
    H = torch.ones(1, 1)
    while H.shape[0] < head_dim:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0) / (2**0.5)
    assert H.shape[0] == head_dim, "head_dim 必须是 2 的幂"
    return H


def quantile_clip(xg: torch.Tensor, clip_ratio: float) -> torch.Tensor:
    """按组把 x 对称 clamp 到 |x| 的 floor(clip_ratio*group_size) 分位点。"""
    n = xg.shape[-1]
    idx = min(max(int(clip_ratio * n), 0), n - 1)
    thr = torch.sort(xg.abs(), dim=-1).values[..., idx : idx + 1]
    return xg.clamp(-thr, thr)


def fake_quant_int2(
    x: torch.Tensor,
    group_size: int | None = None,
    clip_ratio: float | None = None,
):
    """INT2 伪量化 round-trip。

    Args:
        x: [..., head_dim]，任意浮点 dtype。
        group_size: 沿 head_dim 的分组大小；None = head_dim（默认部署配置 128）。
        clip_ratio: OSCAR clip 分位比（K 用 0.96，V 用 0.92）；None 关闭。

    Returns:
        (x_deq, meta)：x_deq 与 x 同 shape/dtype；meta 含 scale/zero/q。
    """
    orig_shape, orig_dtype = x.shape, x.dtype
    head_dim = x.shape[-1]
    if group_size is None:
        group_size = head_dim
    assert head_dim % group_size == 0
    num_groups = head_dim // group_size
    assert num_groups == 1 or (
        num_groups % 4 == 0
        and num_groups & (num_groups - 1) == 0
        and group_size & (group_size - 1) == 0
    ), "num_groups/group_size 需为 2 的幂且 num_groups % 4 == 0"

    xg = x.to(torch.float32).reshape(*orig_shape[:-1], num_groups, group_size)

    if clip_ratio is not None and clip_ratio > 0:
        xg = quantile_clip(xg, clip_ratio)

    g_min = xg.amin(dim=-1, keepdim=True)
    g_max = xg.amax(dim=-1, keepdim=True)
    scale = (g_max - g_min).clamp_min(1e-8) / 3.0
    zero = -g_min / scale

    q = torch.floor(xg / scale + zero + 0.5).clamp_(0, 3).to(torch.uint8)

    x_deq = ((q.to(torch.float32) - zero) * scale).reshape(orig_shape)
    meta = {"scale": scale, "zero": zero, "q": q, "num_groups": num_groups}
    return x_deq.to(orig_dtype), meta


def pack_int2(q: torch.Tensor) -> torch.Tensor:
    """q: [..., head_dim] uint8(0..3) → [..., head_dim//4] packed bytes（跨距位序）。"""
    *lead, head_dim = q.shape
    Q = head_dim // 4
    q0, q1, q2, q3 = q.reshape(*lead, 4, Q).unbind(dim=-2)
    return q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)


def unpack_int2(packed: torch.Tensor) -> torch.Tensor:
    """pack_int2 的逆操作，验证位序与存储路径一致。"""
    *lead, Q = packed.shape
    q0 = packed & 0x03
    q1 = (packed >> 2) & 0x03
    q2 = (packed >> 4) & 0x03
    q3 = (packed >> 6) & 0x03
    return torch.stack([q0, q1, q2, q3], dim=-2).reshape(*lead, Q * 4)


def sqnr(x: torch.Tensor, y: torch.Tensor) -> float:
    err = (x.float() - y.float()).pow(2).sum()
    return (10 * torch.log10(x.float().pow(2).sum() / err.clamp_min(1e-30))).item()


def main():
    torch.manual_seed(0)
    head_dim, num_kv_heads, num_tokens = 128, 8, 64

    # 合成带离群通道的 K（模拟 post-RoPE K 的重尾分布）
    x = torch.randn(num_tokens, num_kv_heads, head_dim)
    x = x * torch.empty(1, 1, head_dim).log_normal_(mean=0.0, std=1.2)
    H = sylvester_hadamard(head_dim)

    print(f"shape={tuple(x.shape)}  head_dim={head_dim}  group=128 (per-token-per-head)\n")

    for name, rot in [("无旋转", None), ("Hadamard 旋转", H)]:
        xr = x if rot is None else x @ rot
        for tag, clip in [("no clip", None), ("clip=0.96 (K)", 0.96)]:
            deq, meta = fake_quant_int2(xr, clip_ratio=clip)
            if rot is not None:
                deq = deq @ rot.T
            print(f"{name:<12} {tag:<16} SQNR = {sqnr(x, deq):6.2f} dB")

    # 打包验证
    _, meta = fake_quant_int2(x, clip_ratio=0.96)
    q, scale = meta["q"], meta["scale"]
    assert (unpack_int2(pack_int2(q)) == q).all(), "pack/unpack 不可逆"
    assert q.min() >= 0 and q.max() <= 3

    packed = pack_int2(q)
    bpe = 2 + 2 * 4 * 8 / head_dim  # 2 bit 数据 + fp32 scale/zero 摊到每组
    print(f"\npacked bytes/token/head: {packed.shape[-1]}  ≈{bpe:.2f} bit/elem（fp32 scale+zero）")


if __name__ == "__main__":
    main()
