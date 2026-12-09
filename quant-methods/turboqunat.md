# TurboQuant 原理、码本生成与 vLLM Ascend TQ4 实现

> 更新时间：2026-08-30  
> 分析对象：[TurboQuant 论文](https://arxiv.org/abs/2504.19874)、[vLLM `centroids.py`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/turboquant/centroids.py)、[vLLM Ascend PR #14715](https://github.com/vllm-project/vllm-ascend/pull/14715)（本地提交 `c091dbe36`）。  
> 本文重点讨论 `d=512, b=4` 的 MSE 码本，以及 PR 中 MLA latent KV Cache 的实际 TQ4 数据流。

## 1. 结论先行

1. TurboQuant 的核心不是“训练一个业务数据码本”，而是先把任意向量归一化并随机旋转，使旋转后每个坐标服从一个与输入数据无关的球面坐标分布，然后对每个坐标使用预计算的 Lloyd-Max 最优标量量化器。
2. 论文的精确坐标分布是球面单坐标的 Beta 型分布；高维时可近似为 `N(0, 1/d)`。vLLM 上游 `centroids.py` 使用后者，本文的“论文精确码本”使用前者。两者的 Lloyd-Max 框架相同。
3. vLLM Ascend PR #14715 不是论文完整的 `TurboQuant_prod`：它只使用 4-bit MSE 码本，没有 QJL 残差；旋转使用固定 signed Hadamard，而不是通过高斯矩阵 QR 得到的 Haar 随机旋转。
4. PR 当前 16 个中心是硬编码数据，Python 压缩侧与 AscendC SFA 解码侧各保存一份。PR 和提交信息没有给出生成脚本或来源；由于数据并非严格奇对称，它不可能是当前对称 Lloyd-Max 求解器未经处理的直接输出。
5. 在精确 `d=512` 球面分布下，当前 PR 码本的理论 MSE 只比精确 Lloyd-Max 高约 `0.0365%`，实际已经非常接近最优。
6. 奇五次拟合的理论 MSE 比最优值高 `0.1696%`，奇三次高 `1.9340%`。奇五次更适合作为消除 Gather 的候选；但必须同时修改编码阈值和解码函数，并做端到端精度与 NPU 性能验证。

## 2. 论文中的实际原理

### 2.1 为什么先做随机旋转

设原始向量为 \(v\in\mathbb{R}^d\)，先保存其 L2 范数：

$$
r=\|v\|_2,\qquad x=\frac{v}{r}.
$$

对单位向量乘随机正交矩阵 \(\Pi\)：

$$
y=\Pi x.
$$

因为 \(\Pi\) 是正交矩阵，所以范数和内积保持不变：

$$
\|y\|_2=1,\qquad
\langle \Pi x,\Pi z\rangle=\langle x,z\rangle.
$$

当 \(\Pi\) 是随机旋转时，无论输入 \(x\) 原来如何分布，\(y\) 都可视为单位球面 \(\mathbb S^{d-1}\) 上的随机点。这样就把数据相关、可能带离群值的坐标分布，变成已知且各向同性的坐标分布，因此无需用模型校准集训练 codebook。

### 2.2 旋转后单坐标的精确分布

单位球面随机点任一坐标的概率密度为：

$$
f_d(t)=
\frac{\Gamma(d/2)}{\sqrt{\pi}\,\Gamma((d-1)/2)}
(1-t^2)^{(d-3)/2},
\qquad -1\le t\le1.
$$

它是对称的 Beta 型分布，满足：

$$
\mathbb E[t]=0,\qquad
\operatorname{Var}(t)=\frac1d.
$$

当维度较大时：

$$
f_d(t)\approx\mathcal N(0,1/d).
$$

对 `d=512`，标准差为：

$$
\sigma=\frac1{\sqrt{512}}\approx0.04419417.
$$

这解释了为什么 4-bit codebook 的最外侧中心大约为 `±0.12`，而不是接近 `±1`。

### 2.3 Lloyd-Max 如何生成中心

给定 \(b\) bit，共有：

$$
L=2^b
$$

个有序中心 \(c_0,\ldots,c_{L-1}\)。最小化单坐标均方误差：

$$
J(c)=
\sum_{i=0}^{L-1}
\int_{e_i}^{e_{i+1}}(t-c_i)^2f_d(t)\,dt.
$$

Lloyd-Max 反复应用两个条件。

最近邻/Voronoi 条件：

$$
e_{i+1}=\frac{c_i+c_{i+1}}2.
$$

质心条件：

$$
c_i=
\frac{\int_{e_i}^{e_{i+1}}t f_d(t)\,dt}
{\int_{e_i}^{e_{i+1}}f_d(t)\,dt}.
$$

即：先用相邻中心的中点更新量化边界，再把每个中心更新为对应区间的条件均值，直到收敛。它等价于一维连续 k-means。

因为 \(f_d(t)\) 是严格偶函数，理论最优 codebook 必须满足奇对称：

$$
c_i=-c_{L-1-i}.
$$

### 2.4 编码和解码

编码阶段：

$$
i_j=\arg\min_i|y_j-c_i|.
$$

每个坐标只保存 \(b\) bit 的索引。解码阶段查表：

$$
\hat y_j=c_{i_j},
$$

再恢复范数和原始基：

$$
\hat v=r\Pi^T\hat y.
$$

论文还讨论了索引熵编码，但 4-bit 场景平均只从约 4 bit 降到约 3.8 bit，收益有限，因此论文主实现没有采用。

### 2.5 `TurboQuant_mse` 与 `TurboQuant_prod` 必须区分

论文给出两条不同目标的路径：

- `TurboQuant_mse`：全部 bit 用于 Lloyd-Max 坐标量化，最小化向量重构 MSE。
- `TurboQuant_prod`：先用 `b-1` bit 的 MSE 量化，再对残差使用 1-bit QJL，并保存残差范数，以获得无偏内积估计。

MSE 最优并不代表内积估计无偏。例如低 bit 下，直接用 MSE 码本会产生乘性偏差；QJL 残差阶段用于修正这个问题。

PR #14715 当前实现的是第一类的 4-bit 码本路径，没有 QJL residual，因此应称为“TQ4 MSE-style KV latent quantization”，不能宣称实现了论文完整的无偏内积算法。

## 3. 几组 codebook 的生成方式

### 3.1 论文精确球面 Lloyd-Max

本文的“论文精确”数据使用：

- `d=512`；
- `b=4`，即 16 个中心；
- 精确球面坐标密度 \(f_{512}(t)\)；
- 边界为相邻中心中点；
- 分母用 Beta 分布积分，分子使用精确一阶矩；
- 迭代到严格收敛。

一阶矩可以写成：

$$
\int_a^b t f_d(t)\,dt=
\frac{C_d}{d-1}
\left[(1-a^2)^{(d-1)/2}-(1-b^2)^{(d-1)/2}\right],
$$

其中：

$$
C_d=\frac{\Gamma(d/2)}{\sqrt\pi\Gamma((d-1)/2)}.
$$

这组数据最贴合论文中给出的精确分布和优化问题。

### 3.2 vLLM 上游 `centroids.py`

vLLM 当前实现使用高斯近似：

$$
f(t)=\mathcal N(0,1/d).
$$

其具体方法为：

1. 在 `[-3.5σ, 3.5σ]` 内均匀初始化 16 个中心；
2. 边界取相邻中心中点；
3. 两端积分边界设为 `[-10.5σ, 10.5σ]`，近似整个高斯支撑；
4. 每个区间使用 200 段梯形积分计算零阶矩和一阶矩；
5. 默认最多迭代 200 次，目标容差 `1e-10`；
6. 使用 `lru_cache` 缓存 `(d,bits)` 对应的结果。

算法骨架仍然是 Lloyd-Max，区别只是把精确球面分布替换成高斯近似，并使用有限精度数值积分。

在 `d=512, bits=4` 下，默认 200 次会触达迭代上限，最后一次最大中心变化约 `8.93e-7`，尚未达到 `1e-10`；但最终量化 MSE 已经非常接近最优。

### 3.3 当前 vLLM Ascend PR #14715

当前 PR 没有运行时计算中心，而是直接硬编码 `TURBOQUANT_CENTROIDS_512`。相同的逻辑码本同时存在于：

- `vllm_ascend/attention/tq_latent_store.py`：压缩侧使用；
- `turbo_quant_sparse_flash_attention_service_vector_mla.h`：SFA 解码侧使用；
- 单元测试和 E2E 测试：检查两侧一致性。

PR 描述、代码注释和提交 `c091dbe36` 都没有提供这 16 个数的生成脚本、数据集或算法参数，因此当前只能确认“实际使用了什么”，不能确认“最初由什么程序生成”。

它不严格奇对称：

$$
\max_i|c_i+c_{15-i}|=0.0005349.
$$

所以它不是由对称分布、对称初始化的 Lloyd-Max 求解器未经后处理直接输出的。可能来源包括有限样本拟合、外部实现、数值/格式处理或人工拷贝，但在缺少证据时不应把任何一种可能性写成确定结论。

### 3.4 奇五次函数约束码本

为了尝试消除 SFA 反量化中的 16 项 Gather，令逻辑索引：

$$
x_i=\frac{i-7.5}{7.5}=\frac{2i-15}{15},
\qquad i=0,\ldots,15.
$$

约束 codebook 为奇五次函数：

$$
c_i=a_1x_i+a_3x_i^3+a_5x_i^5.
$$

不是对 16 个中心做普通最小二乘，而是直接在精确 `d=512` 球面分布下最小化量化 MSE：每组参数生成中心，以相邻中心中点作为边界，再计算完整积分目标。

得到：

$$
\boxed{
c_i=x_i\left(
0.086950439628226+
x_i^2\left(0.002436762306334+0.030624636376183x_i^2\right)
\right)
}
$$

Horner/FMA 计算大致需要 2 次普通乘法和 2 次 FMA。

### 3.5 奇三次函数约束码本

同样直接最小化精确分布上的量化 MSE，但限制为：

$$
c_i=a_1x_i+a_3x_i^3.
$$

得到：

$$
\boxed{
c_i=x_i\left(
0.079671034754348+0.038715772395231x_i^2
\right)
}
$$

Horner/FMA 计算大致需要 2 次普通乘法和 1 次 FMA。它比奇五次少一次 FMA，但拟合自由度明显不足。

### 3.6 奇三次/奇五次的受约束 Lloyd-Max 求解方法

这里的“拟合”不是先生成 16 个精确中心，再对中心做普通最小二乘。真正优化的目标仍然是连续输入分布上的量化 MSE，只是把 16 个自由中心限制在同一条奇多项式曲线上。

对每个逻辑索引定义：

$$
x_i=\frac{2i-15}{15}.
$$

奇三次和奇五次的基向量分别为：

$$
\phi_i^{(3)}=[x_i,x_i^3]^T,
$$

$$
\phi_i^{(5)}=[x_i,x_i^3,x_i^5]^T.
$$

令待求系数为 \(\theta\)，则中心统一写成：

$$
c_i=\phi_i^T\theta.
$$

求解采用“边界更新 + 系数更新”的交替迭代。

第一步，根据当前多项式中心更新 Voronoi 边界：

$$
e_0=-1,\qquad
e_{16}=1,\qquad
e_{i+1}=\frac{c_i+c_{i+1}}2.
$$

第二步，在边界固定时，定义每个桶的概率质量和一阶矩：

$$
P_i=\int_{e_i}^{e_{i+1}}f_{512}(t)\,dt,
$$

$$
M_i=\int_{e_i}^{e_{i+1}}t f_{512}(t)\,dt.
$$

固定边界后的目标函数为：

$$
J(\theta)=
\sum_i\int_{e_i}^{e_{i+1}}
(t-\phi_i^T\theta)^2f_{512}(t)\,dt.
$$

它对 \(\theta\) 是严格的二次函数。令梯度为零即可得到一个很小的正规方程：

$$
A\theta=g,
$$

其中：

$$
A=\sum_iP_i\phi_i\phi_i^T,
\qquad
g=\sum_iM_i\phi_i.
$$

奇三次只需求解 `2×2` 线性系统，奇五次只需求解 `3×3` 线性系统。用新系数重新计算 16 个中心和 15 个边界，重复上述步骤直到中心或系数变化小于容差。这是 Lloyd-Max 在“中心必须位于奇多项式曲线”约束下的对应形式。

可复现求解代码如下。计算使用 fp64；只有最终部署常量才转成 fp32。

```python
import math

import numpy as np
from scipy.special import betainc, gammaln


def solve_odd_poly_codebook(d: int = 512, bits: int = 4,
                            degree: int = 5,
                            max_iter: int = 5000,
                            tol: float = 1e-15):
    assert degree in (3, 5)
    levels = 1 << bits
    logical_i = np.arange(levels, dtype=np.float64)
    x = (2.0 * logical_i - (levels - 1)) / (levels - 1)
    powers = (1, 3) if degree == 3 else (1, 3, 5)
    phi = np.stack([x**p for p in powers], axis=1)  # [16, 2/3]

    beta_b = (d - 1.0) / 2.0
    log_c = gammaln(d / 2.0) - 0.5 * math.log(math.pi) - gammaln(beta_b)
    density_c = math.exp(log_c)

    def cdf(t):
        # F(t) for C_d * (1-t^2)^((d-3)/2), t in [-1, 1].
        if t <= -1.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        half_mass = 0.5 * betainc(0.5, beta_b, t * t)
        return 0.5 + half_mass if t >= 0.0 else 0.5 - half_mass

    def first_moment(a, b):
        # Integral_a^b t*f_d(t) dt; use the analytic antiderivative.
        pa = max(0.0, 1.0 - a * a) ** beta_b
        pb = max(0.0, 1.0 - b * b) ** beta_b
        return density_c * (pa - pb) / (d - 1.0)

    # A symmetric monotone initialization; it only selects the basin of the
    # constrained Lloyd iteration and is not the final fitting objective.
    sigma = 1.0 / math.sqrt(d)
    lo, hi = -3.5 * sigma, 3.5 * sigma
    initial_centers = lo + (hi - lo) * (logical_i + 0.5) / levels
    theta = np.linalg.lstsq(phi, initial_centers, rcond=None)[0]

    for iteration in range(max_iter):
        centers = phi @ theta
        assert np.all(np.diff(centers) > 0), "centers must stay ordered"
        edges = np.concatenate(([-1.0],
                                0.5 * (centers[:-1] + centers[1:]),
                                [1.0]))

        prob = np.array([cdf(edges[i + 1]) - cdf(edges[i])
                         for i in range(levels)])
        moment1 = np.array([first_moment(edges[i], edges[i + 1])
                            for i in range(levels)])

        normal = phi.T @ (prob[:, None] * phi)
        rhs = phi.T @ moment1
        new_theta = np.linalg.solve(normal, rhs)
        new_centers = phi @ new_theta

        if np.max(np.abs(new_centers - centers)) < tol:
            theta = new_theta
            break
        theta = new_theta
    else:
        raise RuntimeError("constrained Lloyd-Max did not converge")

    return theta, phi @ theta


theta3, centroids3 = solve_odd_poly_codebook(degree=3)
theta5, centroids5 = solve_odd_poly_codebook(degree=5)
print(theta3)
print(theta5)
```

实现时还应对最终中心重新计算连续分布 MSE，而不能只报告“多项式中心与精确中心的点对点 RMSE”。两者不是同一个优化指标。

## 4. `d=512, b=4` 实际中心数据

下表中的“上游高斯”严格复现 vLLM `centroids.py` 的默认 200 次迭代；“当前 PR”是 PR #14715 的实际硬编码值。

| i | 论文精确 Lloyd-Max | vLLM 上游高斯 | 当前 PR #14715 | 奇五次 | 奇三次 |
|---:|---:|---:|---:|---:|---:|
| 0 | -0.12027615 | -0.12069085 | -0.12091285 | -0.12001184 | -0.11838681 |
| 1 | -0.09118138 | -0.09141331 | -0.09111122 | -0.09191707 | -0.09425076 |
| 2 | -0.07135594 | -0.07150095 | -0.07112455 | -0.07121963 | -0.07369378 |
| 3 | -0.05542423 | -0.05551927 | -0.05513602 | -0.05507798 | -0.05616523 |
| 4 | -0.04158786 | -0.04165072 | -0.04132067 | -0.04150232 | -0.04111449 |
| 5 | -0.02899017 | -0.02903027 | -0.02874970 | -0.02919976 | -0.02799093 |
| 6 | -0.01713103 | -0.01715343 | -0.01700489 | -0.01741938 | -0.01624393 |
| 7 | -0.00566854 | -0.00567575 | -0.00568677 | -0.00579746 | -0.00532287 |
| 8 | +0.00566854 | +0.00567575 | +0.00547294 | +0.00579746 | +0.00532287 |
| 9 | +0.01713103 | +0.01715343 | +0.01680406 | +0.01741938 | +0.01624393 |
| 10 | +0.02899017 | +0.02903027 | +0.02857605 | +0.02919976 | +0.02799093 |
| 11 | +0.04158786 | +0.04165072 | +0.04108622 | +0.04150232 | +0.04111449 |
| 12 | +0.05542423 | +0.05551927 | +0.05492980 | +0.05507798 | +0.05616523 |
| 13 | +0.07135594 | +0.07150095 | +0.07101817 | +0.07121963 | +0.07369378 |
| 14 | +0.09118138 | +0.09141331 | +0.09115373 | +0.09191707 | +0.09425076 |
| 15 | +0.12027615 | +0.12069085 | +0.12037795 | +0.12001184 | +0.11838681 |

## 5. 理论误差对比

统一评估口径：

- 输入分布为精确 `d=512` 球面单坐标分布；
- 编码边界由各自中心的相邻中点得到；
- MSE 是对完整连续分布积分，不是有限校准样本统计；
- 向量 MSE 等于单坐标 MSE 乘 512，适用于单位范数输入。

| 码本 | 单坐标 MSE | 512 维向量 MSE | 相对精确 Lloyd-Max |
|---|---:|---:|---:|
| 论文精确 Lloyd-Max | `1.8465188694e-5` | `0.009454176611` | 基准 |
| vLLM 上游高斯（200 iter） | `1.8466085100e-5` | `0.009454635571` | `+0.004855%` |
| 当前 PR #14715 | `1.8471923919e-5` | `0.009457625046` | `+0.036475%` |
| 奇五次 | `1.8496504313e-5` | `0.009470210208` | `+0.169593%` |
| 奇三次 | `1.8822304892e-5` | `0.009637020105` | `+1.933997%` |

中心相对精确 Lloyd-Max 的几何误差：

| 码本 | 最大绝对中心误差 | 平均绝对中心误差 | 中心 RMSE |
|---|---:|---:|---:|
| vLLM 上游高斯 | `0.000414699` | `0.000127405` | `0.000180948` |
| 当前 PR #14715 | `0.000636698` | `0.000267405` | `0.000319214` |
| 奇五次 | `0.000735688` | `0.000274370` | `0.000335518` |
| 奇三次 | `0.003069383` | `0.001342869` | `0.001625358` |

由此可见：

- 高斯近似在 `d=512` 下非常准确；使用精确 Beta 分布的收益只有约 `0.0049%` MSE。
- 当前 PR 数据虽然来源未记录且略不对称，但理论 MSE 仍非常接近最优，不需要为了理论误差而急于替换。
- 奇五次牺牲约 `0.17%` 理论 MSE，可能换取去 Gather 的性能收益，是合理实验候选。
- 奇三次的额外 MSE 损失约为奇五次额外损失的 `11.4` 倍，只少一次 FMA，通常不是更好的精度—性能折中。

## 6. PR #14715 当前实际执行方式

### 6.1 压缩侧

对每个 512 维 MLA latent token：

1. 输入先经过 RMSNorm。
2. 使用固定随机符号和归一化 Sylvester Hadamard 构造正交变换：

   $$
   \Pi=D H/\sqrt d.
   $$

   PR 使用 `numpy.random.default_rng(0)` 生成固定符号，因此是确定性 structured rotation，不是论文中每次通过高斯矩阵 QR 得到的 Haar 随机矩阵。
3. 计算旋转结果 `z = latent @ Π`。因为 \(\Pi\) 正交，\(\|z\|=\|latent\|\)。
4. CANN 压缩 kernel 计算逐 token 范数 \(r=\|z\|_2\)，再归一化 \(u=z/r\)。
5. 使用 15 个相邻中心中点，把 512 个坐标映射到最近中心索引。
6. 每个索引占 4 bit，两个索引打包为一个字节，共 `512 / 2 = 256` 字节。
7. 额外保存一个 fp16 范数，共 2 字节；基础 slot 对齐到 64 字节后为 320 字节。

对于非 512 维，Python 侧把码本缩放为：

$$
c^{(d)}=c^{(512)}\sqrt{512/d},
$$

对应坐标标准差 \(1/\sqrt d\) 的变化。但 PR 的 fused SFA tiling 当前固定要求 `kv_lora_rank=512`。

### 6.2 额外的逐 token 重构范数校正

若量化索引对应的码本向量为 \(\hat u\)，其范数通常不严格等于 1。PR 计算：

$$
s_t=\frac{\|latent\|_2}{\|\hat u\|_2}.
$$

其中 \(\|\hat u\|_2\) 通过 256 项 byte LUT 求和得到；LUT 的每个条目保存两个 nibble 对应中心平方和。

因此最终重构：

$$
\hat z=s_t\hat u
$$

具有与原 latent 接近的相同 L2 范数。这是 PR 实现增加的 per-vector norm correction，和论文最简单的“保存原范数后直接乘码本”路径并不完全相同。

为让 `[512 latent + 64 RoPE]` 整行可以使用同一个 scale，写入 Cache 前还会把 RoPE 部分预除以 \(s_t\)。最终 fused slot 为：

$$
256\text{ B TQ4 latent}+128\text{ B BF16 RoPE}+2\text{ B fp16 scale}=386\text{ B}.
$$

### 6.3 SFA 反量化侧

`Tq4DequantRows()` 当前的主要步骤是：

1. 从离散 Paged KV Cache 中将选中的 sparse block/token 合并到连续 UB buffer；
2. 把打包 int4 通过硬件 Cast 解包为 signed int4 值 `[-8,7]`；
3. 转换为 Gather byte offset；
4. 从 UB 中的 16 项 fp32 codebook Gather 出反量化值；
5. Cast 为 BF16，交给后续 Cube matmul；
6. 逐 token scale 不在 512 宽反量化结果上逐行乘，而是在 score/P 路径按列施加，减少一次宽向量 Muls。

SFA 中的码本在 `InitBuffers()` 时一次性写入持久 UB，并不是每个 tile 从 GM 重载。其物理顺序不是逻辑索引 `0..15`，而是：

```text
[c8, c9, ..., c15, c0, c1, ..., c7]
```

原因是 packed nibble 被硬件解释为 signed int4；这个旋转顺序让 `signed_nibble + 8` 可以直接作为 Gather 索引。任何新码本或多项式实现都必须保持相同的逻辑索引映射。

### 6.4 当前数据一致性风险

当前同一 codebook 至少以两种形式维护：

- Python 逻辑升序 `[c0,...,c15]`，用于压缩阈值和 LUT；
- AscendC 旋转顺序 `[c8,...,c15,c0,...,c7]`，用于 signed-int4 Gather。

如果只修改其中一侧，会产生 encoder/decoder 不匹配。现有测试能够发现部分不一致，但长期更稳妥的方案是由单一源生成 Python/C++ 常量，或让 SFA codebook 通过统一输入传入。

## 7. 多项式替换 Gather 时的正确实验方式

不能只把 `Tq4DequantRows()` 的 Gather 替换为奇三次/奇五次，而继续让压缩侧使用当前 PR codebook。正确实验必须同时完成：

1. 压缩侧使用多项式生成的 16 个中心及其 15 个边界；
2. `_LUTSQ` 使用同一组多项式中心重新生成；
3. SFA 解码侧根据完全相同的逻辑索引计算多项式；
4. 保持 signed-int4 到逻辑索引的映射一致；
5. 更新所有 codebook 一致性测试；
6. 分别测量压缩 kernel、`MergeKv/Tq4DequantRows` 和完整 SFA；
7. 做 latent MSE、attention output 误差、模型困惑度/长上下文任务验证。

### 7.1 压缩侧使用同一多项式码本

压缩 kernel 已经通过输入 `centroids` 计算 15 个中点边界，因此不需要把多项式塞进压缩热路径。只要在 Python 侧生成同一组 16 个中心，压缩侧仍然使用查边界和 nibble pack，SFA 解码侧才使用多项式代替 Gather。

```python
def _odd_poly_centroids(degree: int) -> np.ndarray:
    i = np.arange(16, dtype=np.float64)
    x = (2.0 * i - 15.0) / 15.0
    x2 = x * x

    if degree == 3:
        y = x * (0.079671034754348 + 0.038715772395231 * x2)
    elif degree == 5:
        y = x * (
            0.086950439628226
            + x2 * (0.002436762306334 + 0.030624636376183 * x2)
        )
    else:
        raise ValueError(f"unsupported odd polynomial degree: {degree}")
    return y.astype(np.float32)


# 二选一；压缩侧、LUTSQ 和 SFA 解码侧必须使用同一 degree。
TURBOQUANT_CENTROIDS_512 = _odd_poly_centroids(degree=5)
```

`_LUTSQ` 本来就是从 `TURBOQUANT_CENTROIDS_512` 构造，所以会自动同步更新。相关测试应直接比较 Python 生成值和 AscendC 多项式对 16 个逻辑索引的输出。

### 7.2 signed-int4 到多项式自变量的映射

当前硬件 Cast 把 packed nibble 解释为 signed int4：

```text
逻辑索引 i :  0  1 ... 7   8   9 ... 15
signed 值 k :  0  1 ... 7  -8  -7 ... -1
```

因此不能直接把 signed 值 `k` 当作多项式索引。必须先恢复逻辑索引：

$$
i=k+16\cdot\mathbf 1[k<0],
$$

再计算：

$$
x=\frac{2i-15}{15}.
$$

等价的分段形式为：

$$
x=
\begin{cases}
(2k-15)/15,&k\ge0,\\
(2k+17)/15,&k<0.
\end{cases}
$$

这个符号修正不能省略，否则索引 8～15 会被映射到完全错误的负半轴。

### 7.3 `Tq4DequantRows()` 中替换 Gather 的 AscendC 计算代码

下面代码替换当前函数中从 `Adds(..., 8)`、`Muls(..., 4)`、`Cast(idxI, ...)` 到 `Gather(...)` 的部分。它保留现有 int4 解包，并在 fp32 中计算多项式。

先把 scratch 布局调整为：

```cpp
constexpr uint32_t WORK_BYTE_OFF = 0;
constexpr uint32_t WORK_BYTES = CHUNK_ELEMS * sizeof(float);       // x / final y
constexpr uint32_t SHALF_BYTE_OFF = WORK_BYTE_OFF + WORK_BYTES;
constexpr uint32_t SHALF_BYTES = CHUNK_ELEMS * sizeof(half);       // signed k / logical i
constexpr uint32_t X2_BYTE_OFF = SHALF_BYTE_OFF + SHALF_BYTES;
constexpr uint32_t X2_BYTES = CHUNK_ELEMS * sizeof(float);         // x^2
constexpr uint32_t POLY_BYTE_OFF = X2_BYTE_OFF + X2_BYTES;
constexpr uint32_t POLY_BYTES = CHUNK_ELEMS * sizeof(float);       // Horner temporary
constexpr uint32_t MASK_BYTE_OFF = POLY_BYTE_OFF + POLY_BYTES;
constexpr uint32_t MASK_BYTES = (CHUNK_ELEMS + 7U) / 8U;

static_assert(MASK_BYTE_OFF + MASK_BYTES <= ConstInfo::BUFFER_SIZE_BYTE_32K,
              "TQ4 polynomial dequant scratch exceeds inputBuff2");

LocalTensor<float> workBase = inputBuff2.Get<float>()[WORK_BYTE_OFF / sizeof(float)];
LocalTensor<half> sHalfBase = inputBuff2.Get<half>()[SHALF_BYTE_OFF / sizeof(half)];
LocalTensor<float> x2Base = inputBuff2.Get<float>()[X2_BYTE_OFF / sizeof(float)];
LocalTensor<float> polyBase = inputBuff2.Get<float>()[POLY_BYTE_OFF / sizeof(float)];
LocalTensor<uint8_t> signMask = inputBuff2.Get<uint8_t>()[MASK_BYTE_OFF];
```

然后加入一个可在编译期选择三次或五次的计算函数：

```cpp
enum class Tq4PolyDegree : uint8_t {
    CUBIC = 3,
    QUINTIC = 5,
};

template <Tq4PolyDegree DEGREE>
__aicore__ inline void EvalTq4OddPolynomial(LocalTensor<half> signedNibble,
                                            LocalTensor<float> output,
                                            LocalTensor<float> x2,
                                            LocalTensor<float> polyTmp,
                                            LocalTensor<uint8_t> signMask,
                                            uint32_t count)
{
    // logical i = k + (k < 0 ? 16 : 0)
    CompareScalar(signMask, signedNibble, static_cast<half>(0.0f),
                  CMPMODE::LT, count);
    PipeBarrier<PIPE_V>();
    Cast(output, signedNibble, RoundMode::CAST_NONE, count); // fp32 signed k
    PipeBarrier<PIPE_V>();
    Duplicate(x2, 16.0f, count); // temporarily used as logical offset
    PipeBarrier<PIPE_V>();
    Select(x2, signMask, x2, 0.0f,
           SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    PipeBarrier<PIPE_V>();
    Add(output, output, x2, count);
    PipeBarrier<PIPE_V>();

    // Compute x in fp32 so it matches the Python-generated encoder codebook.
    // x = (2*i - 15)/15 = i*(2/15) - 1
    Muls(output, output, 2.0f / 15.0f, count);
    PipeBarrier<PIPE_V>();
    Adds(output, output, -1.0f, count);
    PipeBarrier<PIPE_V>();

    Mul(x2, output, output, count); // x2 = x*x
    PipeBarrier<PIPE_V>();

    if constexpr (DEGREE == Tq4PolyDegree::CUBIC) {
        // y = x * (a1 + a3*x2)
        Muls(polyTmp, x2, 0.038715772395231f, count);
        PipeBarrier<PIPE_V>();
        Adds(polyTmp, polyTmp, 0.079671034754348f, count);
        PipeBarrier<PIPE_V>();
    } else {
        // y = x * (a1 + x2*(a3 + a5*x2))
        Muls(polyTmp, x2, 0.030624636376183f, count);
        PipeBarrier<PIPE_V>();
        Adds(polyTmp, polyTmp, 0.002436762306334f, count);
        PipeBarrier<PIPE_V>();
        Mul(polyTmp, polyTmp, x2, count);
        PipeBarrier<PIPE_V>();
        Adds(polyTmp, polyTmp, 0.086950439628226f, count);
        PipeBarrier<PIPE_V>();
    }

    Mul(output, output, polyTmp, count);
    PipeBarrier<PIPE_V>();
}
```

`Tq4DequantRows()` 循环中的核心调用变为：

```cpp
for (int32_t rr = 0; rr < cur; ++rr) {
    int32_t r = base + rr;
    Cast(sHalfBase[rr * HD], srcI4[r * ROW_BYTES * 2],
         RoundMode::CAST_NONE, HD); // int4b -> half, signed k in [-8, 7]
}
PipeBarrier<PIPE_V>();

// 生产候选：奇五次。做性能上限实验时改成 CUBIC。
EvalTq4OddPolynomial<Tq4PolyDegree::QUINTIC>(
    sHalfBase, workBase, x2Base, polyBase, signMask, cnt);

if constexpr (IsSameType<K_ROPE_T, bfloat16_t>::value) {
    Cast(dstB16[base * HD], workBase, RoundMode::CAST_RINT, cnt);
} else {
    Cast(dstB16[base * HD], workBase, RoundMode::CAST_ROUND, cnt);
}
PipeBarrier<PIPE_V>();
```

采用这条路径后可以删除：

- `idxI`、`idxU` scratch；
- `tq4CentBuf_`、`tq4Cent_`；
- `InitBuffers()` 中 16 次 `tq4Cent_.SetValue()`；
- 热路径中的 offset `Muls`、索引 Cast 和 Gather。

但会新增一次符号 Compare/Select、逻辑索引变换以及一条奇三次或奇五次 Horner 向量链。上面的代码是与当前 `Tq4DequantRows()` 数据布局对齐的实现草案，仍应在目标 CANN/AscendC 版本编译验证；尤其需要确认 `CompareScalar/Select` 的 mask 对齐要求和实际指令调度。

需要特别注意：去掉 Gather 不保证一定更快。Gather 的代价取决于 Ascend 向量流水和 UB 访问，而多项式会增加索引变换、fp32/bf16 运算和依赖链。最终选择应由 NPU profile 决定，而不是只按指令数量判断。

当前建议优先级：

1. 先保留当前码本，优化离散 KV CopyIn、MergeKv 布局和 Gather 调度；
2. 若 Gather 仍是主要瓶颈，优先实验奇五次；
3. 奇三次作为性能上限/精度下限对照组，不建议直接替换生产数据；
4. 同时加入“精确球面 Lloyd-Max”和“vLLM 高斯 Lloyd-Max”作为码本基线。

## 8. 参考资料

- [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874)
- [vLLM TurboQuant `centroids.py`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/turboquant/centroids.py)
- [vLLM Ascend PR #14715](https://github.com/vllm-project/vllm-ascend/pull/14715)
- PR 对应本地提交：`c091dbe36 feat(attention): add TurboQuant 4-bit MLA latent KV cache for SFA`
