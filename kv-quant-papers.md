# KV Cache 量化论文梳理

> 范围：KV Cache 低比特量化、混合精度、旋转/归一化、误差补偿、向量量化、低秩混合、稀疏索引及压缩域 Attention。

## 1. 背景：KV Cache 为什么需要量化

自回归解码会缓存历史 token 的 Key 和 Value，以避免每生成一个 token 都重新计算全部前缀。对标准注意力层，KV Cache 容量近似为：

$$
M_{KV}=2\times L\times B\times T\times H_{KV}\times D\times b,
$$

其中 2 对应 K/V，\(L\) 为层数，\(B\) 为 batch size，\(T\) 为上下文长度，\(H_{KV}\) 为 KV head 数，\(D\) 为 head dimension，\(b\) 为每个元素的字节数。它随 batch 和上下文长度线性增长，并在 decode 阶段被反复读取，因此同时构成显存容量与显存带宽瓶颈。

KV Cache 量化与权重量化存在四个根本差异：

1. **KV 是在线生成的。** 权重可以花很长时间离线搜索，KV 必须在每一步推理中快速编码。
2. **误差会进入后续生成闭环。** 当前 KV 的误差会影响 attention、下一个 token 以及后续新生成的 KV，因此长链推理可能出现累积误差。
3. **K 和 V 的作用不同。** K 参与 \(QK^T\)，误差会改变 softmax 路由；V 在 softmax 后被加权求和。因此两者通常不应机械地使用同一量化轴和同一位宽。
4. **算法压缩不等于系统加速。** 若 attention 前先把完整 INT2/INT4 Cache 物化回 BF16，容量会下降，但解码延迟未必下降。生产方案需要 fused dequantization、PagedAttention 布局及 continuous batching 支持。

## 2. 分类总览与阅读地图

本文使用五个彼此独立的维度描述论文，避免把“量化格式”“scale 粒度”和“精度分配策略”混为一谈：

1. **压缩表示**：均匀/非均匀标量、低精度浮点、向量码本、随机投影、低秩或学习型表示。
2. **量化粒度**：per-token、per-channel、per-head、per-block、RoPE pair，或完整 head vector。
3. **精度分配**：统一位宽，或按 token/channel/head/layer/query/语义角色动态分配。
4. **误差处理**：离群值保护、旋转/归一化、稀疏或低秩残差、score-space 修正。
5. **执行方式**：完整 Attention、稀疏 Indexer、压缩域 Attention，以及是否支持 PagedAttention。

### 2.1 按主要压缩表示分类

| 一级路线 | 二级类别 | 代表工作 | 关键区别 |
|---|---|---|---|
| 标量量化 | 规则 INT2/INT4 | KIVI、RotateKV、KVarN、InnerQ、SAW-INT4、JanusQuant、UltraQuant | 格式规则，最容易融合到 PagedAttention |
| 标量量化 | 非均匀码点/自适应量化 | KVQuant、QAQ、Block-GTQ | 精度更强，但有码本、位宽或离群值元数据 |
| 低精度浮点 | FP8 / MXFP4 / BFP | SnapMLA、DeepSeek-V3.2/V4、Harmonia | scale 语义和硬件路径不同于整数 QDQ |
| 混合精度 | token/channel/head/layer 分配 | MiKV、LogQuant、Kitty、MixKVQ、KVmix、RateQuant、RDKV、TriAxialKV | 重点是“谁值得更多 bit”，不是新量化格式 |
| 变换编码 | 旋转、归一化、角度/径向编码 | TurboQuant、TurboAngle、IsoQuant、OScaR、OSCAR、FibQuant、HQMQ、OCTOPUS | 先改变分布或几何，再执行低比特编码 |
| 向量量化 | 子向量/高维/残差 VQ | VecInfer、VQKV、GSRQ | 多个标量共享索引，可进入 sub-1-bit 区域 |
| 随机投影 | 二值 sketch / 压缩域内积 | QJL | 不以逐元素重构为目标，直接近似 Attention 内积 |
| 结构化压缩 | 低秩、谱分解、学习型 latent | GEAR、DeltaKV、eOptShrinkQ、JoLT | 结构主干与量化残差组合，增量维护更困难 |
| 稀疏检索 | 量化 Indexer / 自索引 KV | Self-Indexing KVCache、RaBitQCache、DeepSeek DSA/CSA | 必须区分 Indexer Cache 与真正参与 Attention 的 Main KV |
| 误差修正 | model-visible / score-space 恢复 | HeadQ、Local Distribution Restoration | 直接修正 logit、排序或局部分布，而非只降 KV MSE |

### 2.2 按研究目标快速定位

| 目标 | 建议优先阅读 | 原因 |
|---|---|---|
| 建立标量量化 baseline | KIVI → SAW-INT4 → InnerQ | 从 K/V 非对称轴走到硬件对齐与生产布局 |
| 极低比特 INT2 | KVQuant、RotateKV、OScaR、OSCAR、KVarN | 覆盖非均匀码点、旋转、token norm 与误差累积 |
| 动态 mixed-bit | MiKV、Kitty、MixKVQ、RateQuant、RDKV | 分别覆盖 token、channel、query、head 与 eviction 联合分配 |
| 向量量化/极限压缩 | VecInfer、VQKV、FibQuant、GSRQ | 从低维子向量到高维残差和 sub-1-bit |
| MLA / DSA / SFA | SnapMLA、RaBitQCache、Self-Indexing KVCache、DeepSeek-V3.2/V4 | 区分 Main KV、MLA latent Cache 和稀疏 Indexer |
| 真实 serving | SAW-INT4、InnerQ、Open-TQ-Metal、UltraQuant、SnapMLA | 明确讨论布局、scale pipeline 或 fused kernel |
| 长 CoT / Agent / 安全 | KVarN、TriAxialKV、Alignment Collapse | 关注误差累积、上下文角色和安全子空间 |

> **口径提醒：** per-token / per-channel 描述的是 scale、统计量或 bit 分配的共享粒度；VQ、QJL、MXFP4 不应直接套用这一分类。代码与系统成熟度也应与算法压缩率分开评价。

## 3. 代表论文时间线

| 首次公开 | 论文 | 代表路线 | 典型精度 |
|---|---|---|---|
| 2024-01-31 | KVQuant | 非均匀量化 + 稀疏离群值 + Pre-RoPE | 3-bit 为主，兼顾 2-bit |
| 2024-02-05 | KIVI | K/V 非对称量化轴 | INT2 |
| 2024-02-28 | MiKV / No Token Left Behind | token 重要性感知混合精度 | 高/低 bit 混合 |
| 2024-03-07 | QAQ | K/V 质量敏感度与自适应非均匀量化 | 自适应低 bit |
| 2024-03-08 | GEAR | 低比特主干 + 低秩误差 + 稀疏异常值 | 4-bit 近无损为主 |
| 2024-06-05 | QJL | JL 变换 + 1-bit sign sketch | 约 3 bit/元素总预算 |
| 2025-01-25 | RotateKV | 离群值感知旋转 + sink 保护 | INT2 |
| 2025-03-25 | LogQuant | 按距离对数稀疏保留 BF16 token | INT2 + BF16 混合 |
| 2025-04-28 | TurboQuant | 随机旋转 + 近最优标量量化 + 内积修正 | 2.5–3.5 bit/通道 |
| 2025-11-23 | Kitty | 动态通道精度提升 + page-centric 内核 | 接近 INT2 平均位宽 |
| 2025-12-22 | MixKVQ | query-aware 通道混合精度 | 约 2.3–2.7 effective bits |
| 2026-05-18 | OSCAR | attention covariance 感知的离线固定旋转 | INT2 |
| 2026-06-02 | KVarN | Hadamard + 双轴方差归一化 | INT2 |
| 2026-07-14 | JoLT | Partial Tucker + JL 旋转低比特残差 | 2–3× 压缩，混合 bit |

---

## 4. 核心论文逐篇说明

### 4.1 KVQuant（2024-01-31）

**论文：** [KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://arxiv.org/abs/2401.18079)（NeurIPS 2024）

KVQuant 的目标是在低于 4 bit 时仍准确表示 KV，并面向百万到千万 token 的极长上下文。它不是只改量化粒度，而是把分布变换、码本和离群值表示组合起来。

核心组件如下：

1. **Key per-channel quantization。** Key 的大值往往稳定集中于某些 feature channel；沿 token 方向为同一 channel 分组，可避免一个异常通道污染其他通道的 scale。
2. **Pre-RoPE Key quantization。** RoPE 会混合相邻通道并改变分布。KVQuant 在 RoPE 前确定 Key 的量化表示或统计量，使校准分布更稳定；使用时必须与 RoPE/attention 路径正确融合。
3. **Non-uniform datatype。** 不强制使用等间隔 INT 网格，而是依据校准分布和层敏感度构造非均匀离散值，更充分地利用少量量化状态。
4. **Per-vector dense-and-sparse。** 主体元素低比特量化，少量离群值以稀疏形式单独保存：

$$
X\approx Q_b(X)+S_{outlier}.
$$

论文报告 3-bit KV 在 WikiText-2/C4 上的 PPL 退化小于约 0.1，并提供定制 CUDA kernel。其优势是精度强、适合超长上下文；代价是非均匀码本、稀疏索引、Pre-RoPE 数据流和 kernel 都较复杂。2-bit 可以做，但通常比 3-bit 更依赖离群值保护。

### 4.2 KIVI（2024-02-05）

**论文：** [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)（ICML 2024）  
**代码：** [jy-yuan/KIVI](https://github.com/jy-yuan/KIVI)

KIVI 是 2-bit KV Cache 的基础工作之一。“Asymmetric”最重要的含义不是有无 zero point，而是 **K 和 V 使用不同量化方向**：

$$
K:\text{per-channel},\qquad V:\text{per-token}.
$$

原因是：

- K 的离群值更稳定地集中在固定通道，适合按 channel 跨 token 分组；
- V 的离群模式更依赖具体 token，适合在单个 token 内分组。

由于 K 的 per-channel 量化需要积累一段 token 后才能高效批量执行，KIVI 通常维护一个短的高精度 residual window；旧 token 批量转为 INT2。其优点是训练无关、结构简单、普通均匀 INT2 更利于 kernel；不足是最近窗口之外的远端关键 token 全部进入 INT2，而且复杂推理中 INT2 误差仍可能很大。

论文报告总峰值显存约降低 2.6×，可支持最高约 4× batch，并在其实现中获得约 2.35–3.47× 吞吐提升。它奠定了后续大量工作的基线结构。

### 4.3 MiKV / No Token Left Behind（2024-02-28）

**论文：** [No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization](https://arxiv.org/abs/2402.18096)

MiKV 针对 eviction 的不可逆风险：删除 KV 会彻底丢失上下文信息，并可能导致上下文遗忘、幻觉甚至安全行为变化。它保留所有 token，但使用重要性感知的混合精度：

$$
KV_i=\begin{cases}
Q_{high}(KV_i), & i\in\mathcal I,\\
Q_{low}(KV_i), & i\notin\mathcal I.
\end{cases}
$$

高重要性 token 使用较高位宽；本来会被 eviction 的 token 不再删除，而是以很低位宽保留少量信息。因此 MiKV 属于 **token-mixed precision**，而不是按 channel 混合。

它的重要认识是：即使“不重要”token 的高精度信息可以牺牲，彻底删除与保留低比特近似之间仍有明显差别。其限制是重要性判定和动态分区会引入运行时管理成本；若物理布局中高低精度 token 交错，还会破坏连续访存。

### 4.4 QAQ（2024-03-07）

**论文：** [QAQ: Quality Adaptive Quantization for LLM KV Cache](https://arxiv.org/abs/2403.04643)  
**代码：** [ClubieDong/KVCacheQuantization](https://github.com/ClubieDong/KVCacheQuantization)

QAQ 从理论和实验上强调 K、V 对量化误差的敏感度不同，提出分离的非均匀量化、专门的离群值处理和 attention-aware 质量估计。目标可写为：

$$
\min M_{KV}\quad\text{s.t.}\quad\Delta Quality\le\epsilon.
$$

与 KIVI 的固定 INT2 策略相比，QAQ 更倾向于根据质量约束自适应选择配置；与 KVQuant 相比，它更强调 quality-adaptive 决策，而不仅是拟合数值分布。论文报告最高约 10× KV 压缩且质量影响较小。

需要谨慎看待“10×”：实际压缩率取决于量化常数、异常值元数据、高精度残留和具体上下文长度。QAQ 的工程门槛也高于固定格式，因为非均匀量化与自适应配置较难映射到统一的 paged attention kernel。

### 4.5 GEAR（2024-03-08）

**论文：** [GEAR: An Efficient KV Cache Compression Recipe for Near-Lossless Generative Inference of LLM](https://arxiv.org/abs/2403.05527)  
**代码：** [HaoKang-Timmy/GEAR](https://github.com/HaoKang-Timmy/GEAR)

GEAR 不只优化量化器，而是显式修复量化残差。其表示为：

$$
X\approx Q_b(X)+L+S,
$$

其中：

- \(Q_b(X)\)：大多数元素的低比特主干；
- \(L\)：量化误差的低秩部分；
- \(S\)：少量大误差/离群值的稀疏补偿。

核心观察是量化误差并非完全独立同分布：一部分在 token/channel 维度上具有低秩结构，另一部分由少数异常元素主导。GEAR 因而属于 **量化后误差补偿** 路线。

论文主要展示近无损 4-bit 压缩，并报告最高约 2.38× 吞吐提升、2.29× 峰值显存下降。若压到 2-bit，低秩与稀疏补偿的成本会增加。其系统难点是在线维护低秩因子、稀疏项，并在 attention 内避免重建完整 BF16 KV。

### 4.6 QJL（2024-06-05）

**论文：** [QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead](https://arxiv.org/abs/2406.03482)  
**代码：** [amirzandieh/QJL](https://github.com/amirzandieh/QJL)

QJL 使用 Johnson–Lindenstrauss 随机投影后进行 1-bit sign quantization。与普通分组量化需要保存 scale/zero point 不同，sign sketch 可减少量化常数的元数据开销。

它并不要求先恢复原向量，而是构造非对称内积估计器：一侧保存量化 JL sketch，另一侧执行未量化 JL 变换，以近似原始内积。目标是直接服务于 attention 中的点积，而不是最小化逐元素 MSE。

论文将总体存储预算做到约 3 bit/元素，并报告超过 5× KV 内存下降且精度基本保持。其价值在于建立了“**压缩表示直接估计内积**”的路线；限制是需要专用点积 kernel，而且 softmax 对 K 的内积偏差非常敏感，理论无偏不等于单次 attention routing 无失真。

### 4.7 RotateKV（2025-01-25）

**论文：** [RotateKV: Accurate and Robust 2-Bit KV Cache Quantization for LLMs via Outlier-Aware Adaptive Rotations](https://arxiv.org/abs/2501.16383)（IJCAI 2025）

RotateKV 的目标是在 INT2 下消除 KV 中的极端通道。核心是量化前旋转：

$$
X'=HPX,
$$

其中 \(P\) 是离群值感知的通道重排，\(H\) 是 Walsh–Hadamard 旋转。固定 Hadamard 虽能扩散能量，但若多个离群通道落在同一旋转组，效果仍不理想；先重排再旋转可更均匀地分散异常值，同时保留 FWHT 的规则计算。

此外还有两个关键模块：

1. **Pre-RoPE grouped-head rotation。** 在 RoPE 前处理 Key，并跨 grouped heads 平滑离群值，避免任意旋转与 RoPE 不可交换的问题。
2. **Attention-sink-aware quantization。** 识别并保护 attention sink，防止 sink 的大激活在 INT2 下破坏 attention。

上文中的 `outlier-aware rotation` 不是另一篇论文，而是 RotateKV 的核心模块。论文报告 LLaMA-2-13B 的 2-bit KV 在 WikiText-2 上 PPL 增幅小于 0.3，GSM8K 退化小于约 1.7%，峰值内存下降约 3.97×，decode 加速约 2.32×。

RotateKV 的风险是旋转必须正确嵌入 Q/K/V 与 RoPE 数据流；若在线旋转或反旋转未与 kernel 融合，计算开销会抵消带宽收益。

### 4.8 LogQuant（2025-03-25）

**论文：** [LogQuant: Log-Distributed 2-Bit Quantization of KV Cache with Superior Accuracy Preservation](https://arxiv.org/abs/2503.19950)  
**代码：** [Concyclics/LogQuantKV](https://github.com/Concyclics/LogQuantKV)

LogQuant 的“Log”不是对数数值网格，而是 **按距离近似对数稀疏地分配 BF16 token**。其他 token 使用普通 INT2（论文实现基于 Quanto）。

设基本窗口为 \(W\)。高精度缓存增长到 \(3W\) 时，算法将较旧的前 \(2W\) 每隔一个保留，只留下 \(W\)，最近 \(W\) 全部保留；被筛掉的 token 转成 INT2。反复执行后：

- 最近 token 连续保持 BF16；
- 中距离约每隔 2 个保留一个 BF16；
- 更远位置经过多次筛选，间隔逐渐变为 4、8、16……

这比 KIVI 的单一 recent window 更能保护分散在远处的关键位置，但不会删除任何 token。它属于 **基于位置先验的 token 混合精度**。

论文报告相同压缩预算下，数学与代码任务相对 KIVI 有明显提升，最大 batch 约提高 60%，吞吐约提高 25%。但它并非完整 Cache 严格 2 bit；平均位宽为：

$$
b_{avg}=2+14\frac{R}{T},
$$

其中 \(R\) 为 BF16 token 数。上下文越长，平均位宽才越接近 2。当前实现的主要收益偏向容量与更大 batch，仍需要 fused INT2 PagedAttention 才能充分降低单请求延迟。

### 4.9 TurboQuant（2025-04-28）

**论文：** [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874)（ICLR 2026）

TurboQuant 是面向在线向量量化的通用方法，也重点应用于 KV Cache。它通过随机正交变换/快速旋转把向量能量均匀化，再对坐标做接近率失真最优的标量量化；同时可用 QJL 风格的额外 sketch 修正内积估计。

简化流程是：

$$
x\xrightarrow{R}Rx\xrightarrow{Q_b}\hat z,
$$

attention 时在旋转域中计算或使用修正后的内积估计。与大型向量码本不同，它不需要对每个在线 KV 向量做昂贵最近邻搜索，适合运行时编码。

论文报告 KV 在 3.5 bit/channel 时可达到质量中性，2.5 bit/channel 时只有轻微退化。其优势是理论率失真强、训练无关且可在线使用；限制是随机旋转、量化器和内积修正必须共同进入高性能 kernel。后续独立实现对不同简化版本的精度结论并不完全一致，因此部署时应以目标模型、长上下文和真实 fused kernel 重新验证。

### 4.10 Kitty（2025-11-23）

**论文：** [Kitty: Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost](https://arxiv.org/abs/2511.18643)  
**代码：** [Summer-Summer/Kitty](https://github.com/Summer-Summer/Kitty)

Kitty 发现 Key 的少量敏感 channel 是 INT2 精度崩溃的重要原因，提出 **Dynamic Channel-wise Precision Boost**：大部分 Key channel 保持 2-bit，少量高敏感 channel 提升到 4-bit；Value 采用更规则的低比特方案。

算法难点不是“给某些通道多两位”本身，而是混合精度会导致散乱读取、分支和 page layout 不规则。Kitty 将一个混合精度 Key page 分解为两个统一的 2-bit tensor，从而保持统一解码路径，并设计：

- page-centric KV layout；
- Triton-compatible page dequantization；
- 轻量运行时通道选择与调度。

它是 `channel-mixed precision` 的典型代表，同时具有较强的系统共同设计。论文报告 KV 内存接近 8× 缩减，允许最高约 8× batch，并在同一内存预算下获得约 2.1–4.1× 吞吐提升。注意这些收益很大程度来自扩大 batch；单请求收益仍取决于内核与带宽占比。

### 4.11 MixKVQ（2025-12-22）

**论文：** [MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning](https://arxiv.org/abs/2512.19206)（ACL 2026）  
**正式版本：** [ACL Anthology](https://aclanthology.org/2026.acl-long.326/)

MixKVQ 同样按 Key channel 分配混合精度，但比静态敏感度方案多考虑一个因素：当前 query 是否依赖该通道。其位宽决策可概括为：

$$
b_c=f(d_c,r_c(Q)),
$$

其中 \(d_c\) 表示通道自身的量化难度，\(r_c(Q)\) 表示该通道对当前 query 的相关性。关键 Key channel 保持较高精度，其他 channel 使用低 bit；Value 使用 per-token 量化。

它试图解决长 CoT 中“静态难量化通道”和“当前推理真正重要通道”并不完全相同的问题。论文报告约 2.3–2.7 effective bits 下接近全精度，并取得最高约 2.81× 吞吐提升。

其主要难点是 query-aware 决策发生在运行时。同一 page 或 channel 的精度若随 query 变化，会增加调度、元数据和 kernel 分支；生产部署需要确认这种动态性是否真的参与存储格式变化，还是只决定计算时的保护/恢复路径。

### 4.12 OSCAR（2026-05-18）

**论文：** [OSCAR: Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache Quantization](https://arxiv.org/abs/2605.17757)

OSCAR 认为普通 Hadamard 只是在数值上平滑离群值，却没有对齐 attention 实际敏感的方向。它离线估计 attention-aware covariance，从协方差谱结构导出固定旋转和 clipping threshold：

$$
R_l,\tau_l=g(\operatorname{Cov}_{attention,l}).
$$

固定旋转的好处是运行时无需根据 token 重新学习或搜索；attention-aware covariance 则让被保护的方向更接近下游 \(QK^T\) 和 \(PV\) 真正使用的子空间。

OSCAR 不止给算法，还设计 INT2 attention kernel，并强调与 paged KV cache、fused pipeline、SGLang/vLLM 兼容。论文在长达 32K 的 reasoning trace、128K RULER 以及 Qwen3/GLM-4.7 等模型上评估，并报告约 8× KV 内存下降、大 batch 下最高约 7× 吞吐、batch=1 decode 最高约 3× 加速。

它代表 2026 年从“分布平滑旋转”走向“任务/attention 几何感知旋转”的趋势。局限是需要有代表性的离线校准数据；协方差漂移时，固定旋转可能不再最优。

### 4.13 KVarN（2026-06-02）

**论文：** [KVarN: Variance-Normalized KV-Cache Quantization Mitigates Error Accumulation in Reasoning Tasks](https://arxiv.org/abs/2606.03458)  
**代码：** [huawei-csl/KVarN](https://github.com/huawei-csl/KVarN)

KVarN 直接研究自回归推理中的误差累积，而不是只在固定的 prefill Cache 上测量重构误差。论文发现，长推理中的主要问题之一是 token scale 估计错误：少量尺度偏差会随着后续 token 生成逐步放大。

方法由两部分组成：

1. Hadamard rotation，扩散离群能量；
2. 对 K/V 矩阵两个轴执行 dual-scaling variance normalization，纠正异常 token scale 与 channel scale。

因此它不是单纯的 per-token 或 per-channel，而是同时利用两个轴的方差信息，使量化前分布更稳定。方法 calibration-free，并提供 vLLM 实现。论文在 MATH-500、AIME24、HumanEval 等生成式任务上报告 2-bit SOTA。

KVarN 的研究意义是将评测重点从“单步 PPL/静态误差”转向“长 horizon 生成误差是否累积”。工程上则需要保证双尺度元数据和在线归一化的成本低于节省的 KV 带宽。

### 4.14 JoLT（2026-07-14）

**论文：** [A JoLT for the KV Cache: Near-Lossless KV Cache Compression via Joint Tucker and JL-Residual Allocation for LLMs](https://arxiv.org/abs/2607.12550)

JoLT 不把 KV 只视为二维矩阵，而是利用 head × token × feature 的三阶张量结构。它先做 partial Tucker decomposition，只压缩 token 和 feature 轴，保持 head/layer 结构；再将低秩截断残差进行 JL 旋转并低比特量化：

$$
X\approx X_{Tucker}+Q_b(RE).
$$

一个统一的拉格朗日对偶优化器在给定字节预算下联合分配：

- Tucker rank；
- residual bit-width；
- K 与 V 的不同预算；
- 不同 layer group 的预算。

它属于 **低秩主表示 + 低比特残差**，不能简单标记为固定 K2V2 或 K3V3。论文在 Mistral-7B-v0.3 和 LLaMA-2-13B 上报告 2–3× 近无损压缩；2× 时 K/V 相对 Frobenius 误差约 0.009/0.006。随机 SVD 版本 FlashJoLT 将压缩构建加速约 5–13×。

JoLT 当前最大的系统疑问是增量性：KV 每生成一个 token 都增长，而 Tucker 分解天然更适合批量张量。若每步需重建完整 KV 或频繁更新因子，容量收益可能无法转化为 TPOT 改善。因此它现阶段更像高质量表示框架，部署成熟度低于已经提供 fused paged attention kernel 的方案。

---

## 5. 横向对比

### 5.1 按“主要解决什么误差”分类

| 类别 | 代表论文 | 核心思想 | 主要代价 |
|---|---|---|---|
| 量化轴与粒度设计 | KIVI、KVQuant | K per-channel、V per-token，匹配不同分布 | 需要分离 K/V 数据流与 residual buffer |
| 非均匀网格与离群值显式保存 | KVQuant、QAQ | 非均匀 codebook；异常值 sparse 保留 | 码本、索引和 kernel 更复杂 |
| 量化前旋转/归一化 | RotateKV、TurboQuant、OSCAR、KVarN | 平滑离群值，或对齐 attention covariance | 旋转与尺度必须融合到在线 kernel |
| 量化后误差补偿 | GEAR、QJL、TurboQuant | 低秩/稀疏残差或内积 sketch 修正 | 附加表示与额外计算 |
| token 级混合精度 | MiKV、LogQuant | 重要或特定位置 token 保留高精度 | 高低精度 page 管理与不规则访问 |
| channel 级混合精度 | Kitty、MixKVQ | 敏感或 query-relevant Key channel 提升位宽 | 动态元数据、布局和分支 |
| 低秩—量化混合 | GEAR、JoLT | 结构信息用低秩表示，剩余误差低比特编码 | 在线增量更新和直接 attention 计算困难 |

### 5.2 按精度分配粒度分类

1. **固定统一位宽**：KIVI 的主体 INT2、RotateKV、OSCAR、KVarN。优点是数据布局规则，最容易做 fused kernel。
2. **按 token 混合**：MiKV 根据重要性，LogQuant 根据位置先验。适合保护远端关键信息，但 page 管理更复杂。
3. **按 channel 混合**：Kitty 根据通道敏感度，MixKVQ进一步引入 query relevance。更直接针对 Key 的离群通道。
4. **按 layer/K/V 联合分配**：QAQ、JoLT。理论上更接近全局率失真最优，但部署配置更多。

### 5.3 按是否需要校准分类

- **训练/校准无关或近似无关**：KIVI、MiKV、LogQuant、TurboQuant、KVarN。
- **需要离线校准统计**：KVQuant 的非均匀 datatype、RotateKV 的离群模式、OSCAR 的 attention covariance、部分 QAQ/MixKVQ 配置。
- **需要在线动态决策**：MiKV 的重要性、Kitty 的动态 precision boost、MixKVQ 的 query-aware relevance。
- **需要在线分解或增量更新研究**：JoLT；GEAR 的低秩误差维护也存在类似问题。

### 5.4 按系统成熟度分类

**较容易部署的规则格式：**

- KIVI：结构简单，是许多实现的基线；
- RotateKV/KVarN：若旋转和尺度已融合，可保持规则 INT2 数据；
- OSCAR：明确提供 paged KV/fused INT2 attention 方向；
- Kitty：专门解决 mixed-channel page layout 与 Triton 解码。

**算法精度强但系统复杂：**

- KVQuant：非均匀码本 + sparse outlier；
- QAQ：质量自适应配置；
- GEAR：quant + low-rank + sparse；
- QJL/TurboQuant：需要压缩域内积或修正 kernel；
- MixKVQ：query-aware 动态精度；
- JoLT：Tucker 因子和低比特残差的增量维护。

---

## 6. 技术演进脉络

这批论文大致形成以下演进路线：

1. **2024：先识别 K/V 分布不对称。** KVQuant、KIVI 证明 K per-channel 与 V per-token 是低 bit 的关键；MiKV、QAQ 开始探索非统一精度；GEAR、QJL开始从误差结构和内积估计角度补偿量化。
2. **2025：INT2 的核心转向离群值平滑与精度预算分配。** RotateKV 通过旋转解决通道离群值；LogQuant、Kitty、MixKVQ分别从位置、通道、query 三个角度决定“谁应该获得额外 bit”；TurboQuant从率失真理论设计在线向量量化。
3. **2026：关注长 CoT 误差累积、attention 几何和系统内核。** OSCAR用 attention covariance 定义旋转，KVarN针对自回归 token scale 漂移，JoLT则将低秩张量结构与低比特残差统一到预算分配问题中。

可以将当前高质量 INT2 KV Cache 的基本配方概括为：

$$
\boxed{
\text{K/V 非对称量化轴}
+\text{离群值旋转或归一化}
+\text{少量敏感 token/channel 高精度}
+\text{fused paged attention kernel}
}
$$

仅有第一个部分通常不足以保证复杂推理；只有前三个部分而没有最后的 fused kernel，则可能只节省容量、不降低 TPOT。

## 7. 研究与部署建议

### 如果目标是建立基础实现

阅读与实现顺序建议：

1. KIVI：理解 K/V 量化轴和 residual cache；
2. RotateKV：加入离群值旋转与 sink 保护；
3. KVarN 或 OSCAR：分别研究长推理方差漂移、attention-aware 固定旋转；
4. 在 vLLM/SGLang PagedAttention 中做 tile 内反量化，禁止物化完整 BF16 KV。

### 如果目标是复杂推理精度

- 优先比较 KVarN、OSCAR、MixKVQ、Kitty；
- 不只测 WikiText-2 PPL，应覆盖 MATH-500、AIME、HumanEval、长 CoT 和 64K/128K retrieval；
- 必须使用逐 token autoregressive generation 测试，不能只量化一次完整 prefill Cache；
- 观察错误是否随生成步数累计，并分别评估 K 与 V 的贡献。

### 如果目标是生产吞吐

需要同时报告：

- 完整模型端到端 tokens/s、TTFT、TPOT；
- batch=1 与内存受限最大 batch 两种场景；
- prefill、decode 分开计时；
- scale、zero point、稀疏索引、高精度残留后的真实平均 BPV；
- PagedAttention、continuous batching、CUDA Graph/ACL Graph 兼容性；
- 是否在 attention tile 内即时反量化。

## 8. 核心主线阶段小结

KV Cache 量化已经从“把所有 K/V 统一 round 到 INT2/INT4”发展为多维度共同设计：

- **K/V 的误差机理不同；**
- **离群值需要旋转、稀疏保存或方差归一化；**
- **不同 token、channel、layer 和 query 的精度价值不同；**
- **长 CoT 中必须控制跨时间步的误差累积；**
- **压缩格式必须与 PagedAttention kernel 共同设计。**

当前最实用的主线仍是规则 INT2/INT4 主干配合少量高精度保护；精度上限更高的低秩、稀疏残差、非均匀码本和 query-aware 方法，则需要进一步证明其在线编码成本、页式布局和端到端加速。

---

## 9. 扩展论文：2026 年新方向（2026-01-21—2026-07-21）

本节补充初版文档遗漏的近期工作。筛选标准是论文必须以 KV Cache 数值量化、混合精度分配、量化误差修正或压缩域 attention 为主要内容；纯 token eviction、纯 offloading 和只在背景中提到 KV 量化的论文不纳入主列表。

### 9.1 时间线与快速定位

| 首次公开/正式发表 | 论文 | 主要路线 | 推荐关注度 |
|---|---|---|---|
| 2026-02 | Quant VideoGen | 视频生成 2-bit KV + 渐进残差量化 | 专用领域 |
| 2026-02 | Harmonia | 4-bit mantissa BFP KV + 专用硬件 | 硬件研究 |
| 2026-02 | SnapMLA | MLA FP8 KV + RoPE-aware pipeline | 高 |
| 2026-02 | InnerQ | inner-dimension group quantization | 高 |
| 2026-03 | VQKV | training-free KV 向量量化 | 中高 |
| 2026-03 | TurboAngle | Hadamard 域角度量化 + layer boost | 高 |
| 2026-03 | IsoQuant | 硬件对齐 SO(4) 局部旋转 | 高 |
| 2026-04 | Don't Waste Bits! | 学习型 token 混合精度 | 中 |
| 2026-04/05 | eOptShrinkQ | 谱收缩低秩主干 + TurboQuant 残差 | 高 |
| 2026-04 | Open-TQ-Metal | Apple Silicon 压缩域 INT4 attention | 高（端侧） |
| 2026-04 | SAW-INT4 | system-aware INT4 + block Hadamard | 很高 |
| 2026-05 | HeadQ | score-space Key 误差修正 | 高 |
| 2026-05 | WindowQuant | 视觉窗口级混合精度 | 专用领域 |
| 2026-05 | RDKV | eviction 与量化统一率失真分配 | 很高 |
| 2026-05 | RateQuant | attention head 间最优 bit allocation | 很高 |
| 2026-05 | FibQuant | 径向—角度随机访问向量量化 | 很高 |
| 2026-05 | TriAxialKV | agent 三轴混合精度 | 高 |
| 2026-05 | OScaR | Token Norm Imbalance + canalized rotation | 很高 |
| 2026-05 | OCTOPUS | 三坐标八面体参数化量化 | 中高 |
| 2026-05 | HQMQ | Hurwitz 四元数乘法量化 | 中高 |
| 2026-06 | Alignment Collapse | KV 量化安全对齐退化与修复 | 很高 |
| 2026-06 | UltraQuant | agent workload 的 4-bit KV serving | 高 |
| 2026-06 | RoPE-Aware Bit Allocation | 按 RoPE frequency block 分配 Key bit | 很高 |
| 2026-06/07 | Local Distribution Restoration | top-K logit 局部分布修正 | 很高 |
| 2026-06 | RaBitQCache | 旋转二值代理分数 + Top-p retrieval | 高 |
| 2026-07 | GSRQ | Gain–Shape 残差 VQ，目标 sub-1-bit | 很高 |
| 2026-07 | TriRoute | attention/MoE/KV bit 联合路由 | 前沿探索 |
| 2026-07 | Fractal KV Archives | 量化索引流的无损随机访问归档 | 邻近方向 |
| 2026-07 | Regularize or Localize | 训练期直接塑造 KV 几何 | 前沿探索 |

### 9.2 通用 LLM 的低比特量化与旋转

#### 9.2.1 InnerQ

**论文：** [InnerQ: Hardware-Aware Tuning-Free Quantization of KV Cache for Large Language Models](https://arxiv.org/abs/2602.23200)

InnerQ 从 GPU 执行模式反推量化分组方式。它沿 KV 矩阵的 inner dimension 做 group-wise quantization，使一次反量化的数据可在向量—矩阵计算中被多个计算单元复用。相比只追求更小元素误差的量化器，它更强调分组方向、数据复用和 decode latency 的共同优化。

这项工作的价值在于提醒我们：per-token、per-channel 并不是唯一选择，量化轴还必须与 kernel 的 load、reuse 和 reduction 结构匹配。

#### 9.2.2 TurboAngle

**论文：** [TurboAngle: Near-Lossless KV Cache Compression via Uniform Angle Quantization](https://arxiv.org/abs/2603.27467)

TurboAngle 先用带随机符号的 Walsh–Hadamard 变换平滑 KV，然后将连续两个旋转后坐标看作单位圆上的方向，以角度而不是笛卡尔坐标进行均匀量化。它还提出 per-layer early boost，分别为模型中的关键 K/V 层提高码本大小。

这种表示直接利用旋转后二维向量的几何结构，并把 norm 与 direction 分开编码。论文报告约 3.28–3.67 angle bits/element 时，多数模型达到无损或近无损；实际总 BPV 还需计入 K/V norm。

#### 9.2.3 IsoQuant

**论文：** [IsoQuant: Hardware-Aligned SO(4) Isoclinic Rotations for LLM KV Cache Compression](https://arxiv.org/abs/2603.28430)

IsoQuant 使用四元数表达四维 SO(4) 等斜旋转，将 feature 每四维组成一个硬件友好小块。相比 dense random rotation，它降低存储和计算成本；相比三维 rotor，四维布局更适合 SIMD/vector lane。

它提供完整 SO(4) 的 Full 版本和只保留单个等斜因子的 Fast 版本，核心目标是在旋转平滑能力和在线编码成本之间取得更好的工程折中。

#### 9.2.4 SAW-INT4

**论文：** [SAW-INT4: System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving](https://arxiv.org/abs/2604.19157)

SAW-INT4 系统比较复杂 VQ、Hessian-aware 方法与规则 INT4 在真实 serving 约束下的收益，最终得到一个很务实的结论：token-wise INT4 配合 block-diagonal Hadamard rotation，在精度、页式布局、连续访存和 fused attention 之间具有更好的综合性价比。

作者将旋转、量化直接融合进 paged KV cache kernel，并报告相对普通 INT4 没有可测的额外端到端开销。这篇论文特别适合作为“算法指标不能脱离 serving layout”这一判断的系统证据。

#### 9.2.5 OScaR：注意不要与 OSCAR 混淆

**论文：** [OScaR: The Occam's Razor for Extreme KV Cache Quantization in LLMs and Beyond](https://arxiv.org/abs/2605.19660)

本论文的名称为 `OScaR`，不是前文的 `OSCAR: Offline Spectral Covariance-Aware Rotation`。OScaR 将极低比特误差的主要来源归结为 Token Norm Imbalance：同一 group 内不同 token 的范数差异会迫使共享量化参数覆盖过宽范围。

它提出 Omni-Scaled Canalized Rotation，通过简化旋转和尺度设计同时缓解 channel outlier 与 token norm imbalance。研究意义在于把“离群值”从单纯的 channel 最大值问题扩展到 token 范数不平衡问题。

#### 9.2.6 RoPE-Aware Bit Allocation

**论文：** [RoPE-Aware Bit Allocation for KV-Cache Quantization](https://arxiv.org/abs/2606.24033)

该工作指出，RoPE 后每个 Key 对未来 attention logit 的贡献可以按二维 frequency block 分解。不同 RoPE block 的能量不同，统一位宽会浪费 bit 或损害高敏感频段。

Block-GTQ 以每层、每个 KV head 的 RoPE block 能量为无标签敏感度，通过边际收益贪心分配整数位宽。它直接优化旋转位置编码下的 query-key logit 保真度，而不是把 Key 当成普通扁平向量。

### 9.3 率失真、混合精度与 model-visible error

#### 9.3.1 Don't Waste Bits!

**论文：** [Don't Waste Bits! Adaptive KV-Cache Quantization for Lightweight On-Device LLMs](https://arxiv.org/abs/2604.04722)

该方法训练一个轻量 controller，读取 token frequency、quality score、attention variance 和 entropy 等特征，在 decode 时为每个 token 选择 `{2, 4, 8, FP16}`。它是比 MiKV/LogQuant 更数据驱动的 token-mixed precision 方法。

论文主要在 SmolLM 135M–1.7B 上验证，适用于端侧小模型；对于 7B 以上模型和高并发 serving，controller 成本、混合 page 布局与 kernel 分支仍需要重新评估。

#### 9.3.2 RateQuant

**论文：** [RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory](https://arxiv.org/abs/2605.06675)

RateQuant 研究 attention head 之间的 mixed precision。它的重要发现是：不同 quantizer 的失真曲线衰减速度不同，不能用同一个经验公式分配 bit，否则可能产生 distortion-model mismatch，甚至比统一位宽更差。

方法先拟合目标 quantizer 的实际率失真曲线，再在总内存预算下为不同 head 求最优位宽。它很适合与 KIVI、RotateKV、TurboQuant 等不同量化器组合。

#### 9.3.3 RDKV

**论文：** [RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the KV Cache](https://arxiv.org/abs/2605.08317)

RDKV 将 eviction 视为给某个 token 或 channel 分配 0 bit，从而把“删哪些 KV”和“保留多少 bit”统一为一个率失真优化问题。其 distortion weight 来自压缩对 attention 计算的影响，而不是只用原始 KV MSE。

这比先 eviction、再对剩余 KV 统一量化更原则化；系统代价是位宽和保留状态更不规则，需要硬件友好的离散配置与 page 重排。

#### 9.3.4 HeadQ

**论文：** [HeadQ: Model-Visible Distortion and Score-Space Correction for KV-Cache Quantization](https://arxiv.org/abs/2605.03562)

HeadQ 认为 Key 的可见误差不是原始重构 MSE，而是 attention score 中、去掉不影响 softmax 的常数平移后的误差。它为 Key 保存一个位于 query basis 中的低秩 residual side code，并在 attention logit 上做加性修正；Value 则使用 attention-weighted distortion surrogate。

它代表从“storage-space fidelity”转向“model-visible fidelity”的路线，对解释为什么相同 KV MSE 会产生完全不同的 attention KL 很有价值。

#### 9.3.5 TriAxialKV

**论文：** [TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks](https://arxiv.org/abs/2605.17170)

TriAxialKV 针对 agent workload，沿三个轴分配精度：时间上的 recency、token modality，以及 user/tool/observation/reasoning 等 semantic role。它认为只按 token 重要性或最近窗口做混合精度，不能覆盖多模态、多轮工具调用上下文的异质性。

该方法把 agent context 的结构显式纳入量化策略，是从通用聊天 benchmark 走向真实 agent serving 的代表工作。

### 9.4 向量量化与 sub-1-bit

#### 9.4.1 VQKV

**论文：** [VQKV: High-Fidelity and High-Ratio Cache Compression via Vector-Quantization](https://arxiv.org/abs/2603.16435)

VQKV 使用 training-free vector quantization，以少量整数索引表示高维 KV 块。相比标量量化，它利用同一向量内的坐标相关性，在高压缩率下争取更低失真。论文报告 LLaMA-3.1-8B 上约 82.8% KV 压缩，同时保留约 98.6% LongBench 性能。

其主要部署风险仍是 codebook lookup、在线编码和 attention 内融合；若需要显式重建高精度向量，端到端收益会低于模型文件大小显示的收益。

#### 9.4.2 FibQuant

**论文：** [FibQuant: Universal Vector Quantization for Random-Access KV-Cache Compression](https://arxiv.org/abs/2605.11478)

FibQuant 保留 normalize–rotate–store 的在线接口，但将逐坐标 scalar table 替换为与旋转后 spherical-Beta source 匹配的 radial-angular codebook。方向使用 Fibonacci/Roberts–Kronecker 准均匀点，半径使用 Beta quantile，并通过多次 Lloyd–Max refinement 优化。

它支持固定长度随机访问、分数位宽和 sub-1-bit operating point。论文在 TinyLlama 上报告 2 bit 时 PPL 明显优于 scalar TurboQuant，但更大模型、GPU codebook lookup 与端到端 kernel 仍需验证。

#### 9.4.3 HQMQ

**论文：** [Hurwitz Quaternion Multiplicative Quantization for KV Cache Compression](https://arxiv.org/abs/2605.27646)

HQMQ 将每四个 K/V 元素看作一个四元数，把单位方向量化为 Hurwitz 24 元群与一个小型次级四元数码本的乘积。乘法组合可用较少存储参数形成更大的有效码本，且不需要校准数据。

它还通过 median-multiplier 抽取离群块，试图兼顾现代模型的 outlier-heavy 分布。该路线的研究亮点是利用四维球面群结构构造解析 VQ。

#### 9.4.4 OCTOPUS

**论文：** [OCTOPUS: Optimized KV Cache for Transformers via Octahedral Parametrization Under optimal Squared error quantization](https://arxiv.org/abs/2605.21226)

OCTOPUS 每三个旋转后坐标联合编码，将方向通过八面体参数化映射到二维正方形，再分别量化两个方向坐标和 triplet norm。其 bit allocation 依据实现对应的统计分布和 squared error 求解。

它与 FibQuant、HQMQ 一样属于小维度几何 VQ，但选择三维方向与八面体映射，以换取规则、解析的编码路径。

#### 9.4.5 GSRQ

**论文：** [GSRQ: Gain-Shape Residual Quantization for Sub-1-bit KV Cache](https://arxiv.org/abs/2607.01065)

GSRQ 指出普通 K-means 的欧氏 centroid averaging 会导致高维 centroid shrinkage，削弱方向保真度。它用 Gain–Shape K-means 分离向量幅度与方向，并将其作为 residual quantization 各级码本的学习原语。

其目标是把 KV 推到 sub-1-bit 平均预算。这里的 sub-1-bit 来自多级小码本和向量共享索引，并不意味着每个标量独立拥有不足 1 bit 的存储格式。

### 9.5 低秩、谱分解与量化残差

#### 9.5.1 eOptShrinkQ

**论文：** [eOptShrinkQ: Near-Lossless KV Cache Compression Through Optimal Spectral Denoising and Quantization](https://arxiv.org/abs/2605.02905)

eOptShrinkQ 将 KV block 建模为 spiked random matrix：低秩部分表示多 token 共享的上下文结构，全秩部分表示每个 token 的残差。方法先用 optimal singular-value shrinkage 提取共享低秩成分，再用 TurboQuant 量化近似各向同性的残差。

它与 GEAR、JoLT 的共同点是“结构主干 + 量化残差”，区别是其低秩 rank 和 shrinkage 基于随机矩阵理论自动确定，并试图让残差满足 scalar quantization 假设。

#### 9.5.2 Quantization Dominates Rank Reduction

**论文：** [Quantization Dominates Rank Reduction for KV-Cache Compression](https://arxiv.org/abs/2604.11501)

这是一篇对比研究，而不是全新的 quantizer。论文在相同存储预算下比较降秩与量化，发现保留全部维度、降低数值精度通常优于直接删除维度；原因是降秩可能改变 attention score 排序，而受限量化噪声更容易保留排序。

它对 JoLT、GEAR、eOptShrinkQ 的启示是：低秩不能单独以 Frobenius error 评价，必须证明被提取的结构收益足以抵消 dimension removal 对 attention routing 的离散影响。

#### 9.5.3 DeltaKV

**论文：** [DeltaKV: Residual-Based KV Cache Compression via Long-Range Similarity](https://arxiv.org/abs/2602.08005)  
**代码：** [CURRENTF/Sparse-vLLM](https://github.com/CURRENTF/Sparse-vLLM)

DeltaKV 从固定 stride 的历史 reference 中检索 top-4，将 K/V 共同编码成学习到的低维 latent residual。latent 约为原 K+V 联合维度的 25%，可进一步量化为 4-bit；reference token 则周期性保留为 BF16。

它属于学习型 latent residual，而不是普通标量量化或 VQ。优势是利用长距离相似性，代价是 reference 检索、联合编码以及不规则历史依赖。

### 9.6 量化误差的 Attention 修正、安全性与训练期塑形

#### 9.6.1 Local Distribution Restoration

**论文：** [High-accuracy Low-Bit KV-Cache Quantization via Local Distribution Restoration](https://arxiv.org/abs/2607.16248)

该工作认为 1-bit/2-bit 量化失败的关键不只是 logit 绝对误差，而是 top-K 区域出现结构化局部错序。DGAP 从量化 logit 特征判断当前步骤的局部分布风险，仅对高风险步骤和 top-K 候选执行校正。

它属于选择性恢复而不是全量高精度重建，核心问题是风险 detector 的召回率以及 correction 是否能与采样/beam search 路径低开销融合。

#### 9.6.2 Alignment Collapse

**论文：** [Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation](https://arxiv.org/abs/2606.09864)

论文系统评估 KV 量化对拒答和安全对齐的影响，发现 PPL 几乎不变时，某些模型的 refusal rate 已显著下降。作者将根因定位为安全相关信息集中在一个低维、对量化噪声特别敏感的 activation subspace。

该工作说明 KV quantization benchmark 不能只测 PPL、LongBench 和 GSM8K，还应加入拒答、安全分类与 jailbreak。它也为 subspace-aware mixed precision 提供了新的目标。

#### 9.6.3 Regularize or Localize

**论文：** [Regularize or Localize: When Training-Time KV-Cache Geometry Pays Under Quantization](https://arxiv.org/abs/2607.17019)

该论文研究能否在预训练或 continued training 阶段直接塑造 KV 几何，使后续 PTQ 更容易。实验发现，只正则化 hidden state 的各向异性并不会自动改善 KV；必须把正则项直接作用到 K/V，才能明显降低 cache anisotropy。

但在完整 KIVI-style 分组、zero point 和混合 K/V 量化下，训练期优势会缩小。这说明训练期 quantization-friendly geometry 主要在粗 scale、低元数据量的量化器上有价值。

### 9.7 系统内核、压缩域 Attention 与稀疏 Indexer

#### 9.7.1 Open-TQ-Metal

**论文：** [Open-TQ-Metal: Fused Compressed-Domain Attention for Long-Context LLM Inference on Apple Silicon](https://arxiv.org/abs/2604.16957)

Open-TQ-Metal 在 Apple Silicon 上将 KV 在线量化为 INT4，并直接在压缩表示上执行 attention，不创建完整反量化矩阵。其意义主要在系统实现：统一内存架构中，节省的带宽可以超过旋转、解包和反量化成本。

论文报告在特定 128K 场景中，相对“先反量化再 attention”的基线获得大幅 attention 加速。这里的比较对象不是高度优化的 GPU BF16 FlashAttention，因此结果应在具体 Mac 型号和模型上复核。

#### 9.7.2 UltraQuant

**论文：** [UltraQuant: 4-bit KV Caching for Context-Heavy Agents](https://arxiv.org/abs/2606.20474)

UltraQuant 以多轮 agent workload 为中心，结合 Walsh–Hadamard rotation、K/V 非对称处理和 AMD GPU decode kernel。作者移除 QJL 等可能增加热路径成本的组件，关注 4-bit Cache 如何转化为 residency、concurrency 和 serving throughput。

它与 SAW-INT4 的共同趋势是：4-bit 虽不如 2-bit 激进，却更容易在 production serving 中做到精度稳定、布局规则和真实加速。

#### 9.7.3 SnapMLA

**论文：** [SnapMLA: Efficient Long-Context MLA Decoding via Hardware-Aware FP8 Quantized Pipelining](https://arxiv.org/abs/2602.10718)

SnapMLA 专门处理 DeepSeek MLA 的 FP8 decode。它保留 RoPE 相关部分为高精度，对其余 latent KV 做 RoPE-aware per-token FP8；同时重构 PV 的 scale pipeline，解决共享 latent KV 结构下量化 scale 不对齐的问题。

这不是通用 MHA/GQA INT2 方法，而是 MLA 架构的 FP8 算法—kernel 联合设计。对于 vLLM/SGLang 上的 DeepSeek 类模型，它比直接照搬 KIVI 更有工程参考价值。

#### 9.7.4 RaBitQCache

**论文：** [RaBitQCache: Rotated Binary Quantization for KVCache in Long Context LLM Inference](https://arxiv.org/abs/2606.31519)

RaBitQCache 使用随机旋转后的 binary code 高速估计 attention score，再执行动态 Top-p token retrieval；精确 attention 只在候选集合上进行。它把量化主要用作检索代理，而不是完整替代最终 KV 值。

因此它属于 quantized sparse attention：收益同时来自二值/INT4 proxy arithmetic 和减少精确 attention token 数，不能与纯 INT2 full attention 仅按 BPV 横向比较。

#### 9.7.5 Self-Indexing KVCache

**论文：** [Self-Indexing KVCache: Predicting Sparse Attention from Compressed Keys](https://arxiv.org/abs/2603.14224)

Self-Indexing KVCache 让压缩后的 Key 同时承担稀疏检索索引：1-bit sign 表示用于筛选候选，Main Cache 仍保存低比特 K/V，典型配置可概括为 `K2V2 + 1-bit index`。它联合设计 binary index、INT2 主 Cache 与 CUDA/FlashAttention kernel。

这与 RaBitQCache 的关键差别是：Self-Indexing 同时压缩 Main KV；RaBitQCache 主要压缩检索代理，被选中后仍读取高精度 K/V。

#### 9.7.6 DeepSeek DSA/CSA 的低精度 Indexer

- **DeepSeek-V3.2**：Lightning Indexer 支持 FP8；主 MLA latent Cache 未给出 INT4/INT2 的系统消融。
- **DeepSeek-V4**：CSA Indexer 的 Q/K Cache 与 QK 计算使用 MXFP4；RoPE 维保持 BF16，其余 Main KV 维使用 FP8。

这里的 MXFP4/FP8 属于 microscaling 低精度浮点，不能当作普通 per-token INT4。比较这类方案时必须分别报告 Indexer Cache 与 Main KV Cache 的格式、容量和 kernel 收益。

### 9.8 多模态、视频与 Agent 专用工作

#### 9.8.1 Quant VideoGen

**论文：** [Quant VideoGen: Auto-Regressive Long Video Generation via 2-Bit KV-Cache Quantization](https://arxiv.org/abs/2602.02958)

Quant VideoGen 面向自回归视频生成的巨大 KV Cache。Semantic-Aware Smoothing 利用视频时空冗余生成更易量化的低幅残差，Progressive Residual Quantization 则以由粗到细的多阶段方式编码误差。

它表明 Video/World Model 的 KV 分布和语言模型不同：空间邻域与跨帧冗余可以成为量化先验，评价指标也必须包括 identity、layout 和 motion consistency。

#### 9.8.2 WindowQuant

**论文：** [WindowQuant: Mixed-Precision KV Cache Quantization based on Window-Level Similarity for VLMs Inference Optimization](https://arxiv.org/abs/2605.02262)

WindowQuant 不逐 token 搜索精度，而是计算视觉窗口与文本 prompt 的相似度，为整个 window 分配位宽。随后对同精度窗口重排，使 mixed precision 仍能连续执行。

它是 LogQuant/MiKV 思路在 VLM 上的 window-granularity 变体，减少了 token-level 搜索和不规则访存。

#### 9.8.3 TriRoute

**论文：** [TriRoute: Unified Learned Routing for Joint Adaptive Attention, Experts, and KV-Cache Allocation](https://arxiv.org/abs/2607.06601)

TriRoute 用一个共享 controller 同时决定 token 的 attention 模式、MoE expert 集合和 KV bit-width，并通过预算约束联合训练。它试图避免三个独立控制器做出互相冲突的决策，例如一个重要 token 被分配 full attention 却存成过低精度 KV。

目前实验规模主要在 160M–1.3B，更像联合条件计算的前沿探索；大模型上的 controller 稳定性、routing collapse 和实际 kernel 仍待验证。

### 9.9 量化后索引流与随机访问归档

#### 9.9.1 Fractal KV-Cache Archives

**论文：** [Fractal KV-Cache Archives: Lossless Symbolic Storage with In-Place Retrieval for Long-Context LLM Inference](https://arxiv.org/abs/2607.07144)

这篇工作假设 KV 已经通过 VQ 转成 codebook index，进一步研究如何无损保存索引流。其 contractive iterated-map archive 支持线性构建、常数时间随机访问和摊销常数时间追加，并可直接在存储向量上做近似片段搜索。

它不是新的低比特数值量化器，而是量化后的二级存储格式。当前实验主要是 GPT-2 1024-token，距离生产级 PagedAttention 仍较远，但对 prefix archive、跨会话 Cache 和层级存储有启发。

### 9.10 2026 年正式发表、但预印本早于本检索窗口

下面几篇也值得补入阅读图谱。它们在 2026 年会议正式发表，但 arXiv 首次公开早于 2026-01-21，因此未计入“最近半年首次公开”的主时间线。

#### JanusQuant（PPoPP 2026）

**论文：** [JanusQuant: Accurate and Efficient 2-bit KV Cache Quantization for Long-Context Inference](https://ppopp26.sigplan.org/details/PPoPP-2026-papers/18/JanusQuant-Accurate-and-Efficient-2-bit-KV-Cache-Quantization-for-Long-Context-Infer)

JanusQuant 使用 runtime smoothing `RtSmooth` 缓解离群值，设计快速 absmax 定位、recent-token 数据结构和混合精度 attention kernel。会议页面报告保留约 99% FP16 精度、KV 内存最高降低约 5.3×、decode throughput 最高提高约 4.45×。

#### KVmix（AAAI 2026）

**论文：** [KVmix: Gradient-Based Layer Importance-Aware Mixed-Precision Quantization for KV Cache](https://arxiv.org/abs/2506.08018)

KVmix 以 Key/Value projection weight 的 loss gradient norm 衡量不同层的 KV 量化敏感度，为重要层分配 3/4 bit，其余层使用 2 bit；同时动态保留 recent pivotal context 为高精度。论文报告平均约 K2.19/V2.38 bit。

#### VecInfer（ACL 2026）

**论文：** [VecInfer: Efficient LLM Inference with Low-Bit KV Cache via Outlier-Suppressed Vector Quantization](https://arxiv.org/abs/2510.06175)

VecInfer 先用 smooth scaling 和 Hadamard transform 抑制 Key outlier，再做 2-bit vector quantization，并实现融合查表/反量化的 CUDA attention kernel。它是当前文档中向量 KV 量化路线的重要缺项。

#### KV Pareto（EACL 2026 Industry）

**论文：** [KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference](https://aclanthology.org/2026.eacl-industry.9/)

KV Pareto 不是新 quantizer，而是系统性比较 KV INT2/4/8、mixed precision、per-token/per-tensor/per-block 粒度、chunked prefill 和 AWQ 权重的联合 Pareto frontier。它适合作为部署配置选择和评测方法参考。


### 9.11 最近半年研究趋势更新

新增论文显示，KV Cache 量化已经从“统一 INT2/INT4”进一步分化为以下方向：

1. **从数值 MSE 转向 attention-visible error。** HeadQ、RoPE-Aware Bit Allocation、Local Distribution Restoration 直接优化 logit、softmax 排序或模型可见误差。
2. **从固定旋转转向结构化几何编码。** IsoQuant、TurboAngle、FibQuant、HQMQ、OCTOPUS 分别利用四维旋转、角度、球面分布和多面体几何。
3. **从固定 bit 转向率失真资源分配。** RateQuant、RDKV、TriAxialKV 将 head、token、模态和语义角色纳入统一预算。
4. **从 2-bit 走向 sub-1-bit VQ。** GSRQ、FibQuant 通过向量共享索引和残差码本突破独立标量的 bit 限制。
5. **从算法压缩转向压缩域 kernel。** SAW-INT4、Open-TQ-Metal、UltraQuant、SnapMLA 都把 paged layout、scale pipeline 和 fused attention 作为主要贡献。
6. **从 PPL/LongBench 转向长 CoT、Agent 与安全。** Alignment Collapse、TriAxialKV、Regularize or Localize 表明复杂推理和 alignment 可能比困惑度更早崩溃。

结合初版文档与本节新增工作，当前更完整的研究路线可以概括为：

$$
\text{分布与几何变换}
+\text{率失真位宽分配}
+\text{model-visible 误差修正}
+\text{压缩域 PagedAttention}
$$

其中真正具备近期部署价值的优先组合是：

$$
\text{SAW-INT4 / InnerQ}
+\text{OScaR / RoPE-aware allocation}
+\text{fused paged KV kernel}.
$$

若研究目标是精度上限与极限压缩，则应重点跟进：

$$
\text{FibQuant / GSRQ / HeadQ / RateQuant / eOptShrinkQ}.
$$

## 10. 结论：如何理解当前路线

KV Cache 量化不再是单一的位宽选择问题，而是四层共同设计：

1. **表示层**决定使用 INT、FP/MX、VQ、随机投影还是低秩混合；
2. **分配层**决定哪些 token、channel、head、layer 或 query 获得更多 bit；
3. **误差层**决定用旋转、归一化、残差或 score-space 修正控制模型可见误差；
4. **系统层**决定压缩格式能否直接进入 PagedAttention、稀疏 Indexer 与 continuous batching。

对近期工程落地，优先级最高的是规则 INT4/INT2、少量高精度保护和 fused paged kernel。对极限压缩研究，重点是 VQ、率失真分配和 model-visible error；但必须同时报告真实平均 BPV、在线编码成本、端到端 TPOT、长 CoT 质量与安全指标。

面向 vLLM-Ascend、DSA/SFA 与 MLA，值得持续验证的组合是：

$$
\boxed{
\text{低精度 Indexer}
+
\text{低比特 Main/Latent KV}
+
\text{压缩域稀疏 Attention kernel}
}
$$

评测至少应覆盖 Top-k recall、attention-mass recall、最终生成质量、长序列误差累积，以及真实 SFA kernel 吞吐；仅比较 KV 重构 MSE 或理论压缩率不足以判断方案价值。
