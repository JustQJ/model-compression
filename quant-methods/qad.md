# 量化感知蒸馏 QAD 与块级量化优化 TLQ

> 上游支持状态核对于 2026-12-09。实验数据和耗时来自上游教程、PR 或公开基准，本文未复跑。

**NVIDIA ModelOpt 的典型 QAD 用最终 logits 做整模型蒸馏。LLM Compressor 的 QAD 用局部 hidden states 逐块微调权重。Ascend msModelSlim 的 TLQ 也做逐块重建，主要学习量化范围、舍入和平滑参数。**

## LLM Compressor 怎样做块级 QAD

`QADModifier` 由 PR #3029 合入，从 v0.15.0 起可用。它在同一次 `oneshot` 的 sequential pipeline 中接在 `GPTQModifier` 或 `QuantizationModifier`（RTN）之后。以下以 GPTQ 为例。 [合并 PR](https://github.com/vllm-project/llm-compressor/pull/3029) · [v0.15.0 发布说明](https://github.com/vllm-project/llm-compressor/releases/tag/0.15.0)

1. **缓存教师输出。** 对当前子图，先用量化前的权重 `W₀` 做校准前向，缓存子图输入 `h` 和最后一层的 hidden states。默认 `propagate_error=True` 时，`h` 来自前面已经量化的子图。教师和学生使用同一份 `h`。
2. **准备量化初值。** GPTQ 用校准激活估计二阶信息，得到当前子图各目标 Linear 的初始量化权重和量化参数。
3. **用伪量化前向做局部微调。** 学生前向对浮点权重 `W` 先量化再反量化（QDQ），跑完当前子图，再与缓存的教师输出计算 FP32 MSE。反向时把权重梯度直通给浮点参数，由 AdamW 更新。子图可以包含一层或连续几层 decoder，梯度在当前子图内传播。
4. **选权重并向下传播。** 用留出的校准样本选验证 MSE 最低的权重快照，初始权重也参与选择。默认在训练前、每个 epoch 后和最终写回前重新观测权重的量化参数。完成后用量化结果跑下一子图的输入，最终按原方案导出低比特 checkpoint。

设 `F` 是当前子图的完整前向，重建目标可以写成

$$
\mathcal L=\operatorname{MSE}\big(F(h,\operatorname{QDQ}(W)),\ F(h,W_0)\big).
$$

GPTQ 在单个 Linear 上用校准激活减小量化误差。QAD 的损失落在完整子图的输出上，Attention、MLP 和残差路径中的多个投影可以联合补偿误差。比如两层都乘 `1.2`，输出是 `1.44x`。两层各舍入到 `1.0` 时输出是 `1.0x`，联合选择 `1.0 × 1.5` 时输出是 `1.5x`，更接近原值。这个例子只说明块级目标提供的优化空间。 [GPTQ 论文](https://arxiv.org/abs/2210.17323) · [QAD 执行流程](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/examples/qad/#execution) · [QAD 更新与验证源码](https://github.com/vllm-project/llm-compressor/blob/0.15.0/src/llmcompressor/modifiers/qad/base.py#L282) · [权重 QDQ 前向](https://github.com/vllm-project/compressed-tensors/blob/0.20.1/src/compressed_tensors/quantization/lifecycle/forward.py#L189)

## 三种实现的训练对象和损失

| 实现 | 前向与反向范围 | 教师信号与损失 | 主要训练变量 |
| --- | --- | --- | --- |
| LLM Compressor QAD | 每次一个子图，梯度在当前子图内传播 | 同一模型在校准时缓存的浮点子图输出，FP32 MSE | 从 GPTQ 或 RTN 结果出发更新浮点权重。权重量化参数可通过 observer 重算或保持固定 |
| NVIDIA ModelOpt QAD | 典型流程跑完整个学生模型，梯度从最终输出传到可训练层 | 冻结 BF16 教师的最终 logits，通常用 KL 散度 | 从 PTQ checkpoint 出发更新浮点权重。按配方也可训练选定参数、adapter 或使用 LSQ 学习 scale |
| Ascend msModelSlim TLQ | 逐 decoder 块重建 | 同一模型的浮点块输出，默认 L1 | 以原浮点权重为基底，用可插拔 OP 学习量化范围、舍入偏移和可选的平滑系数 |

TLQ 的 `round_tune` 可以学习把归一化值 `0.49` 舍入到 `1`。以浮点权重为优化变量的 QAD 则可以把这个数推到舍入边界的另一侧，例如 `0.51`，再由普通舍入得到 `1`。两条路径可以产生相同的低比特码。ModelOpt 的 LSQ 配方也允许梯度优化 scale，因此比较时需要明确具体配方。 [ModelOpt QAT/QAD 指南](https://github.com/NVIDIA/Model-Optimizer/blob/main/docs/source/guides/quantization_aware_training_and_distillation.rst) · [ModelOpt 变更日志](https://github.com/NVIDIA/Model-Optimizer/blob/main/CHANGELOG.rst) · [msModelSlim TLQ 原理](https://github.com/Ascend/msmodelslim/blob/97e8bb8dae19e86e8442d15d67434458e2d66780/docs/zh/knowledge_base/quantization_algorithm/trainable_linear_quant/term_trainable_linear_quant.md)

### 显存和训练耗时

- **ModelOpt 在线蒸馏**同时运行教师和学生，学生还要保留整模型反向所需的激活、梯度和优化器状态。并行切分、激活重算以及训练对象都会影响每张卡的显存。教程里的 128 张 GB200 是特定长序列实验的并行配置。
- **LLM Compressor** 可以把缓存的教师输出与不活跃的子图 offload 到 CPU 等存储，每次主要承担当前子图的反向和优化器开销。每个块仍要重放训练样本，并执行验证和伪量化。墙钟时间随实际 token 数、epoch、块大小、硬件和 offload 开销变化。

[ModelOpt 训练配置](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/megatron_bridge/tutorials/Qwen3.6-35B-A3B/README.md#3-quantization-aware-distillation-qad) · [LLM Compressor 训练范围](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/examples/qad/#training-and-supported-scope)

## W4A4 和 KV cache 支持

### LLM Compressor

- **W4A16** 已公开验证 INT4 W4A16 和 NVFP4A16。`QADModifier` 按模块是否配置了权重量化选择训练对象，源码没有把权重位宽固定为 4 bit。 [验证范围](https://docs.vllm.ai/projects/llm-compressor/en/0.15.0/examples/qad/#training-and-supported-scope) · [模块筛选源码](https://github.com/vllm-project/llm-compressor/blob/0.15.0/src/llmcompressor/modifiers/qad/base.py#L515)
- **W4A4** 可以使用块重建目标，但核对时未见上游端到端验证。发布版依赖的激活 QDQ 在 `torch.no_grad()` 下运行，后一个 Linear 的输入伪量化可切断传给前一层的梯度。`compressed-tensors` PR #1061 提议用 STE 修复。依赖该修复的 LLM Compressor 草稿 PR #3632 报告了 **MXFP4 权重 × FP8 激活（W4A8）** 的梯度回归、导出与生成验证。 [STE 修复 PR](https://github.com/vllm-project/compressed-tensors/pull/1061) · [W4A8 示例 PR](https://github.com/vllm-project/llm-compressor/pull/3632)
- **KV cache** 走独立的校准路径。仅配置 `kv_cache_scheme` 时，QAD 缺少可训练的量化权重，初始化会报错。与权重量化组合时，QAD 训练权重，`k_scale` 和 `v_scale` 由 KV 校准处理。若要用重建损失恢复 KV 量化精度，学生的 attention 前向需要模拟部署时历史 K/V 的量化与读取，再以高精度 attention 或块输出作教师。 [QAD 初始化源码](https://github.com/vllm-project/llm-compressor/blob/0.15.0/src/llmcompressor/modifiers/qad/base.py#L122) · [KV cache 校准示例](https://github.com/vllm-project/llm-compressor/tree/main/examples/quantization_kv_cache)

### NVIDIA ModelOpt

- **W4A4** 有端到端复现教程。Qwen3.6-35B-A3B 的 MoE 专家使用 NVFP4 W4A4，同一配方还使用静态 FP8 KV cache。学生从 PTQ checkpoint 出发，通过 QAD 对齐 BF16 教师。 [Qwen 官方教程](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/megatron_bridge/tutorials/Qwen3.6-35B-A3B/README.md)
- **KV cache** 可作为学生量化配方的一部分。Nemotron 技术说明将 NVFP4 KV 配方列为冻结 scale 的 QAD 起点之一，这类训练更新模型权重，保持 PTQ 校准的 scale。公开教程确认了含 FP8 KV 的端到端实验。核对时未找到仅对 C4 KV cache 做蒸馏并单独训练 K/V scale 的公开验证。 [Nemotron QAD 技术说明](https://developer.nvidia.com/blog/developing-nemotron-3-5-lightning-nvfp4-with-qad-using-nvidia-model-optimizer)

### Ascend msModelSlim

- **W4A4** 有 INT 和 MXFP 两类 TLQ 路径。要让学生训练前向也模拟 A4，需要把该策略的 `qconfig.act` 设为对应的 4-bit 格式，并显式设置 `train_with_act_quant: true`。该开关默认关闭，导出格式仍由 `qconfig.act` 决定。 [TLQ 配置](https://github.com/Ascend/msmodelslim/blob/97e8bb8dae19e86e8442d15d67434458e2d66780/docs/zh/api_reference/config/processor/trainable_linear_quant.md#L19) · [TLQ 使用指南](https://github.com/Ascend/msmodelslim/blob/97e8bb8dae19e86e8442d15d67434458e2d66780/docs/zh/knowledge_base/quantization_algorithm/trainable_linear_quant/usage_trainable_linear_quant.md)
- **KV cache** 有独立的量化处理器，可以与线性层量化叠加。TLQ 的目标是 Linear 的量化参数。核对时未找到专门的 KV cache QAD 流程。 [msModelSlim KV cache 量化](https://github.com/Ascend/msmodelslim/blob/97e8bb8dae19e86e8442d15d67434458e2d66780/docs/zh/knowledge_base/quantization_schema/kv_cache_quantization/README.md)

## 公开实验的数据量与耗时

| 案例 | PTQ 校准 | QAD 实际使用的数据 | 硬件与墙钟 |
| --- | --- | --- | --- |
| ModelOpt · Qwen3.6-35B-A3B · NVFP4 W4A4 | 1,024 条，`seq_length=8192` | 500 步 × 512 序列/步 × 32,768 token/序列，共 **8,388,608,000 token**。完整训练语料约 **173 亿 token**，本次用掉约一半 | **128 张 GB200，约 5.7 小时**，约 **735 GPU·小时**。稳态约 37 秒/步。前置 PTQ 在 8 张 GB200 上另用约 9 分钟 |
| LLM Compressor · Qwen3-0.6B · INT4 W4A16 | WikiText-2，128 条 × 256 token，共 **32,768 token** | 复用同一批校准数据，每块 1 个 epoch。按记录的 115 个训练批次，每块约 **29,440 个训练 token**，其余留作验证 | **1 张 A800-SXM4-80GB**。纯 GPTQ `oneshot` 为 **13.86–14.00 秒**，加 QAD 为 **79.36–84.05 秒**，增量 **65.50–70.05 秒** |

- **ModelOpt** 使用 `Nemotron-Cascade-2-SFT-Data` 的 8 个 split，QAD 的 5.7 小时包括两段作业的初始化和加载，稳态训练约 5.1 小时。 [数据构建与训练计时](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/megatron_bridge/tutorials/Qwen3.6-35B-A3B/README.md)
- **A800 小实验**的 `oneshot` 差值包含训练、验证和权重写回等开销。这个固定量化网格的一轮实验中，两组导出权重逐字节相同，因此耗时只能说明该配置的额外开销。 [A800 对照基准](https://github.com/Nankago/llm-compressor/blob/a72ddbe89125cde963fa36d816c0f3b40acb6c96/benchmarks/qad_a800_20261207/README.md#blockwise-gptq--qad) · [训练步数记录](https://github.com/Nankago/llm-compressor/blob/a72ddbe89125cde963fa36d816c0f3b40acb6c96/benchmarks/qad_a800_20261207/qad_log_ablation/README.md)
- **LLM Compressor 的 Llama-3.1-8B NVFP4A16 实验**更接近有精度恢复的用法。PR 的早期实验记录了 1,024 条 ModelOpt-mix 对话、**14,947,624 token**，其中 921 条用于训练、103 条用于验证。7 个 epoch 会重复使用这 921 条。后续同条件对照中，GPTQ + QAD 把五项任务相对 BF16 的平均恢复率从 **97.22% 提到 97.75%**。PR 未披露该轮墙钟耗时。 [早期实验配置](https://github.com/vllm-project/llm-compressor/pull/3029#experimental-setup) · [后续同条件对照](https://github.com/vllm-project/llm-compressor/pull/3029#issuecomment-6119145569)

两组计时覆盖的模型、token 预算、硬件和流程不同，无法据此得出框架速度倍数。若要比较训练代价，需要固定模型、量化格式、样本与序列长度，并分别记录 QAD 阶段的墙钟、GPU·小时和峰值显存。
