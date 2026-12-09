# 量化开源工具仓库

> 整理时间：2026-08。本文聚焦可完成校准、量化、导出和运行时对接的“模型级量化工具箱”，并补充经典算法的专项实现。

## 首选仓库

| 仓库 | 定位 | 主要能力 | 推荐关注点 |
|---|---|---|---|
| [Tencent/AngelSlim](https://github.com/Tencent/AngelSlim) | 腾讯开源的模型压缩与量化工具箱 | 大模型 PTQ、权重/激活量化、平滑与旋转、模型导出 | 综合量化流程、算法扩展方式及不同推理后端的适配 |
| [Ascend/msmodelslim](https://gitcode.com/Ascend/msmodelslim) | 昇腾平台模型压缩工具，简称 ModelSlim | INT8/INT4、权重/激活量化、稀疏、量化校准与昇腾部署 | Ascend/NPU 量化模型生成、量化参数组织及运行时衔接 |
| [ModelTC/LightCompress](https://github.com/ModelTC/LightCompress) | 综合模型压缩工具箱，原名 LLMC | AWQ、GPTQ、SmoothQuant、OmniQuant、QuaRot、混合精度、稀疏 | 算法聚合框架；适合研究 calibration、fake quant、export 的完整流程 |
| [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | vLLM 生态的模型压缩工具 | INT4、INT8、FP8、AWQ、AutoRound、稀疏、rotation/transform | 从量化算法、checkpoint 导出到 vLLM runtime 的端到端链路 |
| [pytorch/ao](https://github.com/pytorch/ao) | PyTorch 官方低精度基础设施 | INT4、INT8、FP8、MXFP8、MXFP4、weight-only、动态/静态激活量化、QAT | QuantizedTensor、QParam、粒度、packing、quantized op 与 kernel 抽象 |
| [NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer) | NVIDIA 官方模型优化框架，简称 ModelOpt | FP8、NVFP4、INT8、INT4、SmoothQuant、AWQ、QAT | NVIDIA GPU、TensorRT-LLM、Blackwell、FP4/FP8 工程链路 |
| [AMD/Quark](https://github.com/AMD/Quark) | AMD 官方模型优化框架 | INT4/8、FP8、MXINT8、MXFP4/6/8、AWQ、GPTQ、SmoothQuant、QuaRot | OCP MX 数据格式与 ROCm/CUDA/CPU 多后端实现 |
| [intel/neural-compressor](https://github.com/intel/neural-compressor) | Intel 综合模型压缩框架 | INT8、INT4、FP8、MXFP、NVFP4、PTQ、QAT、SmoothQuant | 多种压缩算法的统一工作流及 CPU、XPU、Gaudi 平台部署 |

### 1. AngelSlim

AngelSlim 是腾讯开源的模型压缩与量化工具箱，适合与 ModelSlim、LightCompress、LLM Compressor 横向比较。阅读时重点关注：

- 校准数据和 activation statistics 的采集方式；
- 权重、激活及 KV Cache 等对象的量化配置；
- smooth、rotation 等量化前变换如何插入或折叠；
- fake quant、真实量化权重、checkpoint export 之间的转换；
- 新模型、新算法和推理后端的扩展接口。

### 2. Ascend ModelSlim

ModelSlim 是面向昇腾平台的模型压缩工具。除通用 PTQ 流程外，应重点研究它如何连接 Ascend/NPU 软件栈：

- 量化校准、量化配置和量化模型生成流程；
- INT8/INT4 等模式下权重、激活、scale 和 offset 的组织方式；
- 不同模型结构及算子的量化适配；
- 导出产物如何被昇腾推理框架和量化 kernel 使用；
- 与昇腾硬件约束相关的 granularity、shape 和数据格式限制。

### 3. LightCompress

LightCompress 与 AngelSlim、ModelSlim 的定位接近，属于算法聚合型量化框架。它覆盖 LLM、MoE、VLM、Diffusion/Video 等模型，并可对接 vLLM、SGLang、LightLLM 等推理后端。

优先阅读以下主流程：

```text
calibration
  -> activation statistics
  -> smooth / rotation
  -> quantizer / fake quant
  -> packing / real quantized weights
  -> export
  -> runtime
```

适合用它横向比较 AWQ、GPTQ、SmoothQuant、OmniQuant、QuaRot 等算法如何共享框架抽象。

### 4. LLM Compressor

LLM Compressor 的价值在于打通量化算法、量化 checkpoint 与 vLLM 推理。重点关注：

- W4A16、W8A8 INT8、W8A8 FP8 等量化方案；
- AWQ、AutoRound、SpinQuant/QuaRot 风格 rotation、QuIP transform；
- recipe/modifier 如何描述压缩流程；
- 导出格式如何被 vLLM 识别和加载。

如果研究目标包含 vLLM 部署，它应作为主线仓库之一。

### 5. TorchAO

TorchAO 更接近低精度基础设施，而非单纯的 PTQ 脚本集合。适合学习：

- QuantizedTensor 与张量子类设计；
- observer、scale、zero-point 和 qparam 的表达；
- per-token、per-channel、per-group、per-block 等量化粒度；
- packing、quantized linear 和底层 kernel 的衔接；
- 与 `torch.compile`、FSDP2、Hugging Face、vLLM、ExecuTorch 的集成。

若目标是理解“量化框架本身如何设计”，TorchAO 的优先级最高。

### 6. NVIDIA Model Optimizer

ModelOpt 适合研究 NVIDIA 平台上的 FP8、NVFP4、INT8、INT4，以及 SmoothQuant、AWQ、SVDQuant、double quantization、PTQ/QAT 等方案。重点关注量化模型向 TensorRT-LLM、vLLM、SGLang 等运行时的导出路径，以及 Blackwell 平台的 FP4/FP8 支持。

### 7. AMD Quark

Quark 同时覆盖 PyTorch 和 ONNX，数据类型包括 INT4/8、FP8 E4M3/E5M2、MXINT8、MXFP4/6/8，算法包括 AWQ、GPTQ、SmoothQuant、QuaRot、AdaRound 等。对于 OCP MX format、MXFP4、MXFP8 的表示、scale 组织与算子衔接，Quark 是很有价值的源码参考。

### 8. Intel Neural Compressor

Intel Neural Compressor 是综合模型压缩框架，而不是单一量化算法。它将 PTQ、QAT、SmoothQuant 等能力组织到统一工作流中，并面向 CPU、XPU、Gaudi 等 Intel 软硬件栈提供部署支持。阅读时重点关注：

- 多种量化与压缩算法如何共享配置、校准和调优框架；
- 不同模型框架、模型类型及硬件后端的适配层；
- accuracy-aware tuning、量化策略搜索和评测流程；
- 量化模型导出及 Intel runtime/kernel 的衔接。

## 其他综合/专项工具

| 仓库 | 方向 | 适用场景 |
|---|---|---|
| [intel/auto-round](https://github.com/intel/auto-round) | 基于舍入优化的高精度低比特 PTQ 算法及工具 | W2/W3/W4、mixed-bit、FP8、NVFP4、MXFP4/MXFP8 |
| [ModelCloud/GPTQModel](https://github.com/ModelCloud/GPTQModel) | 工程化 GPTQ 与低比特 weight-only，多硬件后端 | GPTQ/W4A16、HF/vLLM/SGLang 部署 |
| [dropbox/hqq](https://github.com/dropbox/hqq) | calibration-free 的 1/2/3/4/8 bit 权重量化 | 快速 weight-only 实验 |
| [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq) | Activation-aware Weight Quantization | 理解 W3/W4 weight-only 与 activation-aware scaling |
| [mit-han-lab/smoothquant](https://github.com/mit-han-lab/smoothquant) | 激活平滑与 W8A8 | 理解 activation outlier 迁移和静态 W8A8 |
| [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) | Hessian-based PTQ 原始实现 | 理解二阶信息驱动的权重量化 |
| [facebookresearch/SpinQuant](https://github.com/facebookresearch/SpinQuant) | Learned rotation | 研究旋转如何改善权重/激活量化分布 |

## 阅读和对比路线

建议先对比以下八类框架：

```text
AngelSlim
ModelSlim
LightCompress
LLM Compressor
TorchAO
NVIDIA ModelOpt
AMD Quark
Intel Neural Compressor
```

对比时统一沿着下面的抽象链路记录：

```text
Observer / Statistics
  -> Calibration
  -> Smooth / Rotation / Transform
  -> Scale / ZeroPoint
  -> Quantizer / FakeQuant
  -> Packing
  -> Export / Checkpoint Format
  -> Runtime Loader
  -> Kernel
```

建议重点回答这些问题：

1. 量化配置如何描述 dtype、bit、对称性和 granularity？
2. observer/calibration hook 在模型的什么位置插入？
3. smooth 或 rotation 如何折叠回权重，是否改变模型结构？
4. fake quant 与真实量化权重之间如何转换？
5. scale、zero-point 和 packed weight 如何存入 checkpoint？
6. 导出格式由哪些推理框架直接支持？
7. runtime loader 如何选择 kernel，kernel 对 group size、shape 和硬件有何限制？

## 不建议作为新工程主线

- [casper-hansen/AutoAWQ](https://github.com/casper-hansen/AutoAWQ)：原仓库已归档为只读。可用于学习 AWQ 工程实现，但新集成优先考虑 GPTQModel、LLM Compressor 或 LightCompress。
- [huggingface/optimum-quanto](https://github.com/huggingface/optimum-quanto)：处于维护模式。新项目可优先评估 TorchAO 或其他活跃工具链。

## 快速选型

| 目标 | 优先仓库 |
|---|---|
| 综合研究模型压缩与量化流程 | AngelSlim、LightCompress |
| Ascend/NPU 量化和部署 | ModelSlim |
| 横向研究多种量化算法 | LightCompress |
| 量化后直接在 vLLM 部署 | LLM Compressor |
| 学习低精度框架与张量/算子抽象 | TorchAO |
| NVIDIA FP8/NVFP4/Blackwell | NVIDIA Model Optimizer |
| OCP MXFP4/MXFP8、ROCm | AMD Quark |
| Intel 平台综合量化、调优和部署 | Intel Neural Compressor |
| W2～W4、rounding optimization、mixed-bit | AutoRound |
| 工程化 GPTQ/W4A16 | GPTQModel |
| 快速 calibration-free weight-only | HQQ |
