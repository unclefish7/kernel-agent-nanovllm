# Qwen3-Next tiny 首次适配实验

项目内部的 DeepSeek 在空会话中探索了模型。第 40 轮要求提交完整 Python 文件时，回复正文包含两条 DeepSeek 工具调用标记，分别请求 `read_code` 和 `run_model`。其中的 Python 片段是观测探针。第一行无法作为 Python 解析，整模型没有进入 nano-vLLM，公开和独立输入均未评分。[首份回复原文](cold/attempt_1.py) · [验收错误](cold/attempt_1.report.json) · [会话结果与候选摘要](cold/trace.json)

## 单卡引擎能力

检查点是 `tiny-random/qwen3-next-moe`，具有三层 Gated DeltaNet 和一层完整注意力。以批大小 1 运行，每个线性注意力层的历史矩阵 `S` 形状为 `[1,16,128,128]`，采用 FP32，短卷积历史形状为 `[1,4096,4]`，采用 BF16。三层合计每请求 3,244,032 字节。引擎已有按请求分槽的固定状态池，允许两种状态各自声明形状与精度。候选可以在 prefill 中按顺序或分块更新矩阵，在末尾写回，decode 从同一请求的槽读出矩阵和卷积历史。第四层的键和值使用独立的分页 KV 缓存。该判断覆盖单卡正确性所需的接口；长序列吞吐未测。[模型版本及文件摘要](model_manifest.json) · [引擎状态接口](../../../nano-vllm/nanovllm/layers/request_state.py)

## 原生模型对历史矩阵的敏感性

在同一张 GPU 上，Transformers 原生模型处理 65 个提示 token，长度刚过其 PyTorch 实现的 64-token 分块边界。复制两份完整缓存，在其中一份中将前三层的 `S` 清零，两份的卷积历史和 KV 缓存保持一致。给两份缓存各输入 token `11`，比较下一步的词表分数。

| 观测量 | 结果 |
| --- | --- |
| 清零前，三个矩阵中的非零元素数 | 786,432 / 786,432 |
| 下一步发生变化的词表分数 | 138,203 / 151,936 |
| 最大绝对差 | 0.0263671875 |
| 两份缓存产生的最高分 token | 均为 12441 |

这个输入能检出丢失历史矩阵的实现，只检查生成的 token 会漏掉差异。这是一项单独运行的原生模型对照，候选会话未收到结果。[输入与探针](reference_state_control/request.json) · [数值记录](reference_state_control/metrics.json)

## 运行条件与复现

父仓库 `037ec86`，nano-vLLM `ba57abd`，GPU 0 单张 MI100。隔离镜像摘要为 `sha256:ce081f15b24b286c742cdd49eebd786419c30f2d64dc1a9bfad34a6f6582e0c4`。模型目录取自清单记录的固定版本，服务返回模型名 `deepseek-flash`，思考强度 `max`。总预算为 40 轮、1 份候选。第 19 轮进程中断，使用同一目录和 `--resume` 从第 20 轮恢复了此前 82 次工具回执。结束时共调用 115 次工具，包括 72 次读代码或权重、14 次跑原生模型或探针、22 次读取观测、7 次张量比较。

从仓库根目录复现实验时使用新的输出目录，模型服务可能给出不同回复。

```bash
python -B -u -m nanovllm_selector.port.iterate --explore \
  --model tmp/models/qwen3-next-moe-tiny --device 0 \
  --out-dir nanovllm_selector/outputs/qwen3_next_moe_tiny/reproduction \
  --llm-model deepseek-flash --reasoning-effort max \
  --max-iters 1 --max-turns 40 --timeout 480
```

本机的 `driver.log` 记录轮次与服务返回状态。`cold/tools.jsonl`、`cold/runs/` 和 `cold/.chat-replay/` 分别保存工具回执、观测张量和私有续跑记录。实验结束后可按需删除这些本地产物及 `reference_state_control/runs/`；删除私有续跑记录会丢失完整会话恢复能力。下载的模型可单独删除 `tmp/models/qwen3-next-moe-tiny/`。
