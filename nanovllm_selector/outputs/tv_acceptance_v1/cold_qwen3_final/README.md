# 内部 DeepSeek 冷启动适配 Qwen3-0.6B

项目内的 DeepSeek API 从空会话读取模型与引擎信息，生成了两份候选。在物理 GPU3 上，公开、独立使用相同的 MI100、Transformers 4.57.3、SDPA 与 BF16。两份候选共用冻结的公开输入。后端返回名为 `deepseek-flash`，思考强度为 `max`。实际使用 18 轮、60 次工具调用。发布的是独立验收通过的 [model_qwen3.py](session/model_qwen3.py)。

| 候选与输入 | 整段达标 | 分段达标 | 基础两项均达标 | 复用达标 | 最坏 TV | 历史 exact 位置相等 |
|---|---:|---:|---:|---:|---:|---:|
| 第 1 份，公开 | 82/100 | 100/100 | 82/100 | 0/100 | 0.064284 | 1/12 |
| 第 2 份，公开 | 100/100 | 100/100 | 100/100 | 100/100 | 0 | 12/12 |
| 第 2 份，独立 | 100/100 | 100/100 | 100/100 | 100/100 | 0 | 10/10 |

第 1 份满足结构、复用命中和单步 TV ≤ 0.10 的硬条件。宿主保留了这份候选，并把 100 条提示与 100 对复用请求的逐步误差交给 agent。其首个质量越界在样本 0、复用路径的 prefill 末位，TV 约 0.01671。两份实现中仅 `Qwen3PagedAttention._attend` 的方法体改变。第 1 份将 query 按最多 128 个位置分批提交给注意力操作；第 2 份用引擎实际给出的整段 query 执行。两份代码均由本次内部会话生成。

第 2 份在公开集达到全部质量目标，宿主随即冻结代码，再运行一次独立集。独立报告记录了 100 条基础样本的 3,400 个 TV 与 100 对复用样本的 1,700 个 TV，数值均为零。宿主从逐步结果和冻结的输入清单重算达标数与验收结论。发布文件与第 2 份候选逐字节相同，SHA-256 为 `7929754a90b084c12f2b802f2aa466506f86f24fb04e6a28cb06b3e2d7c596fc`。[公开首版](session/attempt_1.report.json) · [公开修订版](session/attempt_2.report.json) · [冻结选择](session/holdout_selection.json) · [独立报告](session/attempt_2.holdout.json) · [会话汇总](session/trace.json)

从仓库根目录可启动另一轮冷启动。新目录保存新候选与验收记录，远端模型可能生成不同的代码。

```bash
python3 -B -u -m nanovllm_selector.port.iterate --explore \
  --model tmp/models/Qwen3-0.6B --device 3 --hf-attention sdpa \
  --worker-image nanovllm-explore-worker:local --reasoning-effort max \
  --timeout 900 --max-turns 72 --max-iters 3 \
  --out-dir nanovllm_selector/outputs/tv_acceptance_v1/qwen3_repeat
```
