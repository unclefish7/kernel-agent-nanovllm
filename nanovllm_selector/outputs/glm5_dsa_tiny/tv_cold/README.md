# GLM-5 tiny 的长会话和公开概率误差反馈实验

项目内的 DeepSeek 从空会话适配 `hyper-accel/tiny-random-glm-moe-dsa`。没有给会话提供上次的候选或人工修订种子。权重版本为 `98c5ab5fc16e183aa27611939407ce8a5adc0f2f`，使用父仓库 `3d2f0a9`、nano-vLLM `ba57abd`、单张 MI100（物理 GPU 0）、Transformers 5.3.0 的 `eager` 注意力、BF16。代理返回的模型名为 `deepseek-flash`，思考强度为 `max`。最多 72 轮对话，首阶段最多 6 份候选，随后在同一会话将上限提高到 10 份。

**最终发布的单卡候选在关闭跨请求前缀复用时通过了公开 12/12 和独立 10/10，两组最大 logits 绝对差均为 0。保留实际前缀复用的第 9 份候选为公开 2/12。** 首阶段共 25 轮，续跑到第 32 轮提交第 10 份候选。45 次主动工具调用中，读代码 40 次、运行模型 1 次、读取观测 4 次，21 个轮次在一条回复中请求了多个工具。本次只有一次冷启动实验，不能分离更多轮次与新增误差反馈各自的贡献。[已发布的模型文件](session/model_glm_moe_dsa.py) · [公开验收](session/attempt_10.report.json) · [独立验收](session/attempt_10.holdout.json)

## 公开验收过程

下表的两个概率列分别统计，各自分母为 100 条提示。两端同边界分段的第三列在本模型上无法评分。最高分 token 在每份可以完成数值比较的候选上都是 12/12 一致。

| 候选 | 提交轮次 | 公开完整词表逐项相等 | 最大 logits 绝对差 | 两端整段达标数 | 引擎分段对 HF 整段达标数 |
|---|---:|---|---:|---:|---:|
| 1 | 12 | 写入 KV cache 的算子要求宽度为 2 的幂 | — | — | — |
| 2 | 15 | 0/12 | 0.036133 | 73 | 76 |
| 3 | 18 | 张量的 8 与 840 两个维度不匹配 | — | — | — |
| 4 | 19 | 0/12 | 0.020462 | 76 | 77 |
| 5、6 | 21、25 | 各 0/12 | 0.020020 | 100 | 95 |
| 7、9 | 27、31 | 各 2/12 | 0.019531 | 100 | 95 |
| 8 | 30 | 专家权重变量名未定义 | — | — | — |
| 10 | 32 | 12/12 | 0 | 100 | 95 |

**第 9 与第 10 份的区别影响验收覆盖。** 第 10 份在每层注意力声明了名为 `steps` 的固定请求状态，每次前向只将计数器加一，数值没有参与模型输出。引擎对这类状态尚无共享前缀快照，会自动禁用跨请求前缀复用。唯一实质变化是该状态的声明和读写。相同的四个公开请求，第 9 份命中长度为 `[0,0,256,512]`，第 10 份为 `[0,0,0,0]`。这解释了为什么正式验收转为全等而 100 条提示的概率指标保持原值。概率测试本来就禁用跨请求复用，它仍会在同一请求内实际进行分段 prefill 和连续 decode。冻结发布的文件与第 10 份候选逐字节相同，SHA-256 为 `10ea03ab2941dc9f8ca96289e2df4670c010ea277370ae2d82f0535d04af5366`。[候选 9](session/attempt_9.py) · [候选 10 的计数器](session/attempt_10.py) · [引擎的前缀复用判断](../../../../nano-vllm/nanovllm/engine/model_runner.py) · [最终概率误差表](session/attempt_10.public_errors.json)

## 两种评分如何阅读

- 正式公开验收检查 12 个位置，包含 3 个不同长度提示的 prefill 末位、生成请求的 prefill 末位和随后 8 步 decode。每个位置比较词表中全部 154,880 个原始分数（logits）。12 个位置全部逐项相等后，才对同一份代码做独立输入验收。
- 公开误差表另取 100 条提示。对每一步的两组 logits 分别做 softmax 得到概率分布，计算总变差距离 `TV = 0.5 × Σ |pᵢ − qᵢ|`。每条提示产生 17 个 TV，分别对应 prefill 的末位和 16 步使用相同后续 token 的 decode。17 个距离的最大值不超过 0.01，该提示就计为达标。目标为至少 99 条达标。
- 误差表保存三种比较。第一列是两端整段 prefill，第二列是引擎分段对 Transformers 整段，第三列是两端按相同边界分段。每一列都继续测完 16 步 decode。JSON 中的 `summary.legacy` 要求同一提示的前两列同时达标，`summary.matched` 要求第一、第三列同时达标。原始误差表的 `replay` 保存了可复现的 token 编号和分段边界。

## 第 7 份候选与历史结果

第 4 份候选在长度 128 的公开层诊断中，首个可以配对的数值差异位于第 4 层的专家前馈模块输出。第 7 份候选在 `GlmMoeDsaMoE.experts_forward` 中，用 FP32 保存每个 token 的各个专家加权输出，按专家维度求和后才转回输入的 BF16。对照第 6 份，长度 128 和 256 的两个公开 prefill 由接近变为整个词表逐项相等。第 7 份的 12 个逐位置评分、生成 token 和前缀命中长度，逐字段复现了上次以人工修订种子开始的最终候选。两次的权重摘要、正式用例请求摘要均相同。[第 7 份候选](session/attempt_7.py) · [公开评分](session/attempt_7.report.json) · [历史对照](../prompt_rounding/new/attempt_4.report.json)

第 7 份候选两端都整段 prefill 时，100 条提示、每条 17 步中的最大 TV 为 0.000272。引擎分段对 Transformers 整段时，超限提示编号为 46、77、78、79、99，最大 TV 为 0.044380。以编号 46 为例，提示长度 128，引擎在第 64 个 token 后分段，第 1 步 decode 首次超限，TV 为 0.035400。该表的 `replay.input_ids` 和 `replay.forced_ids` 是这一次超限的原始提示和 16 步固定续写输入。[逐步误差及复现样本](session/attempt_7.public_errors.json)

在这份误差表中，100 条提示的 Transformers 同边界分段参照都因张量尺寸不匹配而缺失，第三列均为 `null`，无法给出这条路径的达标比例。正式 12 位置的参照走另一条已实现的路径，命中时重建前缀并逐 token 消费后缀。因而 95/100 能说明引擎分段与 Transformers 整段的输出差异，不能单凭这个数字归因到引擎的分段计算。[误差表中的分段参照实现](../../../port/explore/measurement.py) · [正式参照实现](../../../port/evaluate.py)

## 复现

在仓库根目录运行。新会话会使用配置的 API 额度。以下命令会将结果写到新的 `reproduction/` 子目录。

```sh
run_dir=nanovllm_selector/outputs/glm5_dsa_tiny/tv_cold
/usr/bin/python3 -B -u -m nanovllm_selector.port.iterate --explore \
  --model tmp/models/glm5-dsa-tiny --device 0 \
  --worker-image nanovllm-explore-worker:hf5.3.0 --hf-attention eager \
  --reasoning-effort max --timeout 900 --max-turns 72 --max-iters 6 \
  --out-dir "$run_dir/reproduction"
```

首阶段耗尽 6 份候选且仍有可修订的公开失败时，在上述命令中把 `--max-iters 6` 改为 `--max-iters 10`，加上 `--resume`，保留原输出目录。实际运行的首阶段、续跑日志和最终会话记录分别保存在 [driver.log](driver.log)、[resume.log](resume.log) 和 [session/trace.json](session/trace.json)。本地重放、工具调用和探针数据保存在 `session/`。可用 `git clean -ndX -- nanovllm_selector/outputs/glm5_dsa_tiny/tv_cold/` 预览未纳入 Git 的本地产物；确认不再需要续跑或检查后，将 `-ndX` 改为 `-fdX` 可清理预览中的文件。
