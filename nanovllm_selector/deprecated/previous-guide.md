> 历史手册，保留当时的操作步骤和实验结论。当前 Explore 入口与正式 TV 规则见[项目首页](../README.md)，各模型的新成绩见[同路径 TV 回归](../outputs/tv_acceptance_v1/README.md)。

# ModelPort：给新模型自动适配推理引擎

**一句话**：给一个 HuggingFace 模型目录和一个推理引擎，产出一份该引擎能直接加载运行的模型文件，
并用引擎里的数值证明它算得对。

当前目标引擎是 `nano-vllm/` 子模块。项目支持从已验证的参考图移植，也支持 agent 从本地 Transformers 源码和真实前向自行取证。首个主动探索跑通的模型是 DeepSeek-V3 tiny 的 FP32 检查点。[模型文件与验收](../outputs/deepseek_v3_tiny/README.md)

内部 DeepSeek 从空会话移植了四个已验证的 BF16 模型。Qwen3-0.6B、Llama-3.2-1B、MiniCPM5-1B 的第一版就通过严格验收。LFM2.5-1.2B-Base 的第一版在逐词生成时使用了上一步的卷积窗口，第二版改为先写入当前词元再计算。四份最终代码均通过公开、独立及两组额外长输入，184 个评分位置的完整词表分数全部逐项相等。四次会话均使用默认 Qwen3 接口示例和既有的 Llama 数值经验。[各模型的代码路径、逐次成绩和复现命令](../outputs/explore_baselines_20261125/summary.json)

另用 100 条提示对七个历史候选做了完整和分块 prefill，各接 16 步固定续写。单条提示的总变差距离上限暂定为 0.01。七个候选在完整路径均通过 100/100，同时要求分块路径达标时，DeepSeek-V3 tiny 和 Qwen3-Next tiny 达到 99/100 的实验标准。[逐模型结果、阈值扫描和复现方法](../outputs/tv_panel_100/README.md) · [33 个阈值的通过条数及首次超限阶段](../outputs/tv_panel_100/threshold_distribution.csv)

---

## 1. 模型移植

内部 DeepSeek 已在单张 MI100 上适配 Qwen4-Exp tiny 的文本主干。第 7 份候选在公开 12 个、独立 10 个评分位置的完整词表 logits 均与 Transformers 逐项相等。100 条公开提示各经过整段与分段 prefill，再沿相同词元历史续写 16 步；两侧使用相同分段时，1,700 个位置的完整词表也逐项相等。[模型代码、失败案例与最终误差表](../outputs/qwen4_exp_tiny/README.md)

### 参考图驱动的入口

```
HF 模型目录 ──① 抽参考图──> graph.json ──┐
                                        │
nano-vLLM 源码 ──② 引擎规约──> spec.yaml ┤──③ 交给 agent ──> nanovllm/models/<model>.py
                                        │         ↑
                        kernels/ 算子库 ─┘   nano-vllm/nanovllm/models/qwen3.py
                          （只读参考）         （同构模板）
```

| 步 | 做什么 | 产物 | 状态 |
| --- | --- | --- | --- |
| ① | 跑一遍 HF 模型，记录它实际做了哪些计算、谁吃谁、每个输入摆在第几个参数位 | `graph.json`（+ 五种人读视图） | 完成 |
| ② | 读引擎源码，写成"引擎对模型的要求"（must / toolbox / context） | `contracts/nanovllm/spec.yaml` | 完成 |
| ③ | 把图、规约、算子库、模板喂给 agent，生成模型文件，并在真实引擎里反复验证到数值对齐 | `outputs/iter_llama4/attempt_4.py` | Llama 单卡通过逐项相等验收 |

引擎已提供注册表、模型契约检查、权重装载核对和缓存绑定。新模型的计算若超出现有接口，在该模型的报告中记录可复现的缺口。

### 让 agent 主动探查模型

入口为 `nanovllm_selector.port.iterate --explore`。宿主机将引擎规约、Python 模板与模型配置交给 agent。agent 可以多次调用下列工具，按每次的结果决定下一步查什么。已有的计算图可用 `--graph` 作为补充材料。遇到输入相关的分支，agent 可用多组词元分别观察实际执行。

| 工具 | agent 给出的输入 | 返回的证据 |
| --- | --- | --- |
| `read_code` | HF 或引擎、模块路径或符号、视图、可选方法名 | 模块树、配置、权重名和形状，或带文件位置与摘要的已安装源码 |
| `run_model` | 提示词元、可选分段长度 `prompt_chunks`、后续词元、要记录的模块，可选 Python 探针 | 本次运行编号。每段提示和每个续写词元各占一步，逐步沿用原生模型返回的状态。默认一次处理整个提示 |
| `observe` | 运行编号，可选步数、模块、该模块第几次调用、端口 | 查看形状、类型、实际计算时的 stride（沿各轴移动一步跨过的元素数）和数值窗口，或列出已保存的张量 |
| `compare` | 两个已记录张量的完整地址 | 对完整张量核对形状、类型、有限性和逐项数值，指出差异位置 |

`run_model` 的 `hf` 和 `probe` 都加载当前 checkpoint 的 Transformers 原生模型。候选的执行数据来自正式验收与逐层诊断。`hf_path` 和 `engine_path` 分别标出两个实现中可观测的边界。探针访问原生模块上不存在的属性时，工具会返回 `next_read_code`，内含该对象在原生模块树中的真实路径。可以用它确认子模块，再用 `watch` 记录相邻模块的输入或输出。只需探针返回的张量时，传 `watch=[]` 可以避免保存整个根模块的词表输出。

要观察公开评分文本的前 540 个词元，可用 `public_prompt_length=540` 代替手写 `prompt_ids`，并用 `prompt_chunks=[256,284]` 指定两次原生前向。宿主提供本次公开文本，worker 用 checkpoint 的分词器取出真实词元并记录摘要。分段描述这次探查的调用顺序。正式评分还会按此前各请求实际产生的状态复用前缀。观测与评分都启用 PyTorch 确定性算法。原生运行的全词表超过单张量存储上限时，按块校准全部分数、形状、类型和有限性，差异会标为 `unreliable`。[540 词元的实际张量与校准记录](../outputs/deepseek_v3_tiny/max_context_ab/native_prefix/report.json)

在 DeepSeek-V3 tiny 上，给 `run_model` 的提示词元是 `[2, 7, 9]`，随后依次输入 `[3, 11]`。监看 `model.layers.1.mlp.gate`（第二层的专家路由器）时，运行结果中有这样一个张量地址。

```text
step=0  module=model.layers.1.mlp.gate  call=0  port=output.0
```

加上本次 `run_id` 就能查看数值。`output.0` 形状为 `[3, 6]`，每行是一个提示词元实际选出的 6 个专家编号。第一行是 `[82, 119, 156, 90, 141, 152]`。`output.1` 是同形状的专家混合权重。`step=1` 对应第一次逐词生成，此时每个输出形状为 `[1, 6]`。模块重复调用时由 `call` 区分同一步内的不同调用。[原生观测](../outputs/deepseek_v3_tiny/tool_check/smoke.json)

agent 还可提交 Python 探针，自己实现一个待验证的计算，用 `compare` 将完整输出与原生模块的独立记录逐项对照。工具自测中，探针复制路由结果后将一个专家编号加一，预填充和两步生成都找到了具体行列，未改动的编号与混合权重均逐项相等。每次原生观测还会与移除记录钩子后的同输入前向对照，核对整步词表分数和可见状态。探针产生的张量带有来源标签。正式验收在两个独立进程运行 nano-vLLM 和 Transformers，对齐词元历史，逐项比完整词表。通过公开用例的同一份候选再使用独立输入复验。[探针对照结果](../outputs/deepseek_v3_tiny/tool_check/controls.json)

**项目与容器。** 源码位于 `port/explore/`。原有 `nanovllm-selector-rocm-dev` 用于日常开发和既有回归。隔离执行镜像沿用开发容器的 ROCm 基础层，额外安装锁定的 Python 依赖。构建命令和离线 wheel 准备方法见 [Dockerfile](../port/explore/Dockerfile)。宿主机进程持有接口配置，临时容器只取得此次调用需要的只读代码、模型和本次写入位置。更换模型时可复用该镜像。

当前模型入口使用 Transformers 的 `AutoModelForCausalLM`，验收范围是单卡文本自回归推理。可按模型选择执行镜像，同一镜像可以服务多个模型。默认的 `nanovllm-explore-worker:local` 使用 Transformers 4.57.3。需要 5.3.0 原生实现的模型可加 `--worker-image nanovllm-explore-worker:hf5.3.0`。Qwen4-Exp 使用原生实现所在的 5.16.1 镜像 `nanovllm-explore-worker:hf5.16.1`。这些镜像共享 ROCm 和 PyTorch 基础层，各自按带 SHA-256 的依赖锁构建。宿主在本次运行第一次调用时解析本地镜像 ID，后续容器使用该 ID。`run_model` 的返回和候选验收报告记录 `worker_image`，HF 观测与评分报告还记录实际的 `transformers_version`。

**在 GPU 0 复现 GLM-5 tiny 的一次原生观测。** 以下命令从本地模型目录读入权重，先送 64 个词元，再依次送入词元 100、200。观察第一层注意力的索引器（为每个查询位置选出要关注的历史位置）。完整 agent 会话的 `iterate --explore` 也接受同一个镜像参数。

内部 DeepSeek 从空会话写出的 GLM-5 tiny 单卡模型在关闭跨请求前缀复用时，通过公开 12/12 和独立 10/10 的完整词表逐项验收。保留复用的候选公开 2/12，最高分 token 为 12/12。100 条提示的概率对照中，两端整段 prefill 有 100 条达标，引擎分段对 Transformers 整段有 95 条达标。双方按相同边界分段的参照在该模型上报尺寸错，缺少评分。[模型文件、逐步误差和复用条件](../outputs/glm5_dsa_tiny/tv_cold/README.md) · [早期专家舍入与前缀对照](../outputs/glm5_dsa_tiny/prompt_rounding/README.md)

```sh
python -B -m nanovllm_selector.port.explore \
  --model tmp/models/glm5-dsa-tiny --device 0 \
  --worker-image nanovllm-explore-worker:hf5.3.0 --hf-attention eager \
  --out-dir nanovllm_selector/outputs/glm5_manual --tool run_model <<'JSON'
{"target":"hf","public_prompt_length":64,"decode_ids":[100,200],"watch":["model.layers.0.self_attn.indexer"]}
JSON
```

两版使用相同的工具参数。宿主指定执行环境，worker 根据 Transformers 的原生方法准备本步输入，并检查实际送入的词元与请求末段一致。本例三次索引器输出的形状依次为 `[1,64,64]`、`[1,1,64]`、`[1,1,64]`，三个维度依次是批大小、本步查询数和每个查询选出的位置数。[固定权重、镜像 ID 与实测结果](../outputs/hf53_compat/summary.json)

`--hf-attention` 由操作者选择 Transformers 的注意力实现，适用于源码探查、观测和验收参照。省略时使用模型在该版本的默认实现。GLM-5 tiny 的默认 `sdpa` 在第 65 个词元处，逐词续写与从头计算的最大分数差为 0.04883，超过参照自检上限 0.03491。`eager`（逐项执行原生 PyTorch 操作）通过了同一自检。要再核对这三步的完整词表分数，可以运行下列探针。它独立调用官方 `generate`、项目验收参照和探索前向，要求三者在相同词元历史上逐项相等。更换镜像或注意力实现时请使用新的会话输出目录。

```sh
python -B -m nanovllm_selector.port.explore \
  --model tmp/models/glm5-dsa-tiny --device 0 \
  --worker-image nanovllm-explore-worker:hf5.3.0 --hf-attention eager \
  --out-dir nanovllm_selector/outputs/glm5_manual --tool run_model \
  < nanovllm_selector/outputs/hf53_compat/compare_request.json
```

从仓库根目录运行，宿主机 Python 需要 PyYAML 和 Docker CLI。

```sh
/usr/bin/python3 -B -u -m nanovllm_selector.port.iterate --explore \
  --model tmp/models/deepseek-v3-tiny-katuni4ka --device 0 \
  --out-dir nanovllm_selector/outputs/deepseek_v3_tiny/active \
  --max-iters 6 --max-turns 44
```

探索默认最多 64 轮、6 份候选。每轮都会显示当前候选的提交期限。按默认预算，第一份候选最迟在第 11 轮提交。提前提交后，剩余候选平分余下轮数。agent 可在同一轮查询多个已知模块的源码、权重和引擎接口。宿主逐个返回调用结果。需要模块树给出路径，或需要 `run_model` 给出张量地址时，agent 取得回执后再发起依赖该结果的查询。首版进入引擎后，后续轮次根据公开的实际运行结果修订。

**当前 `--explore` 的正式标准是同路径 TV（`matched_tv_v1`）。** 公开与独立各有 100 条基础提示。nano-vLLM 和 Transformers 分别做一次整段 prefill、一次相同边界的分段 prefill，然后消费完全相同的 16 个续写 token。每个位置在 CPU 上把完整词表 logits 按温度 1 转为 FP64 概率，计算 `TV = Σ|pᵢ−qᵢ|/2`。每条提示 34 个位置均 ≤ 0.01 时计入达标率。任何一个位置 > 0.10、候选 logits 非有限、错误词表形状或错误的输入 token/位置，都会使该候选失败。达标率越高越好，低于 99% 仍可通过。原 12/10 位置的精确评分保存在 `exact_diagnostic` 和逐位置字段，供历史对照。

**跨请求复用另测 100 对请求。** 先计算 `A=P+X`，再在同一引擎请求 `B=P+Y`。冻结的 P 为一页 256 个 token，X 和 Y 从页边界分叉。检查 B 实际只处理后缀、沿用正确位置，再与 Transformers 在相同边界保留的 P 状态对照，按 1 次 prefill 末位和 16 步 decode 计分。候选实际关闭复用时该项失败。宿主已独立确认引擎缺少必要的状态快照时，可在运行前提供 `--prefix-limitation 文件.json`，字段为权重摘要 `checkpoint_sha256`、原因 `reason`、独立证据 `evidence`。报告据此限定为基础生成验收。同路径 Transformers 参照缺测时，该项无法通过。

公开报告 `attempt_N.report.json` 的 `tv_report` 给出各路径逐步 TV、预计与实际命中、可测样本数、首个超过 0.01 和首个严重错误及其复现输入。每列的第 0 步是 prefill 末位，第 1 至 16 步是 decode。看 `summary.base` 与 `summary.prefix` 时，`passed` 表示达到 0.01 的样本数，`outcome` 才是该项能力的验收结论。例如 100 条全部实测，其中 95 条达标、最坏一步为 0.04 且各项结构检查通过，该项能力仍然通过。若有一条的某一步为 0.11，该项失败。

复现基础路径时，按 `chunk_ends` 的相邻差值构造 `prompt_chunks`，再喂入 `forced_ids`。复现跨请求复用时，用 `prefix_ids` 作 P、`source_suffix_ids` 作 X、`target_suffix_ids` 作 Y。短上下文可以单独截短 Y，基础路径保留原长。已观察到整页命中的 checkpoint 会保留这项回归要求。

宿主冻结执行源码、镜像、权重、语料和分词器，校验每份完整词表文件与对应样本的绑定。公开集允许多轮改进，先比较必测能力中较低的达标率，再比较平均达标率及最坏 TV。最终只对择优冻结的一份代码运行独立集，报告为 `attempt_N.holdout.json`。历史 exact 会话保留原报告，新协议使用新的输出目录。0.10 是经验界线。一些 tiny-random 模型的输出分布很平，打乱词表后仍可能低于该值。[阈值校准与真实模型回归](../outputs/tv_acceptance_v1/README.md)

主动探索默认使用 `max` 思考强度。通过 `--llm-model deepseek-flash --reasoning-effort max` 可显式指定本次配置，`--reasoning-effort off` 可复现原先关闭思考的配置。服务返回的模型名、思考 token 计数和结束原因写到标准输出。供同一 API 续跑的私有响应数据存放在本次输出目录的 `.chat-replay/`，它与可分享的工具调用和验收报告分开。删除该目录会丢失相应的完整续跑上下文。[DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)

每次使用新的输出目录，保留最初的上下文 `prompt.json`、逐次工具调用 `tools.jsonl`、各版 `attempt_N.py`、常规与独立验收报告和会话汇总 `trace.json`。两个用例均通过后，宿主在同一目录生成最终 `model_<model_type>.py`，并在汇总的 `accepted_model` 字段记录文件名。运行记录和张量也归入本次输出目录。

构建用的 wheel 在 `tmp/explore-worker-build/`，本次 Docker 构建客户端的临时数据在 `tmp/explore-worker-client/`。需要回收空间时可删除这两个目录。执行镜像可留给下个模型复用，也可用 `docker image rm nanovllm-explore-worker:local` 单独移除。完整本地张量在各次运行的 `runs/`，删除某次运行的该目录后可保留候选和最终报告，但该次张量地址将无法再查询。

恢复中断的探索时，使用原命令、相同的输出目录并加 `--resume`。`--max-turns` 和 `--max-iters` 是整个会话的累计上限。宿主重建已完成的工具对话，复用同一批张量地址，并为产生候选和根据验收报告修订代码留出轮次。

引擎版本更新后，可以指定一个新输出目录并加 `--from-candidate 上一轮/attempt_N.py`。宿主会原样保存这份文件，在新环境重新验收，再把真实失败反馈给 agent。报告中 `reference.scored_input_shapes` 记录每个评分位置实际送入 Transformers 的张量形状，包括命中历史前缀时剩余的后缀。独立输入只用于检验冻结候选。

标准公开输入发生数值差异时，`attempt_N.diagnosis.json` 对照可配对的模块输入和输出。prefill 失败时重跑相应提示；各次 prefill 均通过且生成请求未复用共享前缀时，按报告中的 token 重建历史，只观测最早失败的 decode 步。重放得到的 token 历史须与公开报告一致。共享前缀或旧报告缺少必要历史时，给 agent 的反馈标明只观测了 prefill。自定义公开文本目前通过正式报告提供逐步分数差异。诊断报告还列出前一个匹配边界、首个数值差异以及未配对的路径数量。状态缓冲区内部的读写仍需结合源码和探针判断。LFM 的旧候选在第一个 decode 步首次出现可比较的数值差异，位置是第 0 层卷积的输出投影输入，2,048 个元素中有 2,046 个不同。[失败候选的层诊断](../outputs/engine_feedback_checks/lfm_attempt_1_decode_1.json) · [通过候选的对照](../outputs/engine_feedback_checks/lfm_attempt_2_decode_2.json)

要让内部 agent 排查另一段实际文本或不同的历史前缀比例，可以加 `--public-case 用例.json`。文件的 `text` 存放文本，`lengths` 是依次请求的前缀长度，例如 `[300, 540, 777]`。宿主把用例与候选一起冻结，将公开失败报告送回 agent。续跑沿用冻结用例。该输入用于逐位置诊断，正式 TV 评分使用独立冻结的两套百条语料。[可复现的公开用例](../outputs/deepseek_v3_tiny/max_context_ab/public_case.json)

外部编码 agent 可以使用同一套命令行接口。用 `--context` 取得与在线后端相同的初始上下文和四个工具定义，再按需要向 `--tool 工具名` 的标准输入写入一组 JSON 参数。每次调用输出一个 JSON 对象，同一输出目录保留观测张量与 `external_tools.jsonl`。例如下面两条命令分别获取上下文与原生模块树的前八项。

```sh
model=tmp/models/deepseek-v3-tiny-katuni4ka
out=nanovllm_selector/outputs/deepseek_v3_tiny/external
/usr/bin/python3 -B -m nanovllm_selector.port.explore --model "$model" --out-dir "$out" --context
printf '%s\n' '{"target":"hf","view":"tree","limit":8}' | \
  /usr/bin/python3 -B -m nanovllm_selector.port.explore --model "$model" --out-dir "$out" --device 0 --tool read_code
```

项目内部的 DeepSeek API 在单张 MI100 上从空会话开始，调用四个接口并生成了 DeepSeek-V3 tiny 的适配代码。第六版通过标准公开与独立用例，额外前缀比例暴露了一个末位误差。内部 DeepSeek 使用自己的候选和公开反例再次修订。最终文件在六组输入上通过 70/70，7,168,000 个 FP32 词表分数逐项相等。历史上的 Codex 候选和旧配置下最佳 7/12 的 DeepSeek 会话各自保留。[内部 DeepSeek 最终模型](../outputs/deepseek_v3_tiny/max_context_ab/refinement/model_deepseek_v3.py) · [生成过程与实测](../outputs/deepseek_v3_tiny/max_context_ab/README.md)

### 三种新注意力模型

| 顺序 | 模型 | 本轮关注的行为 | 进度 |
| --- | --- | --- | --- |
| 1 | DeepSeek-V3 tiny-random | MLA 的内容键与位置键、宽度不同的 K/V、MoE 专家路由 | 内部 DeepSeek 完成适配，标准公开 12/12、标准独立 10/10、四组额外前缀 48/48。旧跨样本图通过 33/34 项。[完整实测](../outputs/deepseek_v3_tiny/max_context_ab/summary.json) |
| 2 | Qwen3.5-0.8B-Base | Gated DeltaNet 跨步读写矩阵状态，完整注意力的输出门控 | 待执行，先用纯文本 tiny，再验官方 0.8B 文本路径 |
| 3 | GLM-5 架构 tiny-random | DSA 索引器按当前输入筛选历史位置 | 内部 DeepSeek 冷启动产物关闭跨请求前缀复用后，公开 12/12、独立 10/10 逐项相等。保留复用的候选公开 2/12。[实测记录](../outputs/glm5_dsa_tiny/tv_cold/README.md) |

另用原生 Transformers 支持的 Qwen3-Next MoE tiny 实测了 Gated DeltaNet。内部 DeepSeek 从空会话根据权重加载异常、前向张量维数异常修订两次，第三份候选通过公开 12/12、独立 10/10、分块边界 12/12，共 5,165,824 个 BF16 词表分数逐项相等。原生对照中清零三层历史矩阵后，有 138,203 / 151,936 个下一步词表分数变化，最高分 token 相同。[最终模型、三次提交与原生对照](../outputs/qwen3_next_moe_tiny/README.md)

每个模型分别记录结构证据、引擎能力、agent 生成结果与单卡数值验收。Qwen3、Llama-3.2、MiniCPM5、LFM2.5 的既有候选已在同一引擎 main 复验，共 88/88 个位置，10,478,336 个 BF16 分数逐项相等。[既有模型回归](../outputs/explore_regression/engine_ba57abd/summary.json) · [分阶段计划与用例](../../docs/superpowers/plans/2026-11-23-attention-models.md)

---

## 2. 目录

```
nanovllm_selector/
├── extract/           ① 参考图：loader / recorder / decompose / edges / template / replay / render / cli
├── port/              ③ 生成与验证
│   ├── prompt.py        拼 prompt：任务 + 参考图 + 引擎规约 + 算子索引 + 同构模板
│   ├── generate.py      调模型、剥代码块、静态校验
│   ├── cli.py           单次生成（--dry-run 可只看 prompt）
│   ├── evaluate.py      在真实引擎里跑候选，抓 prefill logits 与 HF 比（子进程）
│   ├── iterate.py       生成 → 评测 → 回灌真实报错 → 重试，轮数封顶
│   ├── explore/         主动查源码、取观测、保存张量、隔离执行与验收
│   └── demo.py          用生成的模型真生成一段文字，并与 HF 对照
├── outputs/           模型、计算图和验收结果
├── fixtures/          测试夹具（Llama-3.2-1B 的 config.json）
└── test_*.py          单测

contracts/nanovllm/spec.yaml   ② 引擎规约
kernels/                       算子库：index.md + 9 类实现（只读、只参考，不调用）
docs/model-port-plan.md        设计文档
```

---

## 3. 快速上手

前提：容器已启动，模型在 `tmp/models/` 下。

```bash
# 0. 进容器（工作目录 /workspace）
docker exec -it -w /workspace nanovllm-selector-rocm-dev zsh

# 1. 重建 Llama 参考图和五种视图
python -B -m nanovllm_selector.extract.cli \
    --model nanovllm_selector/fixtures/llama-3.2-1b --seq-len 5 \
    --outdir nanovllm_selector/outputs/graph_llama32_1b --check

# 2. 只拼 prompt 不发请求，确认材料齐了
python -B -m nanovllm_selector.port.cli --dry-run \
    --graph nanovllm_selector/outputs/graph_llama32_1b/graph.json

# 3. 用已有的生成结果真跑一段文字（最直观）
python -B -m nanovllm_selector.port.demo \
    --model tmp/models/llama-3.2-1B \
    --candidate nanovllm_selector/outputs/iter_llama4/attempt_4.py \
    --prompt "The capital of France is"
```

---

## 4. `demo.py`：最直观的那个入口

用 `demo` 手动运行 agent 生成的 Python 模型。以下命令在宿主机执行，使用已启动的项目容器和 GPU 0。它直接读取已有权重与候选文件，无需调用生成代码的 API。

```bash
docker exec -w /workspace -e HIP_VISIBLE_DEVICES=0 nanovllm-selector-rocm-dev \
  python -B -m nanovllm_selector.port.demo \
  --model tmp/models/qwen3-next-moe-tiny \
  --candidate nanovllm_selector/outputs/qwen3_next_moe_tiny/engine_feedback/model_qwen3_next.py \
  --prompt 'The capital of France is' --max-tokens 8 --teacher-forced 8 --exact
```

前两行生成结果分别是 Hugging Face Transformers 的贪心续写和 nano-vLLM 加载候选后的自由续写。随后按引擎实际生成的 token 历史重新运行 HF 参照，逐步对照采样前的完整词表分数。第一行 `prefill` 预测第一个新 token；后面的 `decode` 行逐个读取历史缓存。Qwen3-Next tiny 的权重为随机值。要观察训练模型的自然语言，把上面的两个路径换成 `tmp/models/llama-3.2-1B` 和 `nanovllm_selector/outputs/explore_baselines_20261125/llama/model_llama.py`。

### 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model` | 必填 | HF 模型目录，**必须含权重**（demo 要真跑） |
| `--candidate` | 必填 | 候选 `.py` 文件，在文件中定义 checkpoint 配置声明的模型类 |
| `--arch` | 检查点声明的架构 | 注册到 `models.ARCH` 的名字 |
| `--prompt` | `The capital of France is` | 提示词 |
| `--max-tokens` | `40` | 生成多少个 token |
| `--temperature` | `1e-8` | 引擎的极低温采样接近贪心，并列时可能选出不同词元 |
| `--teacher-forced` | `24` | 最多比较多少个实际生成位置，包含 prefill；`0` 表示只看文本 |
| `--exact` | 关 | 开启后，所有被检查位置的分数类型和值逐项相同才返回 0；默认比较首选 token |
| `--no-hf` | 关 | 跳过 HF 参照，只让引擎生成 |

### 早期候选的实际输出（`iter_llama2/attempt_3.py`）

```
[HF  ] ' Paris. It is the most visited city in the world. It is also the most
        expensive city in the world. The average cost of living in Paris is
        2.5 times higher than the average'

[引擎] ' Paris. It is the most visited city in the world. It is also the most
        expensive city in the world. Paris is a city of art, culture, and
        history. It is also a city'

自由生成：23/40 个 token 相同，从第 23 个开始分叉
同一前缀逐位置 argmax：23/24 相同
```

### 怎么读这个结果

- 自由生成一旦选了不同的 token，后续两边就会读到不同的上文。分数表始终给两边相同的上文。
- `cosine` 是两个完整词表向量的余弦相似度，`max_abs_diff` 是其中最大的逐项绝对误差。最后一列显示 HF 首选 token 在两边的原始 logit。只看相似度或首选 token 可能漏掉其他词元的分数差异，`--exact` 会检查整个词表。
- 需要把每个词元的原始分数保存下来时，使用第 6.4 节的 `evaluate --logits-out`。

### 一个已经踩过的坑

demo 先运行引擎，将需要比较的分数复制到 CPU；退出引擎并清理显存后再加载 HF 模型。两份模型顺序使用同一张卡。

---

## 5. 第一步：抽参考图（`extract/`）

给一个模型目录，在 Hugging Face 模型实际运行时记录运算顺序、每个节点用到的数据和模型保存的缓存。

```bash
python -B -m nanovllm_selector.extract.cli \
    --model tmp/models/Qwen3-0.6B \
    --phases prefill,decode --decode-steps 2 --shape-probes \
    --outdir nanovllm_selector/outputs/graph_qwen3 --check
```

| 参数 | 说明 |
| --- | --- |
| `--model` | 本地模型目录；有 `config.json` 就能抽（默认随机初始化，不读权重） |
| `--weights` | 加载真实权重（默认关闭） |
| `--phases` | 默认 `prefill,decode`，只看初始提示可传 `prefill` |
| `--dtype` / `--device` | 默认 `float32` / `cpu` |
| `--seq-len` | 默认 8 个 token |
| `--batch-size` | 主样本并行输入的序列数，默认 1 |
| `--decode-steps` | 连续录制的生成步数，命令行默认 2，可看到“读已有缓存、更新、下一步再读”的全过程 |
| `--shape-probes` | 命令行默认开启。用批大小和提示长度 (1,5)、(1,17)、(2,5) 推断各轴，再用独立输入 (2,11) 检验。快速单样本检查可用 `--no-shape-probes` |
| `--no-collapse` | 不做层模板折叠，输出 28 层全部实例 |
| `--text` / `--summary` / `--mermaid` / `--json` | 打到 stdout 的人读视图 |
| `--out` / `--outdir` | 只写 JSON / 一次写六种视图 |
| `--check` | 跑对账，未通过退出码 1 |

六种产物：`graph.json`（机器读）、`graph.md`、`graph.mmd`、`graph.dot`、`graph.svg`、`graph.html`（推荐人看）。

**图是什么**：一次真实前向的流水账，只记录事实，不做决定。
节点 = 一次模块调用（`nn.Linear` 内部的 `t + mm + view` 算一个 matmul 节点）；
两次模块调用之间不合并——所以 nano-vLLM 里的四处融合（`add_rms`、`qkv_proj`、`gate_up_proj`、`SiluAndMul`）
在图里分别是 2 / 3 / 2 / 2 个节点，一处都没有提前合并。

**输入是算出来的**：节点输入 = `consumed − produced − state`（簇内所有算子吃掉的张量，
减去自己产出的，再减去权重/buffer），并做覆盖等式断言。这样"去重时把 sin 丢掉"这类静默错误会当场炸。

**四层防线**：

| 层 | 管什么 | 结果 |
| --- | --- | --- |
| ① 集合差 + 断言 | 输入不再靠人工判断 | 覆盖等式不成立就进 `conflicts` |
| ② 三条机械不变量 | aten 全覆盖 / 张量有主 / 入参有槽 | Qwen3：`2412 = 1359 进节点 + 628 只透明 + 425 两者都算` |
| ③ 逐节点重放 | 用录制的输入独立复算，每个对外输出都比较尺寸、类型和数值 | 跳过节点、丢输出、交换同形输出都会使检查失败 |
| ④ decode 与状态 | 记录本层实际保存的键和值，标出下一步读的是前一步哪个输出 | 每次读写都保留两端的槽位，找不到张量编号就报错 |

各阶段单独对账。`--shape-probes` 另外验证各维度的关系，图和 Agent 的输入里都保留每个槽位的实测尺寸。B 表示序列数，S 表示当前输入长度，P 表示已有缓存的位置数。与配置及缓存读写身份能对应上的轴会标明字段名；固定数字只表示几次实测取值相同，未确定的关系记为 `?`。

---

## 6. 第三步：生成与验证（`port/`）

### 6.1 只看 prompt

```bash
python -B -m nanovllm_selector.port.cli --dry-run
```

打印任务、参考图、引擎规约、算子索引和模型模板的字符数。抽取的阶段、尺寸样本和引擎数值示例都会影响总长度。逐项相等模式会附上 `port/exact_reference.md` 中单卡实测过的运算顺序、数据布局和舍入位置。

### 6.2 单次生成

```bash
python -B -m nanovllm_selector.port.cli \
    --graph nanovllm_selector/outputs/graph_llama32_1b/graph.json \
    --out nanovllm_selector/outputs/llama_gen.py
```

省略 `--out` 时写入 `nanovllm_selector/outputs/generated.py`。从环境变量取 `DEEPSEEK_API_KEY` / `DEEPSEEK_API_BASE` / `DEEPSEEK_MODEL`；
`.env` 里的值需要先 `export`，`make_llm()` 不读 `.env`。

### 6.3 计算图驱动的迭代生成

下面的入口使用已验证计算图和原有评测进程。主动调用工具与双容器验收的入口见上文“让 agent 主动探查模型”。

```bash
python -B -m nanovllm_selector.port.iterate \
    --model tmp/models/llama-3.2-1B \
    --graph nanovllm_selector/outputs/graph_llama32_1b/graph.json \
    --spec contracts/nanovllm/spec.yaml \
    --kernels kernels/index.md \
    --template nano-vllm/nanovllm/models/qwen3.py \
    --out-dir nanovllm_selector/outputs/iter_llama5 \
    --max-iters 3
```

项目 Compose 将宿主仓库的引擎规约和算子索引只读挂载到容器的 `/workspace/contracts` 与 `/workspace/kernels`。早期已启动的容器仍从 `tmp/port-deps/` 读取副本，使用前须与仓库版本核对。本次已验收的四个候选按生成顺序保存在 `outputs/iter_llama4/`，其中第四个根据第三个的评测反馈续跑生成。

每轮写 `attempt_N.py`，并在**子进程**里跑真实引擎：

- 把候选类注入 `models.ARCH`，构造 `LLM(...)`；
- 三档长度 128 / 256 / 768 各跑一次 prefill，抓那一份 logits（构造时的 warmup 要跳过）；
- 再对最长的那条跑一次生成，抓 prefill 之后的 8 步 logits——这几步是真的在读 KV cache；
- Hugging Face 从原始提示独立建立缓存，随后逐个输入引擎实际生成的词元。引擎命中历史提示前缀时，报告的 `cached_prefix_tokens` 记录复用长度，HF 从自己先前计算的缓存中取相同前缀，以相同的输入长度执行。每步比较整个词表，包括连续生成的第一份分数。
- 单卡的默认判据要求所有分数均为有限数且逐项相等，报告记录 `exact`、最大绝对差、余弦相似度及首选词。两种精度模式都要求抓全指定步数。`evaluate` 和 `iterate` 均可用 `--no-exact` 复现既有的近似验收标准（首选词相同、最大绝对差 ≤ 2、余弦相似度 ≥ 0.999）。下文历史实验的“通过”按当时的近似标准统计。
- 严格验收在两端同时开启 PyTorch 确定性算法，结束后恢复调用前的设置。这样相同硬件、相同输入的参考计算可重复；报告里可核对 `deterministic_algorithms`。在本机，255 个词元后第一次生成时，未开启此选项的 HF 自身重复运行也出现过 0.125 的最大差。

失败时把**真实报错**和每档数字回灌给模型，而不是用自然语言说"再检查一下"。

`--max-iters` 用完就停，留下每一轮的文件和报告。

### 6.4 单独评测一个文件

```bash
HIP_VISIBLE_DEVICES=0 python -B -m nanovllm_selector.port.evaluate \
    --model tmp/models/llama-3.2-1B \
    --candidate nanovllm_selector/outputs/iter_llama4/attempt_4.py \
    --tp 1 --lengths 128,256,768 --decode-steps 8 --exact \
    --report nanovllm_selector/outputs/iter_llama4/verified.json \
    --logits-out nanovllm_selector/outputs/iter_llama4/logits.pt
```

退出码 0 通过。失败阶段会写明是 `load`（装载）、`class`（找不到类）、`run`（引擎里跑挂）还是 `compare`（数值不符）。
`--decode-steps` 控制逐 token 走 KV cache 的步数，设 0 就退回"只验 prefill"。

报告里 `comparisons` 是 prefill（每个长度一条），`decode.items` 是逐步的 KV cache 验证，每条都带 `max_abs_diff` 和 `cosine`。

---

## 7. 引擎侧基底（`nano-vllm/` 里补的四件事）

引擎启动时依次做四个动作，每个都有明确的失败提示：

| 动作 | 位置 | 行为 |
| --- | --- | --- |
| 找到它 | `nanovllm/models/__init__.py` | `ARCH` 按 `config.architectures` 查表；查不到时列出"config 要的"和"已注册的" |
| 验它 | 同上 `check_model_contract()` | 构造前检查 `forward(input_ids, positions)`、`compute_logits`、`packed_modules_mapping` |
| 装它 | `nanovllm/utils/loader.py` | 装完核对：checkpoint 有模型没有 → 报键名；模型参数没被填 → 报参数名；支持 `ignored_weight_keys` |
| 绑它 | `nanovllm/engine/model_runner.py` | 按实际持有 K/V 的模块数分配分页缓存并逐层绑定；具有固定请求状态的层由请求状态池管理 |

`model_runner.py` 里原本写死 `Qwen3ForCausalLM` 的两行，改为 `resolve_model_class(hf_config)` + `self.model_cls(hf_config)`。

---

## 8. 实测结果

### Qwen3-0.6B 单卡严格验收

在同一张 MI100 上，旧候选的 12 个位置均选中与 Transformers 相同的首选词，但每个位置的完整词表分数都有差异。第一次差异出现在第 0 层输入归一化。用同一份输入复算，归一化结果先转回 BF16 再乘权重时逐项相等，延后舍入则逐项复现旧实现。

本地修订候选在 128、256、768 词提示与连续生成共 12 个位置通过严格比较，另一段 255 词提示与生成共 10 个位置也通过。每个位置比较全部 151,936 项，最大绝对差均为 0。后续单卡严格回归使用 `outputs/qwen3_exact/model_qwen3.py` 和 `--exact`。该候选由本地修订得到，agent 自动生成的历史记录另存于 `outputs/iter_qwen3/`。[对照实验与复现命令](../outputs/qwen3_exact/README.md)

### Llama 单卡严格验收

当前 Llama 图含 60 个节点模板、85 条边和 685 次实际计算，覆盖提示阶段与两次连续生成。长度 128、256、768 的三个提示、连续生成首步及后续八步，共比较 12 对完整词表分数，每对 128,256 项，最大绝对差为 0。长度 255 的独立提示跨缓存块生成八步也全部逐项相等。各步数据及产物路径见第 12 节。

### Llama 多卡推理

在这台机器无桥接的 MI100 GPU 0–3 上，进程设置 `NCCL_P2P_DISABLE=1` 后，同一候选以双卡和四卡完成了近似数值验收。单请求续写延迟中位数分别为 36.2 和 33.8 毫秒。物理卡号核对、通信等待计时及复现命令见 [多卡实测报告](../outputs/tp_llama_0_3/README.md)。

### 早期参考图

| 模型 | 模板节点 | 边 | 实例节点（prefill / +decode） | 对账 |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B | 22 | 29 | 453 / 905 | 20/20 |
| Llama-3.2-1B | 20 | 27 | 229 / 457 | 16/16 |

Llama 每层 14 个节点（没有 q/k norm），16 × 14 + 5 = 229；重放全部通过。

### 迭代生成（Llama-3.2-1B）

| 轮 | 结果 | 引擎或比对给出的原因 |
| --- | --- | --- |
| 1 | 装载失败 | `lm_head.weight` 没被填充：`lm_head.weight.data = embed.weight.data` 是两个独立参数 |
| 2 | 数值不过 | 直接用了 `get_rope`（只认 `rope_theta`），llama3 缩放没实现；768 长度余弦 0.9975 |
| 3 | 通过 | 自己写了 `LlamaRotaryEmbedding` + `_llama3_inv_freq`；三档余弦 0.999846 / 0.999905 / 0.999895 |

一个必须记住的教训：第一轮只比 5 个 token 时第 2 轮就"通过"了——**假通过**。
把长度拉到 768 后，同一份错实现的误差随长度单调增长（0.30 → 0.58 → 1.17），
才和真正的实现错误区分开。短序列看不出 rope 的问题。

---

## 9. 环境

- 容器 `nanovllm-selector-rocm-dev`，仓库挂载在 `/workspace`（`nano-vllm/` 只读）。
- Python 3.12.3，PyTorch `2.12.0+rocm10.0.0`，transformers `4.57.3`，Triton `3.8.0`。
- 模型：`tmp/models/Qwen3-0.6B/`（有权重）、`tmp/models/llama-3.2-1B/`（有权重，2.48GB，来自 modelscope）。
- API key 放 `nanovllm_selector/.env`，运行前 export。
- 父仓库和 `nano-vllm/` 子仓库都在 `main` 开发和运行。更新引擎时，先把子仓库提交推送到 fork 的 `main`，再在父仓库 `main` 记录相同的引擎提交。新环境的初始化及运行前检查见[贡献指南](../../AGENTS.md)。

---

## 10. 测试

MiniCPM5-1B 已完成单卡端到端验收，报告包含计算图、生成的模型代码、完整词表分数对比，以及缓存换块与多结束词测试。[MiniCPM5-1B 验收报告](../outputs/minicpm5_1b/README.md)

LFM2.5-1.2B-Base 含 10 个短卷积层和 6 个注意力层。单卡已验证真实权重计算图、每请求卷积窗口、不同长度提示和双请求换序生成。报告列出逐值比对、生成过程中定位的误差及分块计算的验证范围。[LFM2.5 验收报告](../outputs/lfm25_1_2b/README.md)

```bash
# 容器内，工作目录 /workspace
python -B -m unittest nanovllm_selector.deprecated.graph_port.tests.test_extract          # 31 项，约 80 秒
python -B -m unittest -v nanovllm_selector.deprecated.graph_port.tests.test_graph_contracts
python -B -m unittest nanovllm_selector.deprecated.graph_port.tests.test_port        # 29 项
python -B -m unittest nanovllm_selector.deprecated.graph_port.tests.test_port_iterate     # 13 项
python -B -m unittest discover -s nano-vllm/tests -v          # 引擎 16 项
```

`test_extract` 一组需要真实模型目录，缺目录时整组跳过，可用 `EXTRACT_MODEL` 覆盖。

---

## 11. 遗留：旧的 MLP 选择 demo

`run_selector.py` / `agent.py` / `candidates.py` / `baseline.py` 是第一阶段的东西：
在**已经适配好的** Qwen3 上，让 agent 从两个候选里选一个 MLP 激活实现（原生 vs GEAK swiglu），
验证它能装进真实推理。它证明了"选择 + 安装 + 回退"这条链路，但只覆盖一个节点、候选只有两个。

现在的主线不是它——主线是"给一个没适配的模型，把它适配出来"。旧 demo 保留可跑，
不再是验收对象。

---

## 12. 产物与清理

生成的模型 Python 文件、计算图、需要保留的测试日志、逐步评测报告和完整分数统一放在 `nanovllm_selector/outputs/`。独立评测省略 `--report` 时，会将 `<候选名>.eval.json` 写在候选所在的 `outputs/` 子目录；对于项目输出目录之外的候选，默认报告放在 `outputs/` 根目录。

| 路径 | 内容 |
| --- | --- |
| `nanovllm_selector/outputs/graph_qwen3/` | Qwen3 的六种图产物 |
| `nanovllm_selector/outputs/graph_llama32_1b/` | Llama 的六种图产物 |
| `nanovllm_selector/outputs/iter_llama4/` | 当前 Llama 单卡结果。`attempt_4.py` 为最终模型，`trace.json` 记录四次尝试，各轮另有 `attempt_N.report.json` |
| 同目录的 `verified.json`、`logits.pt`、`cold_255.json` | 单卡逐步报告、双方完整词表分数和跨缓存块报告 |
| 同目录的 `faults.json`、`without_history.py`、`without_history.json`、`regression.log` | 计算图破坏检查、故意跳过历史的反例及其报告、回归测试记录 |
| `nanovllm_selector/outputs/iter_llama4/experiments/` | 前期试验的原始文件与当时的记录，需要清理中间产物时可单独移除此目录 |
| `nanovllm_selector/outputs/iter_llama2/` | 三轮生成的 `attempt_N.py` + `trace.json` |
| `nanovllm_selector/outputs/iter_qwen3/` | Qwen3 早期近似验收候选与报告 |
| `nanovllm_selector/outputs/qwen3_exact/` | Qwen3 单卡严格验收候选、逐层诊断和独立文本复验 |
| `tmp/models/llama-3.2-1B/` | 下载的权重，2.48GB |

仓库收录了 `outputs/iter_llama4/` 中通过单卡验收的 `attempt_4.py`、`verified.json` 和 `cold_255.json`。运行生成的其他候选、日志、完整分数及本机缓存默认由 Git 忽略。完整分数文件可用第 6 节的命令重新生成。
清理示例：`rm -rf nanovllm_selector/outputs/iter_llama2`、`rm -rf tmp/models/llama-3.2-1B`（删了要重新下载）。
