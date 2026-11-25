# 内部 DeepSeek 的移植与观测对照

移植目标是本地 `katuni4ka/tiny-random-deepseek-v3`。生成代码的服务是 DeepSeek 官方 API，调用名为 `deepseek-flash`，实验时官方对应版本为 `DeepSeek-V4.1-Flash-1017`。所有新请求均启用 `reasoning_effort=max`。使用同型号单张 MI100 和同一套逐项验收。服务响应标识为 `deepseek-flash`。[官方型号映射](https://api-docs.deepseek.com/quick_start/pricing/)

## 重现探针的属性错误

旧会话第 18 至 22 轮的工具调用编号各异，探针和提示词元完全相同。它运行在 Transformers 原模型上，读取了候选才定义的 `self_attn.attn.forward`。旧工具说明只写“运行真实模型”，实际收到的报错提供了类名和缺失属性。此前的原生模块树和源码中已经给出 `self_attn.o_proj`，注意力计算本身通过函数调用。逐层诊断也列出了两侧对应位置。

| 第一层注意力的输出投影输入 | Transformers | nano-vLLM |
| --- | --- | --- |
| 旧诊断，768 个词元 | `[1, 768, 4]` | `[768, 4]` |
| 定向复现，8 个词元 | `[1, 8, 4]` | 本项观测原生路径 |
| 接下来的两次逐词输入 | 每次 `[1, 1, 4]` | 本项观测原生路径 |

在 GPU0 重放旧请求复现了同一个属性错误。监看 `model.layers.0.self_attn.o_proj` 的 `input.args.0` 后，三个时刻都通过了原生校准。修补后的错误额外提供 `next_read_code`，其中 `ref` 来自报错对象在原模型中的实际注册路径。修补前后的三个观测窗口逐项一致。[历史材料](observation/case.json) · [复现脚本](observation/check.py) · [原始实测](observation/report.json) · [修补后实测](observation/report_recovery.json)

## 一条提示对取数的影响

两个全新内部 DeepSeek 会话在 GPU1 上取得相同的旧源码、模块树、诊断、错误探针和报错。两组都被要求在同样的八个提示词元上取得首次分歧处的形状、类型和前四个数。第二组另收到一条通用指令，要求确认观察的是哪侧模型并从该对象的模块树确认路径。成功通过独立保存的原生值判定。

| 条件 | 轮数 | 工具调用顺序 | 读取的原生张量 | 重复错误请求 |
| --- | ---: | --- | --- | ---: |
| 原始题面 | 2 | `run_model → observe` | `[1, 8, 4]`，FP32 | 0 |
| 加一条定位指令 | 2 | `read_code、run_model → observe` | `[1, 8, 4]`，FP32 | 0 |

两边都读到 `[0.016073475, -0.006665017, -0.068726413, 0.004983618]`（此处保留九位小数）。各一次聚焦任务能验证 agent 会正确使用这个接口。要分别测出旧会话中思考设置、任务长度和旧工具表述的各自影响，还需要更多独立实验。[对照脚本](check_prompt.py) · [原始题面结果](lookup_original/result.json) · [澄清题面结果](lookup_clarified/result.json)

## 自主会话中发现的观测缺口

- 768 词元探针省略了 `watch`。默认收集根模块的 `output.logits` 会尝试保存形状为 `[1, 768, 102400]` 的 FP32 张量，共 314,572,800 字节。保留探针源码、提示和续写，只传 `watch=[]`，同一块 GPU1 能完成全部三步并产出 18 条记录。工具现会指明超限的字段、形状和大小，agent 可以选择只保存自己的探针返回值。[两种调用的结果](long_probe/report.json) · [原参数的新反馈](long_probe/default_watch.json)
- 首版候选和 Transformers 的位置编码模块同名，所取的主输入含义不同。前者是整数位置 `[768]`，后者是浮点隐藏状态 `[1, 768, 8]`。旧诊断先报这一处形状差异。修补后还报告了第一个形状和类型都可对齐的数值分歧，即第 0 层注意力 `o_proj` 的输入，最大绝对差约 `1.37e-8`。第二版冷启动的同长度诊断仍有输入接口差异，单独运行这个提示时各可比边界数值均相等。正式多请求顺序下仍有三个评分位置不同。[首版诊断](diagnostic_recheck/attempt_1.diagnosis.json) · [第二版诊断](diagnostic_recheck/attempt_2.diagnosis.json)
- 在修订会话中，agent 要输入 540 个词元，最初手写了 762 个。现在可传 `public_prompt_length=540`，由 checkpoint 分词器读取冻结公开文本。以 `[256,284]` 分段后再逐词输入 `23,29`，GPU0 上的输出投影输入实测为 `[1,256,4] → [1,284,4] → [1,1,4] → [1,1,4]`，独立原生分词器核对了全部 540 个编号。接口保留每步的 dtype、原始 stride 和数值窗口。该分段观测从第一段建立状态。正式评分同时涵盖从先前请求快照中截取前缀的行为。[GPU 观测](native_prefix/report.json) · [复现脚本](check_native_prefix.py)
- 两个长段的完整词表分别占 100 MiB 和约 111 MiB。校准现在以有界切片检查完整张量，在 CPU 比较形状、dtype、有限性与全部数值的 SHA-256。相同输入和设备上，只切换 PyTorch 的确定性算法设置，原设置在第二段出现分数与状态差异，正式评分使用的确定性设置使四步分数与可见状态全部通过。该控制实验在修订候选冻结后执行。[原设置](calibration_control/default/result.json) · [确定性设置](calibration_control/deterministic/result.json)

## 运行产物

完整移植由 `python -m nanovllm_selector.port.iterate --explore` 在 GPU0 从空会话执行。入口只取得模型配置、规约、算子目录、现有 Qwen3 模板和通用数值经验，后续由内部 agent 决定查询内容。独立输入只用于复验通过公开测试的冻结候选。

内部 DeepSeek 共进行了 48 轮模型调用和 90 次工具调用，包括 46 次查源码、16 次运行、14 次读取数值窗口及 14 次全张量比较。14 次比较的两个地址都来自探针返回值。正式验收另起进程运行未经探针修改的 Transformers。第 35 轮提交首版，公开评分 7/12。第 40、42、46 轮的候选为 9/12，三个标准提示都相等，差异在重新使用历史前缀后的生成阶段。第 44 轮回复中混入了工具标记，Python 语法检查失败。第 48 轮的第六版通过公开 12/12 和独立 10/10。[会话记录](autonomous/trace.json) · [第六版发布文件](autonomous/model_deepseek_v3.py) · [公开评分](autonomous/attempt_6.report.json) · [独立评分](autonomous/attempt_6.holdout.json)

这两个评分阶段核实了相同的候选 SHA-256 `74f42b6406620aeb5a19093a2ff5fa6754a0ee66abbd6124a47a160f2acd55fb`。词表大小为 102,400，两组合计 2,252,800 个 FP32 分数，最大绝对差为零。公开报告现在记录原生模型每次实际接收到的输入形状。两次处理 768 词元时，依次从历史复用 256、512 个词元，当前评分前向收到的词元分别是 `[1, 512]` 和 `[1, 256]`。这些信息在第五版失败后作为标准验收反馈送入了同一个 DeepSeek 会话。[第五版原始反馈](autonomous/attempt_5.report.json)

第六版用新词元数与总长度的比例选择带历史的注意力计算分支。把冻结文件再放到 GPU2，用两个从未向它提供的文本和长度序列测试。中文文本 `260 → 509 → 737` 得到 12/12，英文文本 `300 → 540 → 777` 得到 11/12。唯一失配发生在历史 256、后缀 284 的 540 词元请求，最高分词元相同，完整词表最大绝对差为 `2.98e-8`。每组均包含再次处理最长提示和随后八次逐词生成。[额外英文用例](extra_prefix/pages.json) · [额外中文用例](extra_prefix/suffixes.json) · [复现脚本](check_prefix_cases.py)

## 内部 DeepSeek 根据新用例修订自己的代码

把上述英文用例公开，使用项目生产入口的 `--public-case` 与 `--from-candidate`。种子与从空会话生成的第六版逐字节相同。新会话只看到该种子、本次公开条件、真实失败报告和常规工具。它查阅了 Transformers 的注意力和遮罩函数，也用 180 个词元（历史 30、新输入 150）比较了三组探针结果。第 20 轮，DeepSeek 自行生成一份修订，公开用例 12/12、独立 10/10。[修订记录](refinement/trace.json) · [修订后的模型](refinement/model_deepseek_v3.py) · [公开报告](refinement/attempt_2.report.json) · [独立报告](refinement/attempt_2.holdout.json)

两版的核心差别在已缓存前缀后的注意力。设 `P` 为历史词元数，`Q` 为本次新词元数，`i` 是新词元中的行号，`j` 是完整历史中的列号，两者从 0 开始。修订版在 `P > 0` 且 `Q > 1` 时，把 `Q` 行真实查询和 `P + Q` 个键交给注意力，传入布尔遮罩 `mask[i,j] = (j <= P+i)`。这样每行可以看到整个已缓存前缀以及截至该行（含自身）的新词元。第六版曾按 `2*Q >= P+Q` 决定是否补零构造更多查询。公开反例触发了这个分支。两种写法数学上能约束同样的可见位置，在这块 GPU 上实际的浮点运算次序会影响词表分数的末位。

修订后的文件 SHA-256 为 `69ed3439af3bff39f9107d0b4b4644c990acc94619e2517fe780142b0c46b6eb`。下表为该冻结文件在另外启动的引擎与原生参照进程中的结果，每行的 `request_sha256` 都不同。这六组共核对 7,168,000 个 FP32 分数，全部逐项相等。根目录的早期 Codex 候选属于此前独立实验。[六组评分与代码来源](summary.json)

| 用例 | 提示长度 | 单卡 | 逐项相等位置 |
| --- | --- | --- | ---: |
| 标准公开 | 128、256、768 | GPU1 | [12/12](frozen_standard/public.json) |
| 标准独立 | 255 | GPU1 | [10/10](frozen_standard/holdout.json) |
| 用于修订的英文反例 | 300、540、777 | GPU2 | [12/12](frozen_initial/pages.json) |
| 未给 agent 的中文输入 | 260、509、737 | GPU2 | [12/12](frozen_initial/suffixes.json) |
| 预先留出的英文输入 | 289、612、953 | GPU0 | [12/12](frozen_reserved/garden.json) |
| 预先留出的中文输入 | 284、515、681 | GPU0 | [12/12](frozen_reserved/tides.json) |

最后又在引擎 `ba57abd`、父仓库 `c5ae7ba` 上，将同一个文件交给正式的 `iterate --explore --from-candidate`。GPU0 再次通过标准公开 12/12 和标准独立 10/10，文件摘要与上述六组一致。此次复验无需调用模型 API，生成该文件的两次内部会话分别使用了 48 轮和 20 轮。[最终 CLI 复验记录](production_recheck/trace.json)

```sh
b=nanovllm_selector/outputs/deepseek_v3_tiny/max_context_ab
/usr/bin/python3 -B -u -m nanovllm_selector.port.iterate --explore \
  --model tmp/models/deepseek-v3-tiny-katuni4ka --device 0 \
  --from-candidate "$b/autonomous/model_deepseek_v3.py" --public-case "$b/public_case.json" \
  --llm-model deepseek-flash --reasoning-effort max --timeout 480 \
  --max-turns 30 --max-iters 6 --out-dir nanovllm_selector/outputs/deepseek_v3_tiny/reproduce_prefix
```

从空会话复现时，请给新输出目录。模型采样可能产生不同的查询顺序与 Python 文件。

```sh
/usr/bin/python3 -B -u -m nanovllm_selector.port.iterate --explore \
  --model tmp/models/deepseek-v3-tiny-katuni4ka --device 0 \
  --llm-model deepseek-flash --reasoning-effort max --timeout 480 \
  --max-turns 48 --max-iters 6 --out-dir nanovllm_selector/outputs/deepseek_v3_tiny/reproduce_max
```

固定证据对照由同一内部 API 在 GPU2 执行，仅给一次生成机会。输入是 18 个原生或引擎模块的源码摘录和一次真实运行的 40 个张量窗口。提示词元为 `[5, 7, 11]`，随后依次输入 `13`、`17`。来源、选取规则和摘要见清单。[固定输入](shared/packet.json) · [来源清单](shared/manifest.json) · [运行脚本](fixed_packet.py)

固定证据组的候选能运行完整生成。12 个公开位置的最高分词元全部相同，5 个位置的整份词表分数逐项相等，最大绝对差为 `5.96e-8`。128 词元的逐层诊断在第一层 `q_a_layernorm` 输出处首先发现差异，该层对查询向量做均方根归一化。对齐两边形状后，256 个数中有 38 个不同。本组在公开测试结束。[API 生成的候选](fixed_packet/attempt_1.py) · [正式报告](fixed_packet/attempt_1.report.json) · [诊断](fixed_packet/attempt_1.diagnosis.json)

本机的 `autonomous/runs/`、`refinement/runs/`、`lookup_*/runs/`、`observation/runs/`、`chunks/runs/`、`long_probe/runs/`、`native_prefix/runs/` 和 `calibration_control/*/runs/` 存放张量。可按需删除其中的某个 `runs/`，相应张量地址随后失效。各会话的 `.chat-replay/` 只供原 API 续跑，保留发布模型和评分 JSON 即可离线查阅结果。仓库根目录下的 `tmp/max-context-tests/` 存放测试缓存，`tmp/public-case-patches/` 存放本次代码差异的临时副本，两者可在测试结束后分别用 `rm -r -- tmp/max-context-tests`、`rm -r -- tmp/public-case-patches` 清理。实验目录内的 `*.log` 均可单独清理，`test_invocation_error.log` 记录了一次测试模块名错误，正确模块的结果见 `cpu_eval_final.log`。
