# ModelPort · 主动探索与模型移植

给定一个本地 Hugging Face 模型目录，项目内的 DeepSeek 会读取模型与引擎源码、运行短序列并检查中间张量，生成单卡 nano-vLLM 能加载的 Python 模型。公开验收的逐步误差用于修订候选，独立验收通过后发布 `model_<model_type>.py`。[八种模型的当前验收结果](outputs/tv_acceptance_v1/README.md) · [一次完整的 Qwen3 会话和可运行模型](outputs/tv_acceptance_v1/cold_qwen3_final/README.md)

## 运行一次 Explore

从仓库根目录在宿主机执行。宿主需要 Python、Docker、可读的本地模型权重以及配置好的 DeepSeek 接口。项目在运行时读取 `nanovllm_selector/.env`，变量示例见 [.env.example](.env.example)。从帮助页可查看所有参数。

```bash
/usr/bin/python3 -B -m nanovllm_selector --help
/usr/bin/python3 -B -m nanovllm_selector \
  --model tmp/models/Qwen3-0.6B --device 0 \
  --worker-image nanovllm-explore-worker:local --reasoning-effort max \
  --out-dir nanovllm_selector/outputs/qwen3_new_session
```

模型运行和评分在临时容器内进行。选择含该模型原生实现的镜像，现有依赖锁覆盖 Transformers 4.57.3（`local`）、5.3.0 和 5.16.1。每次新实验使用新的输出目录。在同一代码、镜像和输入下恢复中断的会话，可在原命令后加 `--resume`。更换版本后复评已有代码，使用新目录和 `--from-candidate 路径.py`。原命令 `python -m nanovllm_selector.port.iterate --explore` 仍可用。[镜像构建说明](port/explore/Dockerfile)

本次目录整理缩小了 worker 挂载的源码范围，其源码摘要也随之更新。整理前已冻结源码的会话需要沿用当时的代码版本才能原地续跑。

## 代码怎么读

| 一次会话中的工作 | 对应文件 |
| --- | --- |
| 启动，选择模型、镜像、GPU 和输出目录 | [项目入口](__main__.py) → [参数与运行配置](port/iterate.py) |
| 构造初始 prompt、定义工具、接收候选、根据公开结果修订和冻结 | [session.py](port/explore/session.py)；初始材料包括模型的 `config.json`、[引擎规约](../contracts/nanovllm/spec.yaml)、[算子索引](../kernels/index.md)、[模型接口示例](../nano-vllm/nanovllm/models/qwen3.py)和[数值经验](port/exact_reference.md) |
| 调用大模型 API、读取返回的 Python | [generate.py](port/generate.py) |
| 把工具请求交给隔离容器、取回记录、发起验收 | [runtime.py](port/explore/runtime.py) |
| `read_code` 查询源码、模块树和权重形状 | [source.py](port/explore/source.py) |
| `run_model` 在 Transformers 里运行 prefill 和 decode，监看模块或插入 Python 探针 | [worker.py](port/explore/worker.py) |
| `observe` 按地址取回中间张量，`compare` 比较两份已记录张量 | [evidence.py](port/explore/evidence.py) |
| 对齐候选与 Transformers 输入、计算分数、定位分歧 | [公共执行函数](port/evaluate.py) · [模块边界诊断](port/diagnose.py) |
| 人工运行已生成的模型，对比续写文本和 logits（下一 token 的原始分数） | [demo.py](port/demo.py) |

可选参数 `--graph` 允许给 Explore 补充已有参考图。默认会话直接从源码和运行记录取证。仅需手动查一次工具时，使用 `python -m nanovllm_selector.port.explore --help`。[工具命令行](port/explore/__main__.py)

## 正式验收与 TV 达标率

TV 是完整词表概率分布的总变差距离，取值 0 到 1。nano-vLLM 和 Transformers 使用相同的 token、位置和分段边界。

| 项目 | 验什么 |
| --- | --- |
| 基础生成 | 每套 100 条提示。整段 prefill 和相同边界的分段 prefill 各检查末位和之后 16 步固定 token 的 decode，共 34 个位置。 |
| 跨请求前缀复用 | 单独认证。默认每套另测 100 对请求，核实目标请求实际命中 256 个 token，并与 Transformers 恢复同一前缀后的 17 个位置比较。参照缺失、前缀未命中或误差过大均记录在本项；基础合格仍可进入独立验收、发布模型。 |
| 质量与硬错误 | 某条样本所有必测位置 TV ≤ 0.01 才计入该项达标数，达标率越高越好。基础任一位置 TV > 0.10、分数非有限、词表形状或实际输入错误，都会拒绝候选。基础路径缺参照时也无法通过。 |
| 公开与独立 | 公开集给 agent 完整逐步误差和复现输入。宿主按基础共同达标率、整段与分段的平均达标率、基础最大 TV 依次择优。独立集只运行冻结的一份候选。基础与复用的结论分别见报告顶层的 `outcome` 和 `tv_report.prefix_certification`。从空请求开始的 12/10 位置精确对照保存在 `exact_diagnostic`。 |

[正式评分与判定](port/explore/tv_acceptance.py) · [测试输入](port/explore/tv_cases.py) · [TV 计算](port/explore/measurement.py) · [前缀复用](port/explore/prefix_tv.py) · [产物与输入核对](port/explore/tv_artifacts.py) · [精确对照](port/explore/judge.py)

## 产物、人工演示与测试

每次运行都写在指定的 `outputs/<会话>/`。从 `prompt.json` 看初始输入，`tools.jsonl` 看工具调用，`attempt_N.py` 和 `attempt_N.report.json` 看每次修订及公开结果。最终发布记录包括 `holdout_selection.json`、`attempt_N.holdout.json` 和可加载的 `model_*.py`。[产物索引](outputs/README.md)

在开发容器的 `/workspace` 下可直接演示已发布的 Qwen3 模型。

```bash
python -B -m nanovllm_selector.port.demo \
  --model tmp/models/Qwen3-0.6B \
  --candidate nanovllm_selector/outputs/tv_acceptance_v1/cold_qwen3_final/session/model_qwen3.py \
  --prompt 'The capital of France is' --max-tokens 8 --teacher-forced 8
```

在配有项目依赖和模型的测试环境，从仓库根目录运行当前项目测试。容器集成测试需要宿主 Docker 及已构建的镜像；完整移植和演示还需要对应 GPU。

```bash
python -B -m unittest discover -s nanovllm_selector/port -t .
NANOVLLM_TEST_WORKER_IMAGE=nanovllm-explore-worker:local /usr/bin/python3 -B -m unittest nanovllm_selector.port.explore.test_runtime
```

## 其他目录

- `deprecated/` 保留旧算子选择实验、计算图驱动移植及原手册。需要复现历史实验时从[归档索引](deprecated/README.md)进入。
- `compose.yaml`、`requirements.txt` 配置日常 ROCm 开发容器。宿主的镜像版本由 Explore 的 `--worker-image` 选择。
- `fixtures/` 保存测试用模型配置，`cache/` 保存本地编译及依赖缓存。物理多卡的独立延迟实验见 [bench_tp.py](bench_tp.py)。
