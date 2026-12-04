# 同路径 TV 校准与冻结候选回归

## 定版回归

内部 DeepSeek 从空会话生成了两份 Qwen3 候选，第 2 份经公开择优冻结，在独立输入的 5,100 个位置均得到 TV = 0。[可运行的模型与冷启动记录](cold_qwen3_final/README.md)

完整项目 CPU 套件运行 386 项，其中 382 项通过，另 3 项容器测试与 1 项 GPU 流测试在对应环境通过。nano-vLLM 的 33 项原有测试全部通过。[项目测试](tests/project_final.log) · [真实容器测试](tests/runtime_docker.log) · [引擎与 GPU 流测试](tests/engine_selector_gpu3.log)

9 份冻结协议共用 worker 源码 SHA-256 `a3c0517453c837e5751982fc28d60fe9531f3bf5394d68a2ecd57ff6f2c8b6ab`。判据为 matched_tv_v1，质量界线为单样本最坏 TV ≤ 0.01，严重界线为单步 TV > 0.10。[定版协议](release.json)

**Qwen3 公开负对照（单列）。** 对已发布的 Qwen3 候选，仅在 `lm_head` 输出加上 `.flip(-1)` 反转词表顺序。100/100 个目标请求均正确复用 256 个 token，结构检查及参照均完整。整段、同边界分段和前缀复用共 5,100/5,100 个位置 TV > 0.10，首个整段 prefill 的 TV 为 0.9979135220，公开验收判为 `candidate_failed`。[公开回执](qwen3_reversed_vocab/public.json) · [对照脚本](qwen3_vocab_control.py)

9 份冻结候选共取得 18 份正式回执，12 份通过、4 份按协议拒绝、2 份参照不可用。表中公 / 独分别指 public / holdout。每个计数均以 100 条为分母。“缺测”表示有效样本为 0，“—”表示有宿主证据支持的基础限定。其中 18 套的整段 100/100 达标且最大 TV 为 0。基础达标要求同一提示的整段和同边界分段共 34 个位置均满足质量界线。按逐位置回执复核，整段有 30,600 个有效位置，同边界分段有 23,800 个，前缀复用有 13,600 个，共 68,000 个。各候选两套之间，提示、固定续词、前缀和目标后缀四类均无相同的非空完整 token 序列。[逐路径、逐套总表](summary.json)

| 冻结候选 | 基础达标（公 / 独） | 命中 256 token（公 / 独） | 复用 TV 达标（公 / 独） | 两套正式判定 | 耗时秒（公 / 独） |
|---|---:|---:|---:|---|---:|
| [Qwen3-0.6B](final_runs/gpu0-qwen3-20261204T045907.371472Z/) | 100 / 100 | 100 / 100 | 100 / 100 | `passed` | 1505 / 1505 |
| [Llama-3.2-1B](final_runs/gpu0-llama-20261204T054918.765385Z/) | 100 / 100 | 100 / 100 | 100 / 100 | `passed` | 1066 / 1068 |
| [MiniCPM5-1B](final_runs/gpu0-minicpm-20261204T062454.677900Z/) | 100 / 100 | 100 / 100 | 100 / 100 | `passed` | 1232 / 1241 |
| [DeepSeek-V3 tiny](final_runs/gpu1-deepseek-20261204T060607.026187Z/) | 100 / 100 | 100 / 100 | 100 / 100 | `passed` | 908 / 913 |
| [GLM 第 9 份](final_runs/gpu1-glm9-20261204T045903.732580Z/) | 缺测 / 缺测 | 100 / 100 | 缺测 / 缺测 | `reference_unreliable` | 904 / 893 |
| [GLM 第 10 份](final_runs/gpu1-glm10-20261204T052901.099005Z/) | 缺测 / 缺测 | 0 / 0 | 缺测 / 缺测 | `candidate_failed` | 1101 / 1096 |
| [LFM2.5-1.2B](final_runs/gpu2-lfm-20261204T045905.601159Z/) | 0 / 0 | — / — | — / — | `candidate_failed` | 522 / 522 |
| [Qwen3-Next tiny](final_runs/gpu2-qwen_next-20261204T051629.918843Z/) | 93 / 96 | — / — | — / — | `passed` | 1034 / 1033 |
| [Qwen4-Exp tiny 文本](final_runs/gpu2-qwen4-20261204T055057.206616Z/) | 100 / 100 | — / — | — / — | `passed` | 581 / 580 |

**LFM2.5-1.2B-Base。** 按冻结的 matched-TV 协议，public 和 holdout 的整段均为 100/100 达标，最大 TV 均为 0。两套同边界分段均为 0/100 达标，最大 TV 分别为 0.997771 和 0.999101。两套正式结果均为 `candidate_failed`。[public 原始报告](final_runs/gpu2-lfm-20261204T045905.601159Z/public.json) · [holdout 原始报告](final_runs/gpu2-lfm-20261204T045905.601159Z/holdout.json)

另用同一 BF16 checkpoint、同一份冻结输入分别在 CPU 和正式 LFM 使用的 GPU2（MI100）运行 Transformers 4.57.3 原生参照，只把第 38 个 token 从 1147 改为 1148。两台设备上，整段读取时前 37 个预测位置的 TV 全为 0。按 19+19 分段时，第一段 19 个位置仍全为 0，第二段中末 token 之前的 18 个位置全部随未来 token 改变。这 18 个位置的最大 TV 在 CPU 上为 **0.94009863185**，在 GPU2 上为 **0.93819677577**。同卡对照确认参照的分段路径本身存在因果性问题。上面的正式判定按冻结协议照录，分段误差不能全部归因于候选。[对照程序](lfm_reference_control.py) · [CPU 逐位置结果](lfm_reference_control.json) · [GPU2 逐位置结果](lfm_reference_control_gpu2.json)

**GLM9 与 GLM10。** 两份候选逐套使用完全相同的 checkpoint、分词器、输入清单、前缀、续词、镜像及宿主协议。第 9 份在 public 和 holdout 共 200/200 个目标请求实际命中 256 个 token；第 10 份在共 200/200 个目标请求命中 0。两份候选的整段均 100/100 达标，最大 TV 均为 0。HF 在两套输入上均无法提供分段和复用路径的完整可靠参照。GLM9 正式结果为 `reference_unreliable`；GLM10 另有独立可核实的命中覆盖失败，正式结果为 `candidate_failed`。两个候选的前缀最大 TV 均缺测。[GLM9 两套回执](final_runs/gpu1-glm9-20261204T045903.732580Z/) · [GLM10 两套回执](final_runs/gpu1-glm10-20261204T052901.099005Z/)

GLM10 的 GPU1 补充探针使用定版 public 的前四对输入，在同一 worker 观察到 4 次零命中和 4 次成功构造。四次构造前及批末的进程组均已释放。第 2 至 4 次构造前，PyTorch 的活跃分配都为 336 MiB，保留显存约 10.76 GiB，文件描述符数均为 15。批末活跃和保留显存均为 32 MiB，CPU RSS 为 2,225,820 KiB。容器退出后，宿主 KFD 进程分配为空，已用显存精确回到启动前的 6,860,800 字节。五项检查均通过。旧 GLM9 的负数显存预算和重复初始化进程组在定版 GLM9 两套中均未出现。[补充探针](glm10_release.py) · [逐次构造及回收记录](final_runs/gpu1-glm10-20261204T052901.099005Z/glm10_release.json)

## 阈值校准

保持完整词表、温度 1 和 FP64。质量统计采用每条提示的最大 TV ≤ 0.01，严重数值错误按任一位置 TV > 0.10 计。阈值恰好相等计入界线内。以下只用历史公开输入；正式 public、holdout 的结果分开归档。整段比较包含末位及 16 步固定续词，同边界分段也取这 17 个位置。跨运行方式的旧列未参与计算。

| 公开归档 | 整段达标 / 规定 | 整段最大 TV | 同边界分段有效 / 规定 | 观察 |
|---|---:|---:|---:|---|
| Qwen3-0.6B | 100/100 | 0 | 100/100 | 全部 3,400 个同路径位置 TV 为 0 |
| GLM 第 2 / 4 份 | 73 / 76，各 100 条 | 0.044798 / 0.045200 | 各 0/100 | 27 / 24 条提示超出质量界线，均未触发严重阈值 |
| GLM 第 5 / 6 份 | 各 100/100 | 0.000437 | 各 0/100 | 整段逐步数值有轻微差异 |
| GLM 第 7 / 9 / 10 份 | 各 100/100 | 0.000272 | 各 0/100 | 同边界 HF 分段历史参照缺失 |
| Qwen4 文本第 7 份 | 100/100 | 0 | 100/100 | 全部 3,400 个同路径位置 TV 为 0 |
| Qwen4 文本第 6 份 | 0/100 | 有限位置为 0 | 0/100 | 100 条均在首次 decode 出现非有限 logits |

GLM9 和 GLM10 历史正式公开报告的前缀命中分别为 `[0,0,256,512]` 和 `[0,0,0,0]`。两份历史 TV 表均关闭跨请求复用。其整段分数不回答前缀 TV 问题。第 9、10 份在正式回归中均要求实际命中；其冻结摘要在 [frozen.json](frozen.json)。

| 已知错误对照 | 样本单位 | 最大或范围 | > 0.10 检出 |
|---|---|---:|---:|
| Qwen3 原生词表固定置乱 | 1 条公开探针的 prefill 末位和 decode | 0.962858–0.970552 | 2/2 个位置 |
| Qwen4 tiny 原生词表固定置乱 | 旧公开诊断的完整词表 | 0.036847–0.043041 | 0/12 个位置 |
| Qwen3 的 5% 置乱分布混入 | 同上两个位置 | 0.048143–0.048528 | 0/2 个位置 |
| Qwen4 的 5% 置乱分布混入 | 同上十二个位置 | 0.001842–0.002152 | 0/12 个位置 |
| 原生分数错开一位，DeepSeek-V3 tiny | 100 条提示，各取 16 对相邻位置中最差的一对 | 0.037129–0.042157 | 0/100 条 |
| 同一错位，Qwen3、Llama、MiniCPM、LFM、Qwen3-Next、GLM | 每个 checkpoint 各 100 条 | 各模型最小的提示峰值均 > 0.10 | 各 100/100 条 |

两个词表对照均从同一行公开、已归档的原生 logits 生成 CPU 概率。固定 PCG64 种子 20261203，每个模型所有位置共用一个排列；恒等映射在 14 个位置均为 0。另一个对照逐位置计算 `0.95p + 0.05p[排列]`。位置错位对照使用旧报告保存的原生相邻位置最大 TV，同一 GLM 检查点的两份旧面板只算一次。每组输入摘要、分子、分母、逐位置超限数以及首次超限均可复算。[校准结果](calibration.json) · [CPU 脚本](calibrate.py)

**阈值结论。** 已知正确的两组完整同路径样本未触发 0.01 或 0.10。0.10 能捕获 Qwen3 的大幅分布改变，但会放过小型随机模型上的完整词表置乱或位置错位。改用单步 > 0.03，可检出本次 Qwen4 全部 12 个置乱位置、DeepSeek 的全部 100 条错位提示，也会把 GLM 第 2、4 份的 27、24 条提示及 Qwen3 的 5% 混入判为严重。以上样本不能确定全模型最优阈值，尤其缺少实际命中路径校准。本次正式回归沿用已冻结的 0.01 和 0.10。宿主仍须独立核对词元、位置、实际命中与有限性。

## Docker、权限和数据

2026-12-03 美东晚（UTC 12-04），实际 Docker 宿主为 `byx-OptiPlex-7080`，Linux x86_64，128 个逻辑 CPU，Docker 29.8.1，overlayfs，数据目录 `/var/lib/docker`。宿主 UID 1000 属于 docker 组 994 和 render 组 109。Docker socket 模式 0660、组 994；KFD 与所选 render 节点模式 0660、组 109。默认沙箱无法连接 Docker socket，也没有映射 GPU 设备，实际 Docker 调用使用宿主权限。

| 队列 | 物理卡 PCI | KFD GUID | 容器映射 | 调查时利用率、已用 / 总显存（字节） |
|---|---|---:|---|---|
| GPU0 | 0000:03:00.0 | 56831 | /dev/kfd、renderD130 | 0%，6,860,800 / 34,342,961,152 |
| GPU1 | 0000:27:00.0 | 7466 | /dev/kfd、renderD131 | 0%，6,860,800 / 34,342,961,152 |
| GPU2 | 0000:43:00.0 | 28637 | /dev/kfd、renderD129 | 0%，6,860,800 / 34,342,961,152 |

卡为 AMD gfx908，历史模型记录所示设备名为 AMD Instinct MI100。GPU0、1、2 的 rocm-smi 型号查询对 libdrm_amdgpu.so 给出加载提示，仍成功返回 PCI、型号 ID 和显存；GPU0 已用 PCI sysfs 和字符设备号交叉核对。卡号是 rocm-smi 物理编号，与 Linux 的 card 编号不同。真实 worker 由 DockerRuntime 单卡映射并核对 PyTorch 所见 PCI。资源快照有时效性，每个 split 前读取该设备的 KFD 进程显存和繁忙度，已分配到其他人的 GPU3、GPU4–7 不参与这些队列。

| 用途 | 已有镜像 | 实际镜像 ID 前缀 |
|---|---|---|
| CPU 可信容器 nanovllm-selector-rocm-dev | jerryjwc/rocm-dev:10.0 | 1a5af9603e9d |
| 六种 4.57.3 基线 | nanovllm-explore-worker:local | ce081f15b24b |
| GLM，Transformers 5.3.0 eager | nanovllm-explore-worker:hf5.3.0 | f8fd20e2934c |
| Qwen4 文本，Transformers 5.16.1 eager | nanovllm-explore-worker:hf5.16.1 | ea4a900d4f5d |

实际仓库路径为 `/home/jerryjwc/_reps/kernel-agent-nanovllm`，环境中没有 `/home/jerry/_reps/kernel-agent-nanovllm`。长期容器分别挂载 selector 至 `/workspace/nanovllm_selector`、仓库 tmp 至 `/workspace/tmp`、只读子仓库至 `/workspace/nano-vllm`。CPU 任务选 UID:GID 1000:1000（未获设备组，实测不能读写 KFD 或 GPU0 render 节点），隐藏所有 GPU，仅导入 NumPy 和 safetensors，在 CPU0 运行，core 软硬限制均为零。可用下列只读命令复算，标准输出可直接交给 sha256sum 与已保存结果核对。

```sh
docker exec --user 1000:1000 -e CUDA_VISIBLE_DEVICES=-1 -e HIP_VISIBLE_DEVICES=-1 \
  -e ROCR_VISIBLE_DEVICES=-1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  nanovllm-selector-rocm-dev prlimit --core=0:0 taskset -c 0 \
  /opt/pytorch-venv/bin/python -IB /workspace/nanovllm_selector/outputs/tv_acceptance_v1/calibrate.py
```

## 回归队列

GPU0 依次取 Qwen3-0.6B、Llama-3.2-1B、MiniCPM5-1B；GPU1 取 GLM9、GLM10、DeepSeek-V3 tiny（katuni4ka）；GPU2 取 LFM2.5-1.2B、Qwen3-Next tiny、Qwen4-Exp tiny 文本。每份候选先 public 后 holdout，直接调用 `rt.evaluate(path, holdout=bool)`。候选、模型、分词器和镜像在两次评分间固定；独立结果不用于调整候选或阈值。真实基础状态缺口由宿主提供 `checkpoint_sha256`、`reason`、`evidence` 三个字符串。LFM 的卷积窗口、Qwen3-Next 的递归和卷积状态、Qwen4 的原生线性注意力状态均有独立证据。

清单列出 12 个本地配置目录，包含备用 DeepSeek、仅配置的 Llama、Qwen3.5 及 Qwen4 原始多模态目录；对应的回归只指向明确冻结的 9 份候选和 8 个 checkpoint。同一 GLM checkpoint 为 `aece901a887f61a23471ecff0e215291ce50b641553d7bc13c3ae2e8f167e677`。

历史 Qwen3 整段与旧分段 10 条/批，连续 9 个完成间隔约 73–76 秒，相当于每 100 条约 12.5 分钟。GLM9/10 上一版 100 条公开误差表距各自正式公开报告落盘 620 / 615 秒。新协议增加 100 对请求及多轮隔离容器，前缀引擎还逐对载入模型，以上仅是历史基础阶段的量级。每个新报告的 `elapsed_seconds` 使用单调时钟记录实际整套耗时。

仓库根目录运行。plan 只读校验，freeze 读取全部模型的宿主协议并绑定 worker_source_sha256、权重、镜像、两套语料和能力依据。定版后运行一次 freeze。其临时 .freeze-* 目录在协议读取结束后自动清理。run 核对 release.json 之后才会启动分配给该队列的物理 GPU。可在卡号后指定队列中的候选名，或以 `--scope public`、`--scope holdout` 单独重放同一冻结候选。

```sh
driver=nanovllm_selector/outputs/tv_acceptance_v1/regress.py
/usr/bin/python3 -IB "$driver" plan 0
/usr/bin/python3 -IB -u "$driver" run 0
```

首轮排查留在 `runs/gpu<卡>-<候选>-<UTC起始时间>/`，正式重跑使用相同命名的 `final_runs/` 子目录。每份报告的 report 字段是原始回执，完整 scope 还保存实际 token 输入清单。summarize.py 默认只读 final_runs，添加 `--diagnostic` 可查看封版前的记录。batch_observations.jsonl 记录首轮部分批次临时目录的源码摘要和采样时观察到的文件数量；采样可能正好遇到张量传输，正式计数以 scope 的最终回执为准。

锁文件为实验目录的 gpu0.lock、gpu1.lock、gpu2.lock，进程退出即释放。DockerRuntime 在运行目录创建临时 .judge-*、.matched-tv-* 和 .tv-image-*；正常退出时自动删除。worker 内的 /tmp、/jit 为 tmpfs，短期 Docker 容器会在结束时移除。清理前停止各队列；只删除明确选定的运行子目录或三个空锁文件，例如 `rm -f -- gpu0.lock gpu1.lock gpu2.lock`（在本实验目录内）。CPU 汇总如无保留需要可删除 calibration.json 并按上文重算，批次采样记录可单独删除 batch_observations.jsonl。该目录下其他协作任务的产物由相应负责人管理。

## 封版前的 GPU 诊断

LFM public 在 GPU2 用时 502.24 秒，HF 和候选均覆盖 100 条 × 两条路径 × 17 个位置。整段最大 TV 为 0，分段 100/100 条提示出现单步 > 0.10，共 1,661/1,700 个位置越过严重界线。分段 prefill 末位 TV 最小值也达 0.257142。首例编号 0、分段 prefill 末位为 0.717603，全套峰值为 0.997771。旧 12 位置诊断为 12/12。该次报告没有标记参照错误，判为 candidate_failed。接到暂停通知后中断刚开始的 holdout；公开结果只供定位分段行为。宿主旧队列由默认的 Python 3.14 运行，worker 使用镜像内解释器。[LFM public 原始回执](runs/gpu2-lfm-20261204T043439.646081Z/public.json)

GLM9 public 在 GPU1 用时 940.12 秒。整段 100/100 且最大 TV 为 0。分段 HF 的首例报 13 与 27 维度不匹配，分段有效数 0/100。前缀引擎 67/100 条实际命中 256；另 33 条中，三个批次在各自第二个样本出现负数 KV 预算，其后的 30 条报默认进程组重复初始化。这 33 条属验收 worker 反复构建与回收引擎的资源生命周期问题。原始表将其归为 candidate 错误，归因分析单列为基础设施故障。HF 对全部 100 条报告模块自行保存请求张量，无法确认多词后缀的快照完整性。复用路径有效数 0/100，最大 TV 未定义。早期 worker 的批次实现发生过变化，混合版本下的表仅支持问题定位。[GLM9 public 原始回执](runs/gpu1-glm9-20261204T043435.355514Z/public.json)

封版前的 Qwen3 public 用时 1,431.30 秒。100 条基础样本的整段和同边界分段最大 TV 均为 0。前缀实际命中 256 的 78 条 TV 均为 0，另外 22 条因旧 worker 的引擎生命周期故障缺少有效结果。批次采样保留了源码中途变化的证据。这三份旧 public 已单独汇总。[Qwen3 早期回执](runs/gpu0-qwen3-20261204T043436.239468Z/public.json) · [诊断总表](diagnostic_summary.json)

## 可提交路径

[逐文件清单](commit_paths.txt) 使用仓库根目录相对路径，列出本轮校准、定版与诊断回执、输入清单、补充对照和汇总文档。复算词表置乱还需清单中四份既有公开归档，共 1,226,863 字节，包括一份 Qwen3 探针清单、两份 Qwen3 输出张量和一份 Qwen4 输出张量。它们均可按 calibration.json 核对 SHA-256。selector 的 outputs/ 默认被 Git 忽略，清单可直接作为逐文件 pathspec。并行冷启动、其他负责人单独开展的实验、临时 worker 目录、锁、模型权重和本地环境由各自流程管理。
