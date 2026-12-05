# 模型代码与验收产物

| 想查看的内容 | 从这里进入 |
| --- | --- |
| 同路径 TV v1 的九份历史候选，覆盖八种模型 | [总表与原始报告](tv_acceptance_v1/README.md) · [机器可读汇总](tv_acceptance_v1/summary.json) |
| 同一验收规则下，内部 DeepSeek 从零重新生成复杂模型 | [DeepSeek-V3、GLM-5 与 Qwen4-Exp 三组单卡并行对照](explore_tv_cold_comparison/README.md) |
| 项目内部 DeepSeek 从空会话适配 Qwen3，公开修订到独立验收 | [会话说明](tv_acceptance_v1/cold_qwen3_final/README.md) · [可直接加载的模型](tv_acceptance_v1/cold_qwen3_final/session/model_qwen3.py) |
| 各模型当时如何适配和定位问题 | [MiniCPM5](minicpm5_1b/README.md) · [LFM2.5](lfm25_1_2b/README.md) · [DeepSeek-V3](deepseek_v3_tiny/README.md) · [Qwen3-Next](qwen3_next_moe_tiny/README.md) · [Qwen4-Exp](qwen4_exp_tiny/README.md) · [GLM-5](glm5_dsa_tiny/tv_cold/README.md) |
| 早期公开阈值扫描、精确验收、引擎版本回归 | [TV 阈值实验](tv_panel_100/README.md) · [Qwen3 精确对照](qwen3_exact/README.md) · [四模型探索记录](explore_baselines_20261125/summary.json) · [引擎回归](explore_regression/engine_ba57abd/summary.json) |
| 更早的图、迭代候选、算子选择和多卡实验 | `graph_*`、`iter_*`、`mlp_agent/` 及 [Llama 多卡实验](tp_llama_0_3/README.md) |

新实验继续使用独立的会话目录。历史报告的候选摘要、源码版本与输入清单用于复核当时的实测；当前 `matched_tv_v2` 分别记录基础生成与跨请求复用。公开及独立回执的顶层 `outcome` 给出基础结论，`tv_report.prefix_certification` 给出复用结论。[回到项目首页](../README.md)

DeepSeek-V4 tiny 第 8 份候选在 GPU0 通过 v2 公开和独立基础验收。两套的整段与分段共同达标数均为 88/100，分段均为 100/100。共 200 对跨请求实验实际命中预定的 256 个 token；当前 Transformers 参照无法提供可完整恢复的前缀状态，复用能力标为未认证。本地结果位于 `deepseek_v4_attempt8_tv_v2/final/`，其中 `attempt_1.report.json` 和 `attempt_1.holdout.json` 对应两套回执，`model_deepseek_v4.py` 是通过基础验收的代码。

GLM-5.3 tiny（BF16 反量化权重）和 Qwen3.8 tiny（文本主干）使用原候选在 GPU1、GPU2 并行通过 v2 公开和独立基础验收。每个模型在每套的 100 条提示上均达到 TV ≤ 0.01，覆盖整段、分段 prefill 及各自后续 16 步 decode，两套各 3,400 个位置。

| 模型及原候选 | 公开最大 TV | 独立最大 TV | 本地发布文件（相对于本目录） |
| --- | ---: | ---: | --- |
| GLM-5.3 tiny，第 4 份 | 0.002013 | 0.001924 | `latest_two_tv_v2/glm_5_3/model_glm_moe_dsa.py` |
| Qwen3.8 tiny 文本，第 2 份 | 0.001893 | 0.001882 | `latest_two_tv_v2/qwen_3_8/model_qwen3_5_text.py` |

同目录的 `attempt_1.report.json` 和 `attempt_1.holdout.json` 分别是本次公开、独立回执。发布文件与各自原候选逐字节相同。跨请求实验中，每个模型在公开和独立各 100 对请求上都命中 256 个 token；Transformers 参照无法恢复可核对的前缀，两者的跨请求复用数值正确性均为未认证。

目录迁移后的 GPU0 抽查复用了已发布的 Qwen3 候选，公开样本 0、1 在整段、分段和前缀复用的 102 个位置均为 TV = 0。报告的分母仍为 100，状态保留为未完整验收。[两条样本的原始结果](layout_regression/qwen3_public_subset.json) · [项目测试](layout_regression/project.log) · [Docker 集成测试](layout_regression/runtime.log) · [GPU0 引擎与旧算子测试](layout_regression/engine_gpu0.log)
