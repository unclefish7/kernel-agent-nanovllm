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

目录迁移后的 GPU0 抽查复用了已发布的 Qwen3 候选，公开样本 0、1 在整段、分段和前缀复用的 102 个位置均为 TV = 0。报告的分母仍为 100，状态保留为未完整验收。[两条样本的原始结果](layout_regression/qwen3_public_subset.json) · [项目测试](layout_regression/project.log) · [Docker 集成测试](layout_regression/runtime.log) · [GPU0 引擎与旧算子测试](layout_regression/engine_gpu0.log)
