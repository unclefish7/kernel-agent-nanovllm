# 已弃用的实验流程

当前自动移植与独立验收从[项目首页](../README.md)进入。这里保留旧实现、测试和[原项目手册](previous-guide.md)。下列命令从仓库根目录运行。

| 历史流程 | 源码 | 复现方式 |
| --- | --- | --- |
| 计算图驱动的模型移植 | [抽取计算图](graph_port/extract/api.py)、[单次生成](graph_port/cli.py)、[迭代生成](graph_port/iterate.py)、[测试](graph_port/tests/) | `python -m nanovllm_selector.extract.cli --help`；`python -m nanovllm_selector.deprecated.graph_port.cli --dry-run`；`python -m nanovllm_selector.deprecated.graph_port.iterate --help` |
| Qwen3 MLP 算子选择 | [选择流程](mlp_selector/run_selector.py)、[候选实现](mlp_selector/candidates.py)、[模型调用](mlp_selector/agent.py)、[原生基线](mlp_selector/baseline.py)、[第三方实现及许可](mlp_selector/vendor/) | `python -m nanovllm_selector.deprecated.mlp_selector.run_selector --help`；`python -m nanovllm_selector.deprecated.mlp_selector.baseline --help` |

旧脚本 `nanovllm_selector/run_selector.py` 和 `baseline.py`、模块 `nanovllm_selector.port.cli` 和 `port.iterate --graph …` 仍可调用。抽图器的实现集中在 `graph_port/extract/`。其公开 Python 导入路径保持为 `nanovllm_selector.extract`，原目录名是仓库内的相对链接。Explore 显式传入参考图时，宿主沿用 [port/prompt.py](../port/prompt.py) 验证和读取该图。

在装好项目依赖的环境运行归档回归：

```bash
python -B -m unittest discover -s nanovllm_selector/deprecated -t .
```

历史候选、原始报告与日志保留在原有 [outputs/](../outputs/README.md) 路径。各次成绩对应当时记录的代码和验收协议。
