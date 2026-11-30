# GLM-5 tiny 的内部 agent 适配实验

**结果：内部 agent 已写出可在 nano-vLLM 单卡执行的 GLM-5 tiny 候选。** 最后一份候选在全部 12 个公开评分位置选出了与 Transformers 相同的最高分词元。完整词表逐项相等为 0/12，独立用例尚未触发，适配状态为待验收。[最终候选源码](numerical/attempt_4.py) · [正式公开评分](numerical/attempt_4.report.json)

测试对象为 `hyper-accel/tiny-random-glm-moe-dsa` 的固定权重，版本为 `98c5ab5fc16e183aa27611939407ce8a5adc0f2f`。候选由项目配置的 `deepseek-flash` 在 `max` 思考强度下生成。所有 GPU 前向在单张 MI100（物理 GPU 0）上运行。环境为 Transformers 5.3.0、原生 `eager` 注意力和 nano-vLLM `ba57abd`。[参照环境与三路原生对照](../hf53_compat/summary.json)

## 探索过程

| 会话 | 实际输入 | 观察 |
|---|---|---|
| 冷启动 | 原模型、引擎规约、工具和默认模板 | 第 14 轮产出完整 Python。索引器产生 32 维键，写入缓存时只剩 16 个元素。其他三次提交把工具调用作为普通文本返回，未形成合法 Python。[会话记录](cold/trace.json) |
| 引擎修订 | 冷启动第三份候选的原始字节 | 内部 agent 修复写入宽度，继而遇到索引器输入维数不符。第四版完成引擎运行，独立复跑发现四个预填充评分位置均有限，随后八步续写每步的 154,880 项分数均为 NaN。[复跑统计](trial_recheck.json) |
| 数值比较 | 引擎修订会话第五份候选 | 三个提示长度 128、256、768，加上生成请求的预填充和八步续写，共 12 个位置。各位置最高分词元一致，完整词表逐项相等 0/12，最大绝对差为 0.02001953125。[候选](repair/attempt_5.py) · [公开验收](repair/attempt_5.report.json) |
| 专家层修订 | 上一行候选的原始字节与项目自动生成的层诊断 | 第 4 轮返回的代码与分专家保存的权重名称不匹配，第 8 轮返回的代码读取了未定义的 `experts` 属性。第 12 轮的候选恢复了权重加载，完成预填充和续写，严格评分仍为 0/12。[会话记录](numerical/trace.json) |

在长度 128 的单请求层诊断中，共比较了 166 个模块边界。第一个可配对的数值差异位于 `model.layers.3.mlp`（第 4 层专家前馈模块）的输出。将单请求的批维对齐后，张量为 `[128,512]`，65,536 个元素中有 17,260 个不同，最大绝对差为 0.001953125。该结果定位了这次诊断可见的分歧边界。[层诊断](repair/attempt_5.diagnosis.json)

所有后续会话的起始候选都来自上一会话的内部 agent。宿主选择起始文件，项目自动执行公开验收并提供错误反馈。公开用例要求全部评分位置的完整词表逐项相等，通过后才对同一冻结文件执行独立用例。

## 最终候选的分数和分歧位置

词表大小为 154,880，输出为 BF16。四个预填充评分位置的最大绝对差依次为 0.00390625、0.00390625、0.0078125、0.01806640625。八个续写位置中最大为 0.02001953125，出现在第 7 步。12 个位置的最低余弦相似度为 0.99979734（保留八位小数）。冻结候选后再次运行同一公开用例，12 个位置的评分字段、生成词元和请求摘要都与首次一致。[公开报告](numerical/attempt_4.report.json) · [公开用例复验](public_recheck.json)

最后一份候选把路由专家集合实现成可配对的模块。对长度 128 的单请求，首个观测到的数值分歧位于 `model.layers.3.mlp.experts` 的输出，可配对的输入隐藏张量相同。输出形状均为 `[128,512]`，65,536 个 BF16 元素中有 24,541 个不同，最大绝对差为 0.001953125。具体是哪一次专家投影、路由加权或累加引入差异，现有观测尚未区分。[最终层诊断](numerical/attempt_4.diagnosis.json)

## 复现

在仓库根目录运行以下命令可从空会话开始。复用已有模型权重、执行镜像和本地项目 API 配置。新运行使用独立输出目录。

```sh
/usr/bin/python3 -B -u -m nanovllm_selector.port.iterate --explore \
  --model tmp/models/glm5-dsa-tiny --device 0 \
  --worker-image nanovllm-explore-worker:hf5.3.0 --hf-attention eager \
  --reasoning-effort max --timeout 600 --max-turns 48 --max-iters 4 \
  --out-dir nanovllm_selector/outputs/glm5_dsa_tiny/reproduction
```

引擎修订会话以 `cold/attempt_3.py` 为 `--from-candidate` 开始，初始上限为 30 轮、4 份候选，随后使用 `--resume` 将累计上限调为 32 轮、6 份候选。专家层修订会话以 `repair/attempt_5.py` 为起点，上限为 12 轮、4 份候选。三次会话实际调用模型 15、25、12 轮，工具调用 24、44、14 次。每次续跑的种子文件与前一会话的候选字节一致。
