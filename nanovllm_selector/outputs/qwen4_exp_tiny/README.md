# Qwen4-Exp tiny 文本适配实验

**内部 DeepSeek 的第 7 份候选通过。** 同一份 Python 文件通过公开 12/12 和独立 10/10 的完整词表逐项比较，22 个位置最大 logits 绝对差均为 0。整个会话实际使用 21 轮、58 次工具调用，10 轮一次提交了多个调用。[已验收模型](explore/model_qwen4_exp_text.py) · [公开验收](explore/attempt_7.report.json) · [独立验收](explore/attempt_7.holdout.json) · [会话记录](explore/trace.json)

项目内的 `deepseek-flash` 从空会话生成 Python 候选，思考强度为 `max`。推理在物理 GPU 0 的单张 MI100 上运行，nano-vLLM 为 `ba57abd`，参照使用 Transformers 5.16.1 和 eager 注意力。输入为社区随机小模型的文本主干，含三层 Gated DeltaNet、一层 Qwen 稀疏注意力、MoE、PLE 和多残差流。文本分支沿用原始权重，原生多模态入口与文本入口在相同文本上的状态和分数已逐项核对。[模型来源、转换与参照验证](checkpoint/README.md)

## 内部 agent 的运行记录

首阶段给了 72 轮和 6 份候选的预算。第 1 轮 agent 同一条回复请求了配置、模块树和权重目录，后续单轮最多发出 8 个独立调用。第 9 轮的原生观测遇到 Transformers 缓存位置接口变更，修复后同一会话的第 15 和 17 轮成功取得了原生前向结果。第 1 份候选含无效 Python 标记，第 2 至 4 份分别遇到了专家权重映射、张量形状和旋转位置编码缓存问题。第 5、6 份完成了引擎生成，正式验收在检查第 1 步 decode 的分数时拒绝。首阶段共 19 轮、57 次工具调用。[首阶段记录](initial_trace.json)

第 6 份冻结候选复测时，第 1 步 decode 的全部 264 项 logits 都是非有限值。100 条公开提示的整段 prefill 均得到 TV 为 0 的有效结果，每条均在首次 decode 出现非有限值。宿主保留其余可比较的位置，用相同输出目录继续会话，将候选累计上限提高到 10。第 20 轮送入完整公开表和重放输入。第 21 轮的第 7 份候选修改了稀疏注意力。它在读取整页 KV 后先清零超出当前请求长度的 K 和 V，再用 `torch.where` 直接替换不可见位置的注意力分数。原实现给分数加掩码，已存在的 NaN 加上一个负数仍然是 NaN，零概率乘 NaN 也会污染结果。两项修订一同生效后，公开严格验收 12/12 全词表 logits 逐项相等。[第 6 份正式复核](attempt_6.recheck.json) · [第 6 份完整公开误差表](explore/attempt_6.public_errors.json) · [第 7 份正式公开报告](explore/attempt_7.report.json)

## 公开误差表的计算方式

每个位置都以相同 token 历史下的整行词表 logits 为输入。宿主安排独立进程以 FP64 计算概率，再计算 TV。表中每条提示写三组 17 项的向量和对应越限标志，分别比较两侧均整段、引擎分段对原生整段、两侧按相同边界分段。第 0 项为提示处理完毕时对下一个 token 的预测，第 1 至 16 项为依次输入固定续词后的预测。有效数值大于 0.01 才越限。阈值和 99/100 用于描述公开输出偏差；模型发布仍按公开与独立输入的精确 logits 判定。

物理 GPU 3 对已验收的 Qwen3-0.6B 候选重新测量了全部 100 条提示，三种比较分别有 100、21、100 条通过。相同分块的 1,700 个位置全词表逐项相等。在 GPU 2 单独重放编号 39，以 11 和 10 个 token 输入两段。引擎分段对原生整段的 prefill 末位 TV 为 0.016329532896641047，对原生同分段的 TV 为 0。[Qwen3 的全部 5,100 个距离](feedback_control/qwen3_100.json) · [提示 39 的完整输入与续词](feedback_control/qwen3_prompt39.json)

第 7 份 Qwen4-Exp 候选的 100 条提示全部测齐。引擎整段对原生整段、引擎分段对原生同分段的最大 TV 均为 0。引擎分段对原生整段的最大 TV 为 0.003729887506654701。三种比较均有 100/100 条提示满足 0.01 阈值。分段对同分段的全部 1,700 个位置还核对了原始 logits，均逐项相等。[第 7 份完整误差表](explore/attempt_7.public_errors.json)

## 复跑

模型与镜像准备方法见本目录的 checkpoint 说明。从仓库根目录开始新的内部会话。如果本地保有完整工具流水、候选和私有重放记录，可指定原输出目录并加 `--resume`。本轮在第 6 份候选后续跑时保留 `--max-turns 72`，并将 `--max-iters` 调到 10。token、分段和固定续词均可从公开误差表的 `replay` 或 `anomaly_replay` 取回。

```sh
/usr/bin/python3 -B -u -m nanovllm_selector.port.iterate --explore \
  --model tmp/qwen4exp-tiny/text --worker-image nanovllm-explore-worker:hf5.16.1 \
  --hf-attention eager --device 0 --reasoning-effort max --timeout 900 \
  --max-turns 72 --max-iters 6 \
  --out-dir nanovllm_selector/outputs/qwen4_exp_tiny/reproduction
```
