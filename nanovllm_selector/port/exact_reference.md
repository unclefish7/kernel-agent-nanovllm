# 单卡模型适配的数值验收与实现依据

主动探索的正式判据为 `matched_tv_v2`。两端使用相同输入、位置、固定续写词元和历史状态，按相同分段执行。在每个预测位置，把两组完整词表 logits 分别按温度 1 做 FP64 softmax，再计算总变差距离 `TV = sum(abs(p - q)) / 2`。

基础样本从空请求开始，整段和分段 prefill 两种路径各测提示末位及其后 16 个 decode 位置，取这 34 个 TV 的最大值。跨请求前缀复用作为独立能力默认测量。它核对目标请求在预定边界实际命中的词元数和恢复的状态，并取其 17 个位置的最大 TV。每项达标率均以规定的样本总数为分母。默认最大 TV ≤ 0.01 的样本计入达标数，任一必测位置 TV > 0.10 即构成严重误差。本次阈值、必测能力及预先确认的限制以宿主冻结的协议为准。

先满足覆盖与硬条件。候选的非有限值、词表形状或输入位置错误、预期前缀未命中均应定位到具体路径。参照异常和缺测会留下能力缺口。全部必测样本有效且通过硬条件后，公开集按整段与分段共同达标的提示比例、两条基础路径达标率的平均值、基础路径的最大 TV 依次择优。两项率取大，最坏 TV 取小。轻度超差可以继续改进，预算用尽时即使达标率低于 99% 也可送验。公开反馈提供逐步 TV、首次超限和严重误差、复现词元与分段、前缀预计及实际命中。

跨请求认证单列在 `tv_report.prefix_certification`。其中 `hits` 是实际命中预定长度的请求对数，`measured` 是获得可比较完整分数的对数。只有完整测得 100 对并通过硬条件才能认证。未命中或严重误差记为 `candidate_failed`，无法取得同路径参照记为 `reference_unreliable`，测量执行故障记为 `evaluation_error`。运行前按 checkpoint 声明并验证过的限制记为 `not_tested`。这些结论均独立于基础验收与候选排序。

独立集仅验最终冻结的一份候选。宿主在启动独立验收前记录候选摘要，恢复时核对冻结协议、阈值、能力和原始候选。独立验收已启动而结果缺失时，会话报告中断。公开和独立的通过报告均按冻结输入清单与逐步 TV 重算，通过独立验收后发布。

正式 TV 流程的 exact 生成检查为每条请求从空历史开始，同一请求内的 decode 继续使用自己的历史。探索报告在顶层保留该次运行的输入摘要，自定义公开用例的文本与请求长度按冻结记录核对。`exact_diagnostic` 记录该次诊断的结论。公开候选失败且有可定位的标准 exact 请求时，附加层诊断使用该请求的长度和可复现的 decode 历史。它用于检查 exact 请求的计算边界，定位 TV 偏差须另用 `tv_report` 中的词元、命中和分段重放。旧图驱动模式显式使用 exact 时仍逐项比较 logits。

以下运算在本项目 ROCm 单卡的 Llama 上经过实测。用计算图、配置和权重判断哪些运算适用于目标模型。保留每个算子的输入类型及舍入位置。

FP32 抽图时，转到 FP32 或转回输入类型可能都是空操作。用目标图记录的模块源码确认 BF16 权重运行时的转换位置。核对 Q、K 各自从投影、变形、归一化到旋转的顺序及参与旋转的分量。下文的 Llama 片段仅适用于目标证据显示相同运算的场合。

**混合层与跨步状态。** 按每个阶段的实测层序选择层实现。对于没有高层名称的节点，逐条执行原语配方，保留常量、参数与张量依赖、分支条件和原地写入的先后顺序。按状态记录的路径、别名、层号、生产槽与读取者，把本步结果传给下一步。移窗时沿记录的轴保留指定数量的列，新增列的值取自配方。预填充按请求边界分别初始化，逐词生成时通过引擎分配的请求槽位读写各层状态。前缀命中时遵循规约对状态恢复的限制。

**位置编码。** 引擎在构造模型前将默认设备设为 GPU、默认类型设为模型类型。HF 参照先在 CPU 初始化频率再移到 GPU。在创建频率的 `torch.arange` 上显式给 `device="cpu", dtype=torch.float32`，在 CPU 完成配置指定的频率缩放。移动频率到目标设备后，用 `(inv_freq.view(1,-1,1) @ positions.float().view(1,1,-1))[0].T` 生成相位。余弦与正弦分别转回 Q/K 的类型，再做旋转。直接在 GPU 初始化频率即使只差一个末位，也可能在后续各层放大。

**低精度残差与归一化。** 保留参考图的两个计算步骤。先用模型类型执行 `residual = hidden + residual`，然后才将它转为 float32 计算均方。归一化结果转回输入类型，再乘权重。实现为独立的 PyTorch 操作，避免编译器合并跨越舍入位置的运算。若用引擎的 `RMSNorm` 子类，请覆盖调用编译函数的路径。

**投影与激活。** 打包装载权重后，按输出宽度切出权重和偏置，用独立的 `F.linear(x, weight, bias)` 执行图中每次投影。查询、键、值和门控、上投影分别对应三次和两次计算。单卡复用引擎装载器和行并行输出层。下面两段分别放入对应的注意力与前馈网络的 forward：

```python
widths = (self.q_size, self.kv_size, self.kv_size)
weights = self.qkv_proj.weight.split(widths)
biases = self.qkv_proj.bias.split(widths) if self.qkv_proj.bias is not None else (None,) * 3
q, k, v = (F.linear(hidden_states, w, b) for w, b in zip(weights, biases))
```

```python
gate_w, up_w = self.gate_up_proj.weight.chunk(2, dim=0)
biases = self.gate_up_proj.bias.chunk(2) if self.gate_up_proj.bias is not None else (None, None)
gate = F.linear(x, gate_w, biases[0])
up = F.linear(x, up_w, biases[1])
return self.down_proj(F.silu(gate) * up)
```

**分页缓存与注意力。** 对图中使用分组查询注意力的模型，可继承引擎的 `Attention` 并实现 `forward_torch(self, q, k, v)`。父类的 `forward` 已用 `slot_mapping` 将本步 K/V 写入引擎分配的页。下列代码展示单个请求的 PyTorch 回退路径。优先保留调用形状及遮罩类型；例如前缀复用时的遮罩会影响底层计算路径。

```python
ctx = get_context()
if ctx.is_prefill:
    offsets = ctx.cu_seqlens_q_list
    ends = ctx.cu_seqlens_k_list
    lengths = [b - a for a, b in zip(ends, ends[1:])]
else:
    lengths = ctx.context_lens_list
    offsets = list(range(len(lengths) + 1))
outputs = []
for i, length in enumerate(lengths):
    start, stop = offsets[i:i + 2]
    count = stop - start
    query = q[start:stop].transpose(0, 1).unsqueeze(0)
    if count == 1:
        query = q[start:stop].view(1, self.num_heads, 1, self.head_dim)
    if ctx.block_tables is None:
        key, value = k[start:stop], v[start:stop]
    else:
        size = self.k_cache.size(1)
        blocks = ctx.block_tables[i, :(length + size - 1) // size].long()
        key = self.k_cache[blocks].flatten(0, 1)[:length]
        value = self.v_cache[blocks].flatten(0, 1)[:length]
    key = key.transpose(0, 1).unsqueeze(0).contiguous()
    value = value.transpose(0, 1).unsqueeze(0).contiguous()
    mask = None
    if 1 < count < length:
        pos = torch.arange(count, device=q.device) + length - count
        mask = (torch.arange(length, device=q.device) <= pos[:, None])[None, None]
        repeats = self.num_heads // self.num_kv_heads
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)
    y = F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, scale=self.scale,
        is_causal=count > 1 and count == length, enable_gqa=mask is None,
    )
    outputs.append(y[0].transpose(0, 1))
result = torch.cat(outputs)
return result if ctx.is_prefill else result.unsqueeze(1)
```

**共享权重。** 配置启用 `tie_word_embeddings` 时，用 `self.lm_head.weight = self.model.embed_tokens.weight` 共享参数对象。对 `.weight.data` 赋值仍会留下两个独立的 Parameter，装载器会对第二个对象报告缺少权重。
