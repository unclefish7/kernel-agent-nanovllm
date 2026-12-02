"""复核 Qwen3 第 39 条提示在整段和分段 prefill 时的第一层。"""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


def measure(token_ids):
    import torch
    import torch.nn.functional as functional
    import transformers
    from nanovllm_selector.port.evaluate import load_reference_model

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    model = load_reference_model("/model")
    layer = model.model.layers[0]
    split = 11
    length = len(token_ids)
    original_attention = functional.scaled_dot_product_attention

    def difference(a, b):
        assert a.shape == b.shape
        delta = (a.double() - b.double()).abs()
        assert torch.isfinite(delta).all()
        return dict(different=int(delta.count_nonzero()), total=a.numel(), max_abs=float(delta.max()))

    def capture(tokens, cache=None):
        calls = {}

        def record(name):
            def hook(module, inputs, output):
                calls[name] = (inputs[0], output)
            return hook

        hooks = [
            module.register_forward_hook(record(name))
            for name, module in layer.named_modules()
            if isinstance(module, torch.nn.Linear) or name == "input_layernorm"
        ]

        # 第一层的注意力调用不经过模块的 forward hook。
        def attention(q, k, v, **kwargs):
            output = original_attention(q, k, v, **kwargs)
            if "sdpa" not in calls:
                calls["sdpa"] = (q, k, v, kwargs, output)
            return output

        try:
            with patch.object(functional, "scaled_dot_product_attention", attention):
                result = model(
                    input_ids=torch.tensor([tokens], device=model.device),
                    past_key_values=cache, use_cache=True, logits_to_keep=1,
                )
        finally:
            for hook in hooks:
                hook.remove()
        return calls, result

    with torch.inference_mode():
        full, full_result = capture(token_ids)
        left, left_result = capture(token_ids[:split])
        right, right_result = capture(token_ids[split:], left_result.past_key_values)

        stages, examples = {}, {}
        for name in full:
            if name == "sdpa":
                continue
            inputs, outputs = full[name]
            chunk_inputs = torch.cat((left[name][0], right[name][0]), dim=1)
            chunk_outputs = torch.cat((left[name][1], right[name][1]), dim=1)
            stages[name] = dict(input=difference(inputs, chunk_inputs), output=difference(outputs, chunk_outputs))
            module = layer.get_submodule(name)
            if not isinstance(module, torch.nn.Linear) or not torch.equal(inputs, chunk_inputs):
                continue
            if torch.equal(outputs, chunk_outputs):
                continue

            # 仅执行这一个投影，复用整段观测的同一份输入和模型权重。
            _, pos, channel = (outputs != chunk_outputs).nonzero()[0].tolist()
            start, end = (0, split) if pos < split else (split, length)
            projected_full = module(inputs)[0, pos, channel]
            projected_chunk = module(inputs[:, start:end])[0, pos - start, channel]
            dot = torch.dot(inputs[0, pos].cpu().double(), module.weight[channel].cpu().double())
            if module.bias is not None:
                dot += module.bias[channel].cpu().double()
            examples[name] = dict(
                position_one_based=pos + 1, channel_zero_based=channel,
                full=float(outputs[0, pos, channel]), chunk=float(chunk_outputs[0, pos, channel]),
                isolated_full=float(projected_full), isolated_chunk=float(projected_chunk),
                dot_fp64=float(dot), correctly_rounded=float(dot.to(outputs.dtype)),
            )

        full_q, full_k, full_v, full_args, full_out = full["sdpa"]
        chunk_q, chunk_k, chunk_v, chunk_args, chunk_out = right["sdpa"]
        assert full_args["is_causal"] and full_args["attn_mask"] is None
        mask = chunk_args["attn_mask"]
        key_positions = torch.arange(length, device=mask.device)
        query_positions = torch.arange(split, length, device=mask.device)
        causal = key_positions[None, :] <= query_positions[:, None]
        visible = mask if mask.dtype == torch.bool else mask == 0
        assert torch.equal(visible, causal.expand_as(mask))

        # 分块时 Transformers 可先将 KV 头重复到查询头数量，比较同一逻辑头。
        def by_query_head(values):
            return values.repeat_interleave(full_q.size(1) // values.size(1), dim=1)

        suffix = dict(
            q=difference(full_q[:, :, split:], chunk_q),
            k=difference(by_query_head(full_k), by_query_head(chunk_k)),
            v=difference(by_query_head(full_v), by_query_head(chunk_v)),
            output=difference(full_out[:, :, split:], chunk_out),
            same_visible_positions=True,
            full_query_key_shapes=[list(t.shape) for t in (full_q, full_k)],
            suffix_query_key_shapes=[list(t.shape) for t in (chunk_q, chunk_k)],
            full_is_causal=True, suffix_mask_shape=list(mask.shape),
        )
        p = full_result.logits[0, -1].cpu().double().softmax(-1)
        p_split = right_result.logits[0, -1].cpu().double().softmax(-1)
        return dict(
            ok=True, prompt_id=39, chunks=[split, length - split], dtype=str(model.dtype),
            layers=model.config.num_hidden_layers, torch=str(torch.__version__),
            transformers=transformers.__version__, device=torch.cuda.get_device_name(),
            first_layer=stages, linear_examples=examples, suffix_attention=suffix,
            prefill_tv=float((p - p_split).abs().sum() / 2),
        )


def main():
    from nanovllm_selector.port.explore.runtime import DockerRuntime, PYTHON

    here = Path(__file__).resolve().parent
    root = here.parents[2]
    batch = json.loads((here / "qwen3/030-039.json").read_text())
    ids = next(case["prompt"] for case in batch["cases"] if case["id"] == 39)
    expected = next(row["chunk"]["tv"][0] for row in batch["rows"] if row["id"] == 39)
    runtime = DockerRuntime(root / "tmp/models/Qwen3-0.6B", here, device="0", image="nanovllm-explore-worker:local")
    temp_root = root / "tmp/tv_panel_100"
    temp_root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=temp_root) as job:
        result = runtime._invoke(
            Path(job), [PYTHON, "-B", "/measure.py", "--worker", json.dumps(ids)],
            mounts=[(Path(__file__).resolve(), "/measure.py")],
        )
    if not result["ok"]:
        raise RuntimeError(result)
    if abs(result["prefill_tv"] - expected) >= 1e-12:
        raise ValueError(f"prefill TV {result['prefill_tv']} 与归档值 {expected} 不符")
    (here / "qwen3_prefill_rounding.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        print(json.dumps(measure(json.loads(sys.argv[-1])), allow_nan=False))
    else:
        main()
