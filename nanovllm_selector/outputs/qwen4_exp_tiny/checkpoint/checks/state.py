"""在物理单卡容器中比较两种 HF wrapper 的实际层入参及每步返回的生成缓存。"""
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, Qwen4ExpForConditionalGeneration

from nanovllm_selector.port import evaluate as ev
from nanovllm_selector.port.explore import judge


def snapshot(value):
    if isinstance(value, torch.Tensor):
        data = value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
        return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=hashlib.sha256(data).hexdigest())
    if isinstance(value, dict):
        return {str(k): snapshot(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [snapshot(v) for v in value]
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return dict(cls=type(value).__name__, fields=snapshot(vars(value)))
    return str(value)


def form(kwargs):
    return {k: list(v.shape) if isinstance(v, torch.Tensor) else type(v).__name__
            for k,v in kwargs.items() if k in ("input_ids", "inputs_embeds", "position_ids", "attention_mask",
                                                "ple_input_ids", "past_key_values")}


def collect(model, body, ids):
    steps = []
    root_forms = []
    body_forms = []
    previous = None
    last_inputs = {}
    last_output = None

    def receive(module, args, kwargs):
        nonlocal previous
        cache = kwargs["past_key_values"]
        if previous is not None:
            assert previous is cache
        steps.append({"ids": snapshot(kwargs["input_ids"]), "mask": snapshot(kwargs["attention_mask"]),
                      "layers": [], "width": kwargs["input_ids"].shape[-1]})
        root_forms.append(form(kwargs))

    def enter_layer(module, args, kwargs):
        fields = {key: kwargs[key] for key in ("position_embeddings", "attention_mask", "conv_mask", "ple_input_ids")}
        steps[-1]["layers"].append({"hidden_states":snapshot(args[0]), **snapshot(fields)})

    def returned(module, args, kwargs, output):
        nonlocal previous, last_output
        last_inputs.update({k: kwargs[k] for k in ("position_ids","attention_mask","use_cache") if k in kwargs})
        last_output = output
        previous = output.past_key_values
        assert previous is kwargs["past_key_values"]
        assert torch.isfinite(output.logits).all()
        steps[-1].update(logits=snapshot(output.logits), cache=snapshot(previous))

    with torch.inference_mode(), ExitStack() as stack:
        stack.enter_context(model.register_forward_pre_hook(receive, with_kwargs=True))
        stack.enter_context(body.register_forward_pre_hook(
            lambda module,args,kwargs: body_forms.append(form(kwargs)), with_kwargs=True))
        for layer in body.layers:
            stack.enter_context(layer.register_forward_pre_hook(enter_layer, with_kwargs=True))
        stack.enter_context(model.register_forward_hook(returned, with_kwargs=True))
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), min_new_tokens=8, max_new_tokens=8,
                             do_sample=False, use_cache=True, return_dict_in_generate=True)
        # generate 发出第八个词元后停止；用原生 prepare 接回该词元，额外核对第八次 decode 前向。
        carried = model._update_model_kwargs_for_generation(last_output, last_inputs, is_encoder_decoder=False)
        inputs = model.prepare_inputs_for_generation(
            out.sequences, next_sequence_length=1, is_first_iteration=False, logits_to_keep=1, **carried)
        model(**inputs)
    assert [s["width"] for s in steps] == [ids.shape[-1]] + [1]*8
    assert all(len(s["layers"]) == 4 for s in steps)
    return steps, dict(wrapper=[root_forms[i] for i in (0,1,-1)], backbone=[body_forms[i] for i in (0,1,-1)])


def run():
    opts = dict(dtype="auto", attn_implementation="eager", local_files_only=True, trust_remote_code=False)
    text = AutoModelForCausalLM.from_pretrained("/model", **opts).cuda().eval()
    multi = Qwen4ExpForConditionalGeneration.from_pretrained("/source", **opts).cuda().eval()
    report = {}
    for name, content, widths in (("public", ev.FILLER_TEXT, ev.DEFAULT_LENGTHS), ("holdout", judge.HOLDOUT_TEXT, [255])):
        _, sequences = judge._inputs(Path("/model"), content, widths, fit_builtin=True)
        ids = torch.tensor([sequences[-1]], device=text.device)
        a, form_a = collect(text, text.model, ids)
        b, form_b = collect(multi, multi.model.language_model, ids)
        for i, (left,right) in enumerate(zip(a,b,strict=True)):
            for k in left:
                assert left[k] == right[k], (name,i,k)
        cache = a[-1]["cache"]
        layers = cache["fields"]["layers"]
        report[name] = dict(widths=[s["width"] for s in a], shape_examples_at=["prefill","decode_1","decode_8"],
                            text_inputs=form_a, multimodal_inputs=form_b, all_effective_layer_inputs_equal=True,
                            all_logit_bytes_equal=True, same_cache_object_reused_each_step=True,
                            all_cache_fields_equal=True, cache_class=cache["cls"], cache_layers=[l["cls"] for l in layers],
                            final_cache_fields=cache, final_cache_sequence_width=ids.shape[-1]+8)
    print(json.dumps(dict(ok=True, device=torch.cuda.get_device_name(0), backend="eager", cases=report)))


if __name__ == "__main__":
    run()
