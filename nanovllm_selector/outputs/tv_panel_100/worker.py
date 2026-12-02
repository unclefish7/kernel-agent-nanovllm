"""在三个独立的容器中分别运行原生参照、候选和完整词表评分。"""
import atexit
import copy
import inspect
import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

STEPS = 16


@torch.inference_mode()
def reference():
    import transformers
    from transformers import AutoTokenizer
    from nanovllm_selector.port.evaluate import load_reference_model

    model = load_reference_model("/model")
    tokenizer = AutoTokenizer.from_pretrained("/model", local_files_only=True)
    cfg = copy.deepcopy(model.generation_config)
    cfg.do_sample = False
    cfg.num_beams = cfg.num_return_sequences = 1
    cfg.eos_token_id = cfg.forced_eos_token_id = cfg.forced_bos_token_id = None
    cfg.pad_token_id = tokenizer.pad_token_id or 0
    options = {"use_model_defaults": False} if "use_model_defaults" in inspect.signature(model.generate).parameters else {}
    cases = []
    for p in json.loads(Path("/inputs.json").read_text()):
        ids = tokenizer.encode(p["text"])[:p["limit"]]
        assert 2 <= len(ids) <= 512
        tokens = torch.tensor([ids], device=model.device)
        result = model.generate(tokens, attention_mask=torch.ones_like(tokens), generation_config=cfg,
                                **options, do_sample=False, eos_token_id=None,
                                max_new_tokens=STEPS+1, return_dict_in_generate=True, output_logits=True)
        rows = torch.cat(result.logits, dim=0).cpu().contiguous()
        assert rows.shape == (STEPS+1, model.config.vocab_size) and torch.isfinite(rows).all()
        continuation = result.sequences[0, len(ids):].tolist()
        assert len(continuation) == STEPS+1 and result.sequences[0,:len(ids)].tolist() == ids
        assert rows.argmax(-1).tolist() == continuation, "续写必须逐步等于原生分数的 argmax"
        save_file({"scores":rows}, f"/result/{p['id']}.safetensors")
        cases.append(dict(id=p["id"], prompt=ids, continuation=continuation[:STEPS]))
    return dict(ok=True, cases=cases, greedy_verified=True, transformers=transformers.__version__, dtype=str(model.dtype),
                attention=model.config._attn_implementation)


@torch.inference_mode()
def engine():
    from transformers import AutoConfig
    from nanovllm import LLM, SamplingParams
    from nanovllm.models import ARCH
    from nanovllm.utils.context import get_context
    from nanovllm_selector.port.evaluate import load_candidate, pick_model_class

    arch = AutoConfig.from_pretrained("/model").architectures[0]
    cls = pick_model_class(load_candidate(Path("/candidate.py")), arch)
    ARCH[arch] = cls
    cases = json.loads(Path("/inputs.json").read_text())
    longest = max(len(c["prompt"]) for c in cases) + STEPS + 1
    llm = LLM("/model", enforce_eager=True, tensor_parallel_size=1, max_model_len=longest,
              max_num_batched_tokens=longest, max_num_seqs=1, gpu_memory_utilization=0.35)
    plans = {}
    try:
        assert type(llm.model_runner.model) is cls
        if llm.scheduler.block_manager is not None:
            llm.scheduler.block_manager.reuse_prefix = False
        for case in cases:
            n = len(case["prompt"])
            matrices = {}
            lengths = {}
            for mode, budget in (("full", n), ("chunk", min(64,(n+1)//2))):
                llm.scheduler.max_num_batched_tokens = budget
                rows, chunks = [], []

                def record(module, args):
                    ctx = get_context()
                    if ctx.is_prefill:
                        q = ctx.cu_seqlens_q_list[-1]
                        k = ctx.cu_seqlens_k_list[-1]
                        chunks.append(q)
                        assert sum(chunks) == k
                        if k < n:
                            return
                    scores = args[0]
                    assert scores.ndim == 2 and scores.shape[0] == 1
                    rows.append(scores[0].detach().to(device="cpu", copy=True))

                def force_token(module, args, output):
                    if sum(chunks) < n:
                        return output
                    index = len(rows)-1
                    if index < STEPS:
                        return torch.full_like(output, case["continuation"][index])
                    return output

                capture = llm.model_runner.sampler.register_forward_pre_hook(record)
                hook = llm.model_runner.sampler.register_forward_hook(force_token)
                try:
                    result = llm.generate([case["prompt"]], SamplingParams(temperature=1e-8,
                                          max_tokens=STEPS+1, ignore_eos=True), use_tqdm=False)
                finally:
                    capture.remove()
                    hook.remove()
                assert result[0]["token_ids"][:STEPS] == case["continuation"] and len(rows)==STEPS+1
                assert chunks == [min(budget, n-start) for start in range(0,n,budget)]
                matrices[mode] = torch.stack(rows)
                lengths[mode] = chunks
            save_file(matrices, f"/result/{case['id']}.safetensors")
            plans[str(case["id"])] = lengths
    finally:
        atexit.unregister(llm.exit)
        llm.exit()
    return dict(ok=True, plans=plans)


def score():
    cases = json.loads(Path("/inputs.json").read_text())
    result = []
    for case in cases:
        idx = case["id"]
        ref = load_file(f"/ref/{idx}.safetensors")["scores"]
        expected = ref.double().softmax(-1)
        record = dict(id=idx)
        for mode, actual in load_file(f"/eng/{idx}.safetensors").items():
            if actual.shape != ref.shape or not torch.isfinite(actual).all():
                raise ValueError(f"{idx}/{mode}: 输出形状或有限性错误")
            distances = 0.5*(expected-actual.double().softmax(-1)).abs().sum(-1)
            record[mode] = dict(tv=distances.tolist(),exact=actual.eq(ref).all(-1).tolist(),
                                top1=actual.argmax(-1).eq(ref.argmax(-1)).tolist())
        # 已知错位的反例，仅用于评估指标能否发现历史错误。
        record["shifted_max_tv"] = float((expected[1:]-expected[:-1]).abs().sum(-1).max()*0.5)
        result.append(record)
    return dict(ok=True, rows=result)


if __name__ == "__main__":
    os.environ.update(GLOO_SOCKET_IFNAME="lo", NCCL_SOCKET_IFNAME="lo")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({"reference":reference,"engine":engine,"score":score}[sys.argv[1]](), allow_nan=False))
