"""用 agent 生成出来的模型文件，在真实引擎里生成一段文字，并和 transformers 对照。

分别自由生成文本，再沿引擎实际消费的词元逐步对照两侧的原始 logits。

    python -m nanovllm_selector.port.demo \
        --model /workspace/tmp/models/llama-3.2-1B \
        --candidate nanovllm_selector/outputs/iter_llama4/attempt_4.py \
        --prompt "The capital of France is"
"""

from __future__ import annotations

import argparse
import atexit
import gc
import json
from pathlib import Path
from unittest.mock import patch

import torch

from .evaluate import compare_logits, load_candidate, load_reference_model, pick_model_class, reference_trace


def _free_gpu() -> None:
    """把刚放掉的模型显存还给显卡。

    同一个进程里连续构造多个 LLM 时，PyTorch 的缓存分配器不会自动把
    显存退回系统；不清理的话，后一个 LLM 在 allocate_kv_cache 里算出的
    块数会是 0，直接触发 assert。
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_engine(cls, model_dir: str, arch: str, prompt: str,
               max_tokens: int, temperature: float, *, capture_steps: int = 0) -> dict:
    import nanovllm.models as models
    from nanovllm import LLM
    from nanovllm.sampling_params import SamplingParams

    models.ARCH[arch] = cls
    llm = LLM(
        model_dir,
        enforce_eager=True,
        tensor_parallel_size=1,
        max_model_len=512,
        max_num_seqs=1,
        gpu_memory_utilization=0.5,
    )
    try:
        model = llm.model_runner.model
        if type(model) is not cls:
            raise RuntimeError("引擎装入的模型类与指定候选不同")
        prompt_ids = llm.tokenizer(prompt).input_ids
        if not prompt_ids or len(prompt_ids) + max_tokens > llm.model_runner.config.max_model_len:
            raise ValueError("提示须含至少一个 token，提示与请求生成长度之和须在引擎上下文长度内")
        scores = []
        compute = model.compute_logits

        def capture(hidden):
            logits = compute(hidden)
            if len(scores) < capture_steps:
                if logits.ndim != 2 or logits.size(0) != 1:
                    raise ValueError(f"单条请求应返回 [1, vocab]，实际为 {tuple(logits.shape)}")
                scores.append(logits[0].detach().to(device="cpu", copy=True))
            return logits

        with patch.object(model, "compute_logits", capture):
            out = llm.generate([prompt_ids], SamplingParams(temperature=temperature, max_tokens=max_tokens),
                               use_tqdm=False)[0]
        new_ids = out["token_ids"]
        if len(scores) != min(capture_steps, len(new_ids)):
            raise RuntimeError("捕获的分数步数与引擎生成的词元数不一致")
        text = llm.tokenizer.decode(new_ids)
    finally:
        atexit.unregister(llm.exit)
        llm.exit()
    return {"text": text, "token_ids": new_ids, "prompt_ids": prompt_ids, "scores": scores}


def run_hf(model_dir: str, prompt: str, max_tokens: int, *, engine=None) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = load_reference_model(model_dir)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    plen = inputs.input_ids.shape[1]
    prompt_ids = inputs.input_ids[0].tolist()
    scores = []
    if engine is not None and engine["scores"]:
        if prompt_ids != engine["prompt_ids"]:
            raise ValueError("两侧的提示 token 不相同，无法逐步对照")
        continuation = engine["token_ids"][:len(engine["scores"]) - 1]
        prefill, decode = reference_trace(model, [prompt_ids], [0], continuation, {})
        scores = prefill + decode
    del model, inputs
    _free_gpu()
    new_ids = out[0][plen:].tolist()
    return {"text": tokenizer.decode(new_ids), "token_ids": new_ids,
            "prompt_ids": prompt_ids, "scores": scores}


def print_scores(engine, hf, *, exact: bool) -> bool:
    """按实际执行顺序打印完整词表的统计，以及同一个 token 在两侧的分数。"""
    same = identical = 0
    print("同一词元历史   cosine       max_abs_diff   首选ID(引擎/HF)   HF首选ID的logit(引擎/HF)")
    for i, (actual, expected) in enumerate(zip(engine, hf, strict=True)):
        result = compare_logits(actual, expected, exact=True)
        phase = f"decode {i}" if i else "prefill"
        if "reason" in result:
            print(f"{phase}: {result['reason']}")
            return False
        chosen = result["argmax_expected"]
        same += result["argmax_match"]
        identical += result["exact"]
        # 大词表的 FP32 归约可能让两个完全相同向量的余弦略大于 1。
        cosine = torch.nn.functional.cosine_similarity(actual.double(), expected.double(), dim=0).clamp(-1, 1)
        print(f"{phase:<12} {cosine.item():.8f}  {result['max_abs_diff']:<14.8g} "
              f"{result['argmax_actual']}/{chosen}   {actual[chosen].item():.8g}/{expected[chosen].item():.8g}")
    n = len(engine)
    print(f"首选 token 相同 {same}/{n}，全词表逐项相等 {identical}/{n}")
    return n > 0 and (identical if exact else same) == n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用生成的模型文件真跑一段文字")
    parser.add_argument("--model", required=True, help="HF 模型目录（含权重）")
    parser.add_argument("--candidate", required=True, type=Path, help="候选 .py")
    parser.add_argument("--arch", default=None)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=1e-8,
                        help="引擎不允许贪心；1e-8 在数值上等价于贪心")
    parser.add_argument("--teacher-forced", type=int, default=24,
                        help="沿引擎词元历史比较分数的位置数（含 prefill），0 表示只看文本")
    parser.add_argument("--exact", action="store_true", help="以全词表逐项相等作为退出码判据，默认只要求首选词相同")
    parser.add_argument("--no-hf", action="store_true")
    args = parser.parse_args(argv)

    if args.max_tokens < 1 or args.teacher_forced < 0:
        parser.error("--max-tokens 须为正，--teacher-forced 须非负")
    if args.exact and (args.no_hf or not args.teacher_forced):
        parser.error("--exact 需要 HF 对照和至少一个评分位置")
    config = json.loads((Path(args.model) / "config.json").read_text())
    arch = args.arch or next(iter(config.get("architectures") or []), None)
    cls = pick_model_class(load_candidate(args.candidate), arch)
    arch = arch or cls.__name__

    print(f"模型：{args.model}")
    print(f"候选：{args.candidate.name}（类 {cls.__name__}）")
    print(f"提示词：{args.prompt!r}")
    print()

    previous_mode = torch.get_deterministic_debug_mode()
    try:
        if args.exact:
            torch.use_deterministic_algorithms(True)
        engine = run_engine(cls, args.model, arch, args.prompt, args.max_tokens, args.temperature,
                            capture_steps=0 if args.no_hf else args.teacher_forced)
        _free_gpu()
        ref = None if args.no_hf else run_hf(args.model, args.prompt, args.max_tokens, engine=engine)
    finally:
        torch.set_deterministic_debug_mode(previous_mode)
    if ref is not None:
        print(f"[HF  ] {ref['text']!r}")
    print(f"[引擎] {engine['text']!r}")

    if ref is not None:
        n = max(len(engine["token_ids"]), len(ref["token_ids"]), 1)
        hit = sum(1 for a, b in zip(engine["token_ids"], ref["token_ids"]) if a == b)
        diverge = next((i for i, (a, b) in enumerate(
            zip(engine["token_ids"], ref["token_ids"])) if a != b), None)
        print()
        print(f"自由生成：{hit}/{n} 个 token 相同"
              + ("" if diverge is None else f"，从第 {diverge + 1} 个开始分叉"))
        if len(engine["token_ids"]) != len(ref["token_ids"]):
            print(f"实际续写长度（引擎/HF）：{len(engine['token_ids'])}/{len(ref['token_ids'])}")
        if diverge is not None and diverge < len(engine["scores"]):
            print("首处分叉的两个 token 在相同上文下的原始分数：")
            for side, token in (("引擎", engine["token_ids"][diverge]), ("HF", ref["token_ids"][diverge])):
                print(f"  {side} 选中 ID {token}，logit(引擎/HF) "
                      f"{engine['scores'][diverge][token].item():.8g}/{ref['scores'][diverge][token].item():.8g}")

    if args.teacher_forced > 0 and ref is not None:
        return 0 if print_scores(engine["scores"], ref["scores"], exact=args.exact) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
