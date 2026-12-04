"""公开 TV 诊断。宿主只处理小型 JSON，完整词表在隔离 worker 间有界交接。"""

from __future__ import annotations

import atexit
import copy
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
from contextlib import ExitStack, redirect_stdout
from pathlib import Path

from .runtime import MAX_ARTIFACT_BYTES, PACKAGE, PYTHON, ROOT, _candidate_bytes, _safe_dir, _write_snapshot

TOTAL = 100
STEPS = 16
THRESHOLD = 0.01
COLUMNS = ("full_vs_hf_full", "chunk_vs_hf_full", "chunk_vs_hf_chunk")
PANEL = ROOT / "nanovllm_selector/outputs/tv_panel_100"
PROTOCOL_SHA = "6b48e470e0630f86611c2a078bd308acce5da12e52602f7ff51760661a0fe7cb"


def load_panel(folder=PANEL):
    raw = (folder / "protocol.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROTOCOL_SHA:
        raise ValueError("公开语料清单摘要不符")
    manifest = json.loads(raw)["prompts"]
    records = json.loads((folder / "panel.local.json").read_bytes())
    prompts = []
    for entry, record in zip(manifest, records, strict=True):
        text = record["text"]
        if (record["id"] != entry["id"] or record["limit"] != entry["limit"]
                or hashlib.sha256(text.encode()).hexdigest() != entry["text_sha256"]):
            raise ValueError(f"公开提示 {entry['id']} 文本摘要不符")
        prompts.append(dict(id=entry["id"], limit=entry["limit"], text=text))
    return prompts


def batch_size(vocab):
    if type(vocab) is not int or vocab <= 0:
        raise ValueError("配置缺少有效的 vocab_size")
    count = MAX_ARTIFACT_BYTES // (2 * (STEPS + 1) * vocab * 4 + 4096)
    if not count:
        raise ValueError("单条提示的完整词表超过交接上限")
    return min(20, count)


def prompt_limit(corpus_limit, context_limit):
    if type(context_limit) is not int or context_limit < STEPS + 2:
        raise ValueError("模型上下文不足以容纳可分段的提示和 16 步强制续写")
    return min(corpus_limit, context_limit - STEPS)


def check_ends(ends, n):
    budget = min(64, (n + 1) // 2)
    if (not isinstance(ends, list) or not 2 <= len(ends) <= n or ends[-1] != n
            or any(type(end) is not int or not 0 < end - start <= budget
                   for start, end in zip([0, *ends[:-1]], ends))):
        raise ValueError("分块边界不是预算内从空历史连续覆盖整个提示的实测分段")


def _widths(ends):
    return [end - start for start, end in zip([0, *ends[:-1]], ends)]


class Report:
    def __init__(self, digest):
        self.digest = digest
        self.rows = []
        self.first = None
        self.replay = None
        self.first_anomaly = None
        self.anomaly_replay = None
        self.issues = {}
        self.reference_info = None

    def issue(self, prompt_id, reason):
        self.issues.setdefault(reason[:512], []).append(prompt_id)

    def add(self, case, ends, vectors, chunk_exact=None):
        # Python 的 JSON 编码可往返还原双精度值，精确零可写为整数。
        if len(vectors) != len(COLUMNS):
            raise ValueError("评分缺少对照列")
        flags, tv = [], []
        for vector in vectors:
            if vector is None:
                flags.append(None)
                tv.append(None)
                continue
            if len(vector) != STEPS + 1 or any(type(x) not in (float, int) or not math.isfinite(x)
                                               or not 0 <= x <= 1 + 1e-14 for x in vector if x is not None):
                raise ValueError("评分缺少位置或包含非法 TV")
            flags.append("".join("?" if x is None else str(int(x > THRESHOLD)) for x in vector))
            tv.append([0 if x == 0 else x for x in vector])
        first = next((dict(step=s, column=COLUMNS[c], tv=vectors[c][s])
                      for s in range(STEPS + 1) for c, mask in enumerate(flags)
                      if mask is not None and mask[s] == "1"), None)
        row = dict(id=case["id"], input_length=len(case["input_ids"]), corpus_limit=case["corpus_limit"],
                   effective_limit=case["effective_limit"], chunk_ends=ends, tv=tv, over=flags, first_exceedance=first)
        if chunk_exact is not None:
            row["chunk_equal_logits"] = chunk_exact
        self.rows.append(row)
        replay = {**case, "chunk_ends": ends, "prompt_chunks": _widths(ends)}
        if self.replay is None or (self.first is None and first is not None):
            self.replay = replay
        if self.first is None and first is not None:
            self.first = {"id": case["id"], **first}
        # 整列缺失表示参照不可用。只有评分器逐步确认的候选非有限值才编码为 ?。
        anomaly = next((dict(step=s, column=COLUMNS[c], kind="nonfinite_logits")
                        for s in range(STEPS + 1) for c, mask in enumerate(flags)
                        if mask is not None and mask[s] == "?"), None)
        if anomaly is not None:
            row["first_anomaly"] = anomaly
            if self.first_anomaly is None:
                self.first_anomaly = {"id": case["id"], **anomaly}
                self.anomaly_replay = replay

    def finish(self, error=None):
        def measured(mask):
            return mask is not None and "?" not in mask

        complete_ids = {r["id"] for r in self.rows if all(measured(mask) for mask in r["over"])}
        summary = {}
        for name, columns in (("full", (0,)), ("legacy", (0, 1)), ("matched", (0, 2))):
            valid = [r for r in self.rows if all(measured(r["over"][i]) for i in columns)]
            passed = sum(all("1" not in r["over"][i] for i in columns) for r in valid)
            summary[name] = dict(measured=len(valid), passed=passed,
                                 meets_99_of_100=passed >= 99 if len(valid) == TOTAL else None)
        result = dict(scope="public", candidate_sha256=self.digest, protocol_sha256=PROTOCOL_SHA,
                      total=TOTAL, completed=len(complete_ids), complete=len(complete_ids) == TOTAL,
                      threshold=THRESHOLD, exceed_if=">", decode_steps=STEPS, columns=list(COLUMNS),
                      positions="0=prefill, 1..16=decode", over_encoding="每列按 step 顺序，1=超限",
                      tv_precision="CPU FP64", context_limit=self.replay["context_limit"] if self.replay else None,
                      first_order="id,step,column", missing_ids=sorted(set(range(TOTAL)) - complete_ids),
                      rows=self.rows, summary=summary, first_exceedance=self.first, replay=self.replay)
        if self.first_anomaly is not None:
            result.update(first_anomaly=self.first_anomaly, anomaly_replay=self.anomaly_replay,
                          over_encoding="每列按 step 顺序，0=达标，1=超限，?=候选 logits 非有限，整列 null=不可测")
            if self.first is None:
                result["replay"] = self.anomaly_replay
        if self.issues:
            result["issues"] = [dict(ids=ids, error=reason) for reason, ids in self.issues.items()]
        if self.reference_info is not None:
            result["reference"] = self.reference_info
        if error:
            result["error"] = error
        return result


def _run_batch(runtime, job, snapshot, prompts, vocab, report):
    def invoke(stage, request, mounts=(), collect=None):
        command = [PYTHON, "-B", "-m", PACKAGE + ".measurement", stage]
        try:
            reply = runtime._invoke(job, command, request=request, mounts=mounts,
                                    scratch="/result" if collect else None, collect=collect)
            if reply.get("ok") is not True:
                raise ValueError(str(reply.get("error", "worker 未成功结束"))[:512])
        except (RuntimeError, OSError, ValueError, tarfile.TarError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"{stage} 提示 {prompts[0]['id']}..{prompts[-1]['id']}：{exc}") from exc
        return reply

    ref, eng = job / "ref", job / "eng"
    reply = invoke("reference", prompts, collect=ref)
    cases = reply["cases"]
    report.reference_info = reply["reference"]
    for prompt, case in zip(prompts, cases, strict=True):
        limit = prompt_limit(prompt["limit"], case["context_limit"])
        if (case["id"] != prompt["id"] or case["effective_limit"] != limit or case["corpus_limit"] != prompt["limit"]
                or not 2 <= len(case["input_ids"]) <= limit
                or len(case["forced_ids"]) != STEPS or any(type(t) is not int or not 0 <= t < vocab
                   for t in case["input_ids"] + case["forced_ids"])):
            raise ValueError("HF 返回的公开输入或强制续词不完整")
    ends = invoke("engine", cases, [(snapshot, "/candidate.py")], eng)["chunk_ends"]
    expected = {f"{c['id']}.safetensors" for c in cases}
    if any({p.name for p in directory.iterdir()} != expected for directory in (ref, eng)):
        raise ValueError("交接目录的词表文件与本批提示不符")
    requests = []
    for case, boundaries in zip(cases, ends, strict=True):
        check_ends(boundaries, len(case["input_ids"]))
        requests.append({**case, "chunk_ends": boundaries})
    chunk = job / "chunk"
    issues = invoke("chunk_reference", requests, collect=chunk)["issues"]
    for req in requests:
        if str(req["id"]) in issues:
            req["chunk_error"] = issues[str(req["id"])]
    rows = invoke("score", requests, [(ref, "/ref"), (eng, "/eng"), (chunk, "/chunk")])["rows"]
    for case, boundaries, row in zip(cases, ends, rows, strict=True):
        if row["id"] != case["id"]:
            raise ValueError("评分未按相同的公开提示顺序返回")
        report.add(case, boundaries, row["tv"], row.get("chunk_equal_logits"))
        if "error" in row:
            report.issue(case["id"], row["error"])


def measure(runtime, candidate, *, prompt_ids=None):
    from .judge import checkpoint_sha256

    report = Report(None)
    checkpoint = None
    runtime.last_error = None
    try:
        source = _candidate_bytes(candidate)
        report.digest = hashlib.sha256(source).hexdigest()
        if runtime.device == "cpu":
            raise ValueError("nano-vLLM 候选需要 GPU")
        checkpoint = checkpoint_sha256(runtime.model_dir)
        prompts = load_panel()
        if prompt_ids is not None:
            selected = sorted(set(prompt_ids))
            if not selected or any(type(i) is not int or not 0 <= i < TOTAL for i in selected):
                raise ValueError("公开提示编号必须属于 0..99")
            prompts = [prompts[i] for i in selected]
        vocab = json.loads((runtime.model_dir / "config.json").read_bytes()).get("vocab_size")
        size = batch_size(vocab)
        for start in range(0, len(prompts), size):
            with tempfile.TemporaryDirectory(dir=_safe_dir(runtime.out_dir), prefix=".public-tv-") as temp:
                job = Path(temp)
                _run_batch(runtime, job, _write_snapshot(job, source), prompts[start:start + size], vocab, report)
        if checkpoint_sha256(runtime.model_dir) != checkpoint:
            report = Report(report.digest)
            raise ValueError("测量期间检查点发生变化，本轮数值无效")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, tarfile.TarError, subprocess.SubprocessError) as exc:
        runtime.last_error = str(exc)[-1500:]
    result = report.finish(runtime.last_error)
    result.update(checkpoint_sha256=checkpoint, worker_image=runtime.image, worker_image_id=runtime._image_id,
                  hf_attention=(report.reference_info or {}).get("attention"))
    if runtime._gpu:
        result["gpu"] = {"device": runtime.device, "pci": runtime._gpu[1]}
    return result


def _matrix(value, vocab, *, require_finite=True):
    import torch

    if value.shape != (STEPS + 1, vocab) or value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("需要 prefill 和 16 步 decode 的完整词表浮点分数")
    if require_finite and not torch.isfinite(value).all():
        raise ValueError("HF 参照的完整词表含非有限分数")


def distances(actual, reference, vocab):
    import torch

    _matrix(actual, vocab, require_finite=False)
    _matrix(reference, vocab)
    actual, reference = actual.cpu(), reference.cpu()
    finite = torch.isfinite(actual).all(-1)
    partial = not finite.all().item()
    if partial:
        actual, reference = actual[finite], reference[finite]
    diff = actual.double().softmax(-1)
    diff.sub_(reference.double().softmax(-1))
    tv = diff.abs_().sum(-1).mul_(0.5).tolist()
    if partial:
        values = iter(tv)
        return [next(values) if ok else None for ok in finite.tolist()]
    return tv


def reference(prompts, *, model_dir="/model", result_dir=Path("/result")):
    import torch
    import transformers
    from safetensors.torch import save_file
    from transformers import AutoTokenizer
    from ..evaluate import load_reference_model

    model = load_reference_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    config = copy.deepcopy(model.generation_config)
    config.do_sample = False
    config.num_beams = config.num_return_sequences = 1
    config.eos_token_id = config.forced_eos_token_id = config.forced_bos_token_id = None
    config.pad_token_id = tokenizer.pad_token_id or 0
    config.use_cache = True
    options = {"use_model_defaults": False} if "use_model_defaults" in inspect.signature(model.generate).parameters else {}
    cases = []
    for prompt in prompts:
        context_limit = model.config.max_position_embeddings
        limit = prompt_limit(prompt["limit"], context_limit)
        ids = tokenizer.encode(prompt["text"])[:limit]
        if not 2 <= len(ids) <= limit:
            raise ValueError(f"公开提示 {prompt['id']} 不足两个词元，无法分段")
        token_ids = torch.tensor([ids], device=model.device)
        output = model.generate(token_ids, attention_mask=torch.ones_like(token_ids), generation_config=config,
                                **options, do_sample=False, eos_token_id=None, max_new_tokens=STEPS + 1,
                                return_dict_in_generate=True, output_logits=True)
        scores = torch.cat(output.logits, dim=0).cpu().contiguous()
        _matrix(scores, model.config.vocab_size)
        generated = output.sequences[0].tolist()
        if generated != ids + scores.argmax(-1).tolist():
            raise ValueError(f"公开提示 {prompt['id']} 的 HF 生成历史与原始分数逐步贪心不符")
        save_file({"full": scores}, result_dir / f"{prompt['id']}.safetensors")
        cases.append(dict(id=prompt["id"], input_ids=ids, forced_ids=generated[len(ids):-1],
                          corpus_limit=prompt["limit"], effective_limit=limit, context_limit=context_limit))
    return dict(ok=True, cases=cases, reference=dict(torch=str(torch.__version__), transformers=transformers.__version__,
                hip=torch.version.hip, device=torch.cuda.get_device_name(0) if model.device.type == "cuda" else str(model.device),
                dtype=str(model.dtype),
                attention=model.config._attn_implementation, vocab_size=model.config.vocab_size))


def engine_path(llm, case, budget, vocab):
    import torch
    from nanovllm import SamplingParams
    from nanovllm.utils.context import get_context

    prompt, forced = case["input_ids"], case["forced_ids"]
    n = len(prompt)
    runner = llm.model_runner
    ends, tokens, positions, rows = [], [], [], []
    llm.scheduler.max_num_batched_tokens = budget

    def inputs(module, args):
        ids, pos = args
        tokens.append(ids.detach().clone())
        positions.append(pos.detach().clone())
        ctx = get_context()
        if ctx.is_prefill:
            start = ends[-1] if ends else 0
            end = start + ids.numel()
            if ctx.cu_seqlens_q_list != [0, end - start] or ctx.cu_seqlens_k_list != [0, end] or end > n:
                raise ValueError("引擎 prefill 的新增长度和历史长度不符")
            ends.append(end)
        elif not ends or ends[-1] != n or ids.numel() != 1 or ctx.context_lens_list != [n + len(rows)]:
            raise ValueError("引擎 decode 的位置与实测 prefill 历史不符")

    def capture(module, args):
        if ends[-1] == n:
            scores = args[0]
            if scores.shape != (1, vocab):
                raise ValueError("引擎采样器收到的完整词表形状不符")
            # FP32 采样器会就地缩放 logits，必须在采样前复制。
            rows.append(scores[0].detach().clone())

    def force(module, args, output):
        if ends[-1] == n and 0 < len(rows) <= STEPS:
            return torch.full_like(output, forced[len(rows) - 1])

    with ExitStack() as stack:
        stack.enter_context(runner.model.register_forward_pre_hook(inputs))
        stack.enter_context(runner.sampler.register_forward_pre_hook(capture))
        stack.enter_context(runner.sampler.register_forward_hook(force))
        result = llm.generate([prompt], SamplingParams(temperature=1e-8, max_tokens=STEPS + 1, ignore_eos=True),
                              use_tqdm=False)
    if (torch.cat(tokens).tolist() != prompt + forced or torch.cat(positions).tolist() != list(range(n + STEPS))
            or len(result) != 1 or len(result[0]["token_ids"]) != STEPS + 1 or result[0]["token_ids"][:-1] != forced):
        raise ValueError("实际模型输入、位置或引擎返回的逐步历史与强制续词不符")
    scores = torch.stack(rows).cpu()
    _matrix(scores, vocab, require_finite=False)
    return scores, ends


def engine(cases, *, save_scores=None):
    from nanovllm import LLM
    from nanovllm.models import ARCH
    from safetensors.torch import save_file
    from transformers import AutoConfig
    from .judge import _candidate_class

    config = AutoConfig.from_pretrained("/model", local_files_only=True, trust_remote_code=False)
    path = Path("/candidate.py")
    cls = _candidate_class(path, path.read_bytes(), config.architectures)
    ARCH[cls.__name__] = cls
    # 最后一次采样产生的词元不再输入模型。只为实际消费的历史预留 KV 空间。
    longest = max(len(c["input_ids"]) for c in cases) + STEPS
    if longest > config.max_position_embeddings or any(c["context_limit"] != config.max_position_embeddings for c in cases):
        raise ValueError("引擎检查点上下文与 HF 参照不符，或本批请求超过模型上限")
    llm = LLM("/model", enforce_eager=True, tensor_parallel_size=1, max_model_len=longest,
              max_num_batched_tokens=longest, max_num_seqs=1, gpu_memory_utilization=0.35)
    ends = []
    try:
        if type(llm.model_runner.model) is not cls:
            raise ValueError("引擎实际模型与候选类不符")
        if llm.scheduler.block_manager is not None:
            llm.scheduler.block_manager.reuse_prefix = False
        for case in cases:
            n = len(case["input_ids"])
            full, whole = engine_path(llm, case, n, config.vocab_size)
            if whole != [n]:
                raise ValueError("整段参照要求引擎一次完成 prefill")
            chunk, boundaries = engine_path(llm, case, min(64, (n + 1) // 2), config.vocab_size)
            check_ends(boundaries, n)
            ends.append(boundaries)
            scores = {"full": full, "chunk": chunk}
            if save_scores is None:
                save_file(scores, f"/result/{case['id']}.safetensors")
            else:
                save_scores(case, scores)
    finally:
        atexit.unregister(llm.exit)
        llm.exit()
    return dict(ok=True, chunk_ends=ends)


def hf_chunk(model, case, *, verify_inputs=False):
    import torch
    from .worker import forwards

    ends = case["chunk_ends"]
    widths = _widths(ends)
    outputs = []
    calls = 0
    consumed = 0
    history = case["input_ids"] + case["forced_ids"]

    def capture(module, args, output):
        nonlocal calls
        logits = output.logits
        width = widths[calls] if calls < len(widths) else 1
        if verify_inputs and (logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] not in (1, width)
                              or logits.shape[2] != model.config.vocab_size):
            raise ValueError("HF 未返回当前单请求对应的完整词表 logits")
        calls += 1
        if calls >= len(widths):
            outputs.append(logits[0, -1].detach().clone())

    def keep_last(module, args, kwargs):
        kwargs["logits_to_keep"] = 1
        return args, kwargs

    def verify(module, args, kwargs):
        nonlocal consumed
        width = widths[calls] if calls < len(widths) else 1
        ids = kwargs.get("input_ids")
        if ids is None or ids.tolist() != [history[consumed:consumed + width]]:
            raise ValueError("HF 实际消费的 token 与冻结输入不符")
        positions = [kwargs[k] for k in ("position_ids", "cache_position") if kwargs.get(k) is not None]
        if positions:
            expected = list(range(consumed, consumed + width))
            if any(pos.reshape(-1).tolist() != expected for pos in positions):
                raise ValueError("HF 实际位置与冻结输入不符")
        else:
            mask = kwargs.get("attention_mask")
            cache = kwargs.get("past_key_values")
            history_length = 0 if cache is None else cache.get_seq_length()
            if (mask is None or tuple(mask.shape) != (1, consumed + width) or not (mask == 1).all().item()
                    or int(history_length) != consumed):
                raise ValueError("无法确认 HF 本步的历史长度和位置")
        consumed += width

    with ExitStack() as stack:
        if verify_inputs:
            stack.enter_context(model.register_forward_pre_hook(verify, with_kwargs=True))
        if "logits_to_keep" in inspect.signature(model.forward).parameters:
            stack.enter_context(model.register_forward_pre_hook(keep_last, with_kwargs=True))
        stack.enter_context(model.register_forward_hook(capture))
        forwards(model, case["input_ids"], case["forced_ids"], None, [], None, None, prompt_chunks=widths)
    if verify_inputs and consumed != len(history):
        raise ValueError("HF 运行没有覆盖全部预定输入")
    result = torch.stack(outputs).cpu()
    _matrix(result, model.config.vocab_size)
    return result


def chunk_reference(cases):
    from safetensors.torch import save_file
    from ..evaluate import load_reference_model

    model = load_reference_model("/model")
    issues = {}
    for case in cases:
        try:
            reference_scores = hf_chunk(model, case)
            save_file({"chunk": reference_scores}, f"/result/{case['id']}.safetensors")
        except (ValueError, RuntimeError, AttributeError, TypeError) as exc:
            issues[str(case["id"])] = f"HF 分段参照不可用：{type(exc).__name__}: {exc}"[:512]
    return dict(ok=True, issues=issues)


def score(cases):
    from safetensors.torch import load_file

    vocab = json.loads(Path("/model/config.json").read_bytes())["vocab_size"]
    rows = []
    for case in cases:
        name = f"{case['id']}.safetensors"
        actual = load_file("/eng/" + name)
        full = load_file("/ref/" + name)["full"]
        if set(actual) != {"chunk", "full"}:
            raise ValueError("候选文件缺少指定路径的分数")
        tv = [distances(actual["full"], full, vocab), distances(actual["chunk"], full, vocab)]
        row = dict(id=case["id"], tv=tv)
        if "chunk_error" in case:
            tv.append(None)
            row["error"] = case["chunk_error"]
        else:
            chunk = load_file("/chunk/" + name)["chunk"]
            tv.append(distances(actual["chunk"], chunk, vocab))
            equal = actual["chunk"].eq(chunk).all(-1).tolist()
            row["chunk_equal_logits"] = "".join("?" if value is None else str(int(exact))
                                                for value, exact in zip(tv[-1], equal, strict=True))
        rows.append(row)
    return dict(ok=True, rows=rows)


def main():
    import torch

    os.environ.update(GLOO_SOCKET_IFNAME="lo", NCCL_SOCKET_IFNAME="lo")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    try:
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            phases = {"reference": reference, "engine": engine, "chunk_reference": chunk_reference, "score": score}
            if sys.argv[1].startswith("tv_"):
                from .tv_acceptance import prepare_reference, score_base
                phases.update(tv_reference=prepare_reference, tv_engine=engine, tv_score=score_base)
            if sys.argv[1].startswith("prefix_"):
                from . import prefix_tv
                phases.update(prefix_reference=prefix_tv.reference, prefix_engine=prefix_tv.engine,
                              prefix_score=prefix_tv.score)
            phase = sys.argv[1]
            request = json.load(sys.stdin)
            if sys.argv[2:] == ["--bind-artifacts"]:
                from .tv_artifacts import run_producer
                result = run_producer(phase, request, phases[phase])
            else:
                result = phases[phase](request)
    except Exception as exc:
        result = dict(ok=False, error=f"{type(exc).__name__}: {exc}"[:512])
    print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
