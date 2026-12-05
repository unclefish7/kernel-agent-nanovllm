"""同路径 TV 正式验收；宿主固定输入、覆盖条件和发布判据。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .measurement import STEPS, THRESHOLD, TOTAL, batch_size
from .runtime import PACKAGE, PYTHON, _candidate_bytes, _safe_dir, _write_snapshot
from .tv_artifacts import digest, verify

CRITERION = "matched_tv_v2"
SEVERE = 0.10


class Acceptance:
    def __init__(self, scope, *, test_prefix):
        self.scope = scope
        self.paths = ("full", "chunk", "prefix") if test_prefix else ("full", "chunk")
        self.rows = []
        self.cases = {}

    def record(self, case):
        i = case["id"]
        if i in self.cases or type(i) is not int or not 0 <= i < TOTAL:
            raise ValueError("TV 样本编号重复或超出范围")
        self.cases[i] = case
        row = dict(id=i, input_length=len(case["input_ids"]), chunk_ends=case["chunk_ends"],
                   case_sha256=digest(case), tv=dict.fromkeys(self.paths), issues={})
        if "prefix" in self.paths:
            row.update(prefix_expected=len(case["prefix_ids"]), prefix_hit=None)
        self.rows.append(row)
        return row

    def scores(self, row, path, values):
        if (path not in self.paths or not isinstance(values, list) or len(values) != STEPS + 1
                or any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)
                                         or not 0 <= v <= 1 + 1e-14) for v in values)):
            raise ValueError("无效的逐步 TV 向量")
        row["tv"][path] = values

    def issue(self, row, path, origin, message):
        row["issues"].setdefault(path, []).append({"origin": origin, "error": str(message)[:512]})

    def finish(self):
        for row in self.rows:
            row["over"] = {}
        base = self._score({"full": ("full",), "chunk": ("chunk",), "base": ("full", "chunk")}, "base")
        stats = base["summary"]
        rank = [stats["base"]["passed"] / TOTAL, (stats["full"]["passed"] + stats["chunk"]["passed"]) / (2 * TOTAL),
                -(stats["base"]["maximum"] or 0.)]
        certification = dict(ok=False, outcome="not_tested")
        if "prefix" in self.paths:
            certification = self._score({"prefix": ("prefix",)}, "prefix")
            stats["prefix"] = certification.pop("summary")["prefix"]
            certification.update(stats["prefix"], hits=sum(
                row["prefix_hit"] == row["prefix_expected"] for row in self.rows))
        return dict(**base, scope=self.scope, total=TOTAL, threshold=THRESHOLD, severe_threshold=SEVERE,
                    decode_steps=STEPS, rows=self.rows, quality_rank=rank, prefix_certification=certification)

    def _score(self, groups, joint):
        summary = {k: dict(total=TOTAL, measured=0, passed=0, maximum=None) for k in groups}
        failed_paths = set()
        first = severe = hard = reference = evaluation = None
        for row in self.rows:
            maxima = {}
            for path in groups[joint]:
                vector = row["tv"][path]
                issues = row["issues"].get(path, [])
                for issue in issues:
                    event = dict(id=row["id"], path=path, **issue)
                    if issue["origin"] == "candidate":
                        hard = hard or event
                        failed_paths.add(path)
                    elif issue["origin"] == "evaluation":
                        evaluation = evaluation or event
                    else:
                        reference = reference or event
                if path == "prefix" and row["prefix_hit"] is not None and row["prefix_hit"] != row["prefix_expected"]:
                    row["over"][path] = None
                    hard = hard or dict(id=row["id"], path=path, error="目标请求没有命中预定前缀",
                                        expected=row["prefix_expected"], actual=row["prefix_hit"])
                    failed_paths.add(path)
                    continue
                if vector is None or issues or (path == "prefix" and row["prefix_hit"] is None):
                    row["over"][path] = None
                    continue
                row["over"][path] = "".join("?" if v is None else str(int(v > THRESHOLD)) for v in vector)
                if None not in vector:
                    maxima[path] = max(vector)
                for step, value in enumerate(vector):
                    event = dict(id=row["id"], path=path, step=step, tv=value)
                    if value is None:
                        hard = hard or {**event, "error": "候选词表包含非有限值"}
                        failed_paths.add(path)
                    elif value > THRESHOLD:
                        if first is None or (event["id"], step) < (first["id"], first["step"]):
                            first = event
                        if value > SEVERE and (severe is None or (event["id"], step) < (severe["id"], severe["step"])):
                            severe = event
                        if value > SEVERE:
                            failed_paths.add(path)
            for key, paths in groups.items():
                if all(p in maxima for p in paths):
                    largest = max(maxima[p] for p in paths)
                    stat = summary[key]
                    stat["measured"] += 1
                    stat["passed"] += int(largest <= THRESHOLD)
                    stat["maximum"] = max(stat["maximum"] or 0., largest)
        for group, paths in groups.items():
            stat = summary[group]
            if failed_paths.intersection(paths):
                stat["outcome"] = "candidate_failed"
            else:
                stat["outcome"] = "passed" if stat["measured"] == TOTAL else "reference_unreliable"
        complete = summary[joint]["measured"] == TOTAL
        if hard or severe:
            outcome = "candidate_failed"
        elif evaluation:
            outcome = "evaluation_error"
        elif not complete or reference:
            outcome = "reference_unreliable"
        else:
            outcome = "passed"
        summary[joint]["outcome"] = outcome
        result = dict(ok=outcome == "passed", outcome=outcome, complete=complete, summary=summary,
                      first_exceedance=first, first_severe=severe, first_hard_error=hard,
                      first_reference_error=reference, first_evaluation_error=evaluation)
        for key, event in (("replay", first), ("severe_replay", severe), ("hard_replay", hard),
                           ("reference_replay", reference), ("evaluation_replay", evaluation)):
            result[key] = self.cases[event["id"]] if event else None
        if outcome != "passed":
            result["error"] = (hard or severe or evaluation or reference or {}).get("error") or (
                f"单步 TV 超过 {SEVERE}" if severe else "必测样本或同路径参照不完整")
        return result


def protocol(runtime):
    from .tv_cases import corpus_digest, validate_prefix_limitation
    from .judge import checkpoint_sha256

    checkpoint = checkpoint_sha256(runtime.model_dir)
    limitation = runtime.prefix_limitation
    validate_prefix_limitation(checkpoint, limitation)
    tokenizer = tokenizer_digest(runtime.model_dir)
    return dict(criterion=CRITERION, threshold=THRESHOLD, severe_threshold=SEVERE, samples=TOTAL,
                decode_steps=STEPS, public=corpus_digest("public"), holdout=corpus_digest("holdout"),
                capabilities={"required": ["full", "chunk"], "separate": ["prefix"]},
                prefix_block_size=256, prefix_limitation=limitation, checkpoint_sha256=checkpoint,
                tokenizer_sha256=tokenizer, hf_attention=runtime.hf_attention, worker_image=runtime.image,
                worker_image_id=runtime._image_id, device=runtime.device, worker_source_sha256=runtime.worker_source_sha256)


def tokenizer_digest(model):
    names = ("tokenizer", "vocab", "merges", "added_tokens", "special_tokens", "spiece",
             "sentencepiece", "chat_template")
    assets = {str(p.relative_to(model)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in model.rglob("*") if p.is_file() and
              (p.name.startswith(names) or p.suffix in (".model", ".tiktoken", ".spm", ".bpe", ".vocab"))}
    return digest(assets)


def prepare_reference(prompts, *, save_scores=None):
    """由可信分词器确定输入；按冻结的续写词元分别运行整段和分段 HF。"""
    import torch
    import transformers
    from transformers import AutoTokenizer
    from safetensors.torch import save_file
    from ..evaluate import load_reference_model
    from .measurement import hf_chunk, prompt_limit
    from .prefix_tv import _fork_model
    from .tv_cases import make_case

    model = load_reference_model("/model")
    tokenizer = AutoTokenizer.from_pretrained("/model", local_files_only=True, trust_remote_code=False)
    vocab = model.config.vocab_size
    maximum = model.config.max_position_embeddings
    cases, issues = [], {}
    for prompt in prompts:
        limit = prompt_limit(prompt["limit"], maximum)
        ids = tokenizer.encode(prompt["text"])[:limit]
        if len(ids) < 2 or any(type(t) is not int or not 0 <= t < vocab for t in ids):
            raise ValueError("冻结提示不能形成合法的多段输入")
        case = make_case(prompt["scope"], prompt["id"], ids, vocab, maximum)
        budget = min(64, (len(ids) + 1) // 2)
        case.update(chunk_ends=list(range(budget, len(ids), budget)) + [len(ids)],
                    corpus_limit=prompt["limit"], effective_limit=limit, context_limit=maximum)
        cases.append(case)
        scores = {}
        for path, ends in (("full", [len(ids)]), ("chunk", case["chunk_ends"])):
            try:
                scores[path] = hf_chunk(_fork_model(model), {**case, "chunk_ends": ends}, verify_inputs=True)
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as exc:
                issues.setdefault(str(case["id"]), {})[path] = f"{type(exc).__name__}: {exc}"[:512]
        if scores:
            if save_scores is None:
                save_file(scores, f"/result/{case['id']}.safetensors")
            else:
                save_scores(case, scores)
    return dict(ok=True, cases=cases, issues=issues, reference=dict(dtype=str(model.dtype),
                attention=model.config._attn_implementation, torch=str(torch.__version__),
                transformers=transformers.__version__, vocab_size=vocab))


def score_base(cases):
    import torch
    from safetensors.torch import load_file
    from .measurement import _matrix, distances

    vocab = json.loads(Path("/model/config.json").read_bytes())["vocab_size"]
    rows = []
    for case in cases:
        filename = f"{case['id']}.safetensors"
        eng = load_file(Path("/eng") / filename)
        if set(eng) != {"full", "chunk"}:
            raise ValueError("候选缺少预定路径的 logits")
        hf_file = Path("/ref") / filename
        hf = load_file(hf_file) if hf_file.exists() else {}
        if set(hf) != set(case["paths"]):
            raise ValueError("参照文件与已确认路径不符")
        nonfinite_steps = {}
        for path in eng.keys() - hf.keys():
            _matrix(eng[path], vocab, require_finite=False)
            bad = (~torch.isfinite(eng[path]).all(-1)).nonzero().flatten().tolist()
            if bad:
                nonfinite_steps[path] = bad
        rows.append(dict(id=case["id"], tv={p: distances(eng[p], hf[p], vocab) for p in hf},
                         nonfinite_steps=nonfinite_steps))
    return dict(ok=True, rows=rows)


class PhaseError(ValueError):
    def __init__(self, phase, reason, origin):
        super().__init__(f"{phase}: {reason}")
        self.origin = origin


def _batch(runtime, job, snapshot, prompts, vocab, table, checkpoint, candidate_hash):
    from .measurement import prompt_limit
    from .tv_cases import make_case

    def invoke(phase, request, *, mounts=(), collect=None):
        command = [PYTHON, "-B", "-m", PACKAGE + ".measurement", phase]
        if collect is not None:
            command.append("--bind-artifacts")
        result = runtime._invoke(job, command,
                                 request=request, mounts=mounts, scratch="/result" if collect else None,
                                 collect=collect)
        if result.get("ok") is not True:
            origin = {"tv_engine": "candidate", "prefix_engine": "candidate",
                      "tv_reference": "reference", "prefix_reference": "reference"}.get(phase, "evaluation")
            if result.get("stage") == "runtime" and result.get("outcome") == "evaluation_error":
                origin = "evaluation"
            raise PhaseError(phase, str(result.get("error", "worker 无结果"))[:1200], origin)
        return result

    receipts = {}
    def attest(phase, directory, plan, result):
        identity = dict(phase=phase, checkpoint_sha256=checkpoint)
        if phase.endswith("_engine"):
            identity["candidate_sha256"] = candidate_hash
        verify(directory, plan, result["receipts"], identity)
        receipts[phase] = digest(result["receipts"])

    ref, eng = job / "ref", job / "eng"
    reply = invoke("tv_reference", prompts, collect=ref)
    cases = reply["cases"]
    entries = []
    for prompt, case in zip(prompts, cases, strict=True):
        maximum, tokens = case["context_limit"], case["input_ids"]
        expected = make_case(table.scope, prompt["id"], tokens, vocab, maximum)
        limit = prompt_limit(prompt["limit"], maximum)
        budget = min(64, (len(tokens) + 1) // 2)
        if (len(tokens) < 2 or len(tokens) > limit or any(case.get(k) != v for k, v in expected.items())
                or case["corpus_limit"] != prompt["limit"] or case["effective_limit"] != limit
                or case["chunk_ends"] != list(range(budget, len(tokens), budget)) + [len(tokens)]):
            raise ValueError("可信分词请求与冻结的预填充分段或续写不符")
        entry = table.record(case)
        entries.append(entry)
        for path, reason in reply["issues"].get(str(case["id"]), {}).items():
            table.issue(entry, path, "reference", reason)

    requests = [dict(id=r["id"], paths=[p for p in ("full", "chunk") if p not in r["issues"]]) for r in entries]
    attest("tv_reference", ref, [(c, r["paths"]) for c, r in zip(cases, requests, strict=True)], reply)
    capture = invoke("tv_engine", cases, mounts=[(snapshot, "/candidate.py")], collect=eng)
    attest("tv_engine", eng, [(c, ["full", "chunk"]) for c in cases], capture)
    for entry, ends in zip(entries, capture["chunk_ends"], strict=True):
        if ends != entry["chunk_ends"]:
            raise PhaseError("engine", "实际分段与冻结边界不符", "candidate")
    scored = invoke("tv_score", requests, mounts=[(eng, "/eng"), (ref, "/ref")])
    for entry, req, row in zip(entries, requests, scored["rows"], strict=True):
        if row["id"] != entry["id"] or set(row["tv"]) != set(req["paths"]):
            raise ValueError("基础评分样本或路径不符")
        for path, vector in row["tv"].items():
            table.scores(entry, path, vector)
        for path, steps in row["nonfinite_steps"].items():
            table.issue(entry, path, "candidate", f"候选词表包含非有限值，首次出现在第 {steps[0]} 步")
    if "prefix" in table.paths:
        try:
            _prefix_batch(job, snapshot, cases, entries, table, invoke, attest)
        except (OSError, ValueError, RuntimeError, LookupError, TypeError, AttributeError,
                subprocess.SubprocessError, tarfile.TarError) as exc:
            origin = exc.origin if isinstance(exc, PhaseError) else "evaluation"
            for entry in entries:
                table.issue(entry, "prefix", origin, str(exc))
    return reply["reference"], receipts


def _prefix_batch(job, snapshot, cases, entries, table, invoke, attest):
    runnable = []
    for entry, case in zip(entries, cases, strict=True):
        if not case["prefix_available"]:
            table.issue(entry, "prefix", "reference", "模型上下文不足以容纳一整页前缀及本样本")
        else:
            runnable.append((entry, {**case, "input_ids": case["target_suffix_ids"]}))
    if not runnable:
        return
    prefix_cases = [case for _, case in runnable]
    pe, pr = job / "prefix-engine", job / "prefix-reference"

    def attest_prefix(stage, directory, result):
        completed = set(result.get("nonfinite_steps", {}))
        plan = [(c, ["prefix"] if str(c["id"]) in completed or str(c["id"]) not in result["issues"]
                 else []) for c in prefix_cases]
        attest(stage, directory, plan, result)

    engine = invoke("prefix_engine", prefix_cases, mounts=[(snapshot, "/candidate.py")], collect=pe)
    attest_prefix("prefix_engine", pe, engine)
    for entry, case in runnable:
        key = str(case["id"])
        hit = engine["hits"].get(key)
        if hit is None or type(hit) is int:
            entry["prefix_hit"] = hit
        else:
            table.issue(entry, "prefix", "evaluation", "前缀命中记录应为整数")
        if key in engine["issues"] and key not in engine.get("nonfinite_steps", {}):
            table.issue(entry, "prefix", "candidate", engine["issues"][key])
    reference = invoke("prefix_reference", prefix_cases, collect=pr)
    attest_prefix("prefix_reference", pr, reference)
    valid = []
    for entry, case in runnable:
        key = str(case["id"])
        if key in reference["issues"]:
            table.issue(entry, "prefix", "reference", reference["issues"][key])
            if key in engine.get("nonfinite_steps", {}):
                table.issue(entry, "prefix", "candidate", engine["issues"][key])
        if "prefix" not in entry["issues"]:
            if type(entry["prefix_hit"]) is not int or reference["hits"].get(key) != 256:
                raise ValueError("前缀评分缺少可核实的命中记录")
            valid.append((entry, case))
    if valid:
        res = invoke("prefix_score", [case for _, case in valid], mounts=[(pe, "/eng"), (pr, "/ref")])
        for (entry, _), row in zip(valid, res["rows"], strict=True):
            if row["id"] != entry["id"]:
                raise ValueError("前缀评分样本编号不符")
            table.scores(entry, "prefix", row["tv"])


def measure(runtime, candidate, *, holdout, policy, prompt_ids=None):
    from .judge import checkpoint_sha256
    from .tv_cases import load_cases

    scope = "holdout" if holdout else "public"
    table = Acceptance(scope, test_prefix=policy["prefix_limitation"] is None)
    source = _candidate_bytes(candidate)
    candidate_hash = hashlib.sha256(source).hexdigest()
    reference = failure = manifest = None
    batches = []
    try:
        prompts = load_cases(scope)
        if [p["id"] for p in prompts] != list(range(TOTAL)):
            raise ValueError("验收语料编号不完整")
        if prompt_ids is not None:
            prompts = [prompts[i] for i in prompt_ids]
        vocab = json.loads((runtime.model_dir / "config.json").read_bytes())["vocab_size"]
        size = batch_size(vocab)
        for start in range(0, len(prompts), size):
            with tempfile.TemporaryDirectory(prefix=".matched-tv-", dir=_safe_dir(runtime.out_dir)) as temp:
                job = Path(temp)
                batch = [dict(p, scope=scope) for p in prompts[start:start + size]]
                observation, receipts = _batch(runtime, job, _write_snapshot(job, source), batch, vocab, table,
                                               policy["checkpoint_sha256"], candidate_hash)
                batches.append(dict(first_id=batch[0]["id"], last_id=batch[-1]["id"], receipts=receipts))
                if reference is not None and observation != reference:
                    raise ValueError("参照环境在批次之间发生变化")
                reference = observation
        if _candidate_bytes(candidate) != source:
            raise ValueError("正式 TV 验收期间候选文件发生变化")
        if (checkpoint_sha256(runtime.model_dir) != policy["checkpoint_sha256"]
                or tokenizer_digest(runtime.model_dir) != policy["tokenizer_sha256"]):
            raise ValueError("验收期间权重、配置或分词器改变")
        if len(table.cases) == TOTAL:
            manifest = freeze_inputs(runtime.out_dir, scope, policy, list(table.cases.values()))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError, tarfile.TarError) as exc:
        origin = exc.origin if isinstance(exc, PhaseError) else "evaluation"
        failure = {"candidate": "candidate_failed", "reference": "reference_unreliable",
                   "evaluation": "evaluation_error"}[origin], str(exc)
    result = table.finish()
    if failure:
        result.update(ok=False, outcome=failure[0], error=failure[1][:2000])
    result.update(reference=reference, candidate_sha256=candidate_hash, checkpoint_sha256=policy["checkpoint_sha256"],
                  protocol_sha256=digest(policy), corpus_sha256=policy[scope], worker_image_id=runtime._image_id,
                  input_manifest_sha256=digest(list(table.cases.values())), input_manifest=manifest,
                  prefix_limitation=policy["prefix_limitation"], artifact_batches=batches)
    return result


def freeze_inputs(directory, scope, policy, cases):
    """同一协议的所有候选必须消费相同的实际输入。用硬链接原子发布，复跑时核对内容。"""
    name = f"{scope}.inputs.{digest(policy)[:16]}.json"
    data = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    target = directory / name
    with tempfile.NamedTemporaryFile(dir=directory) as scratch:
        scratch.write(data)
        scratch.flush()
        try:
            os.link(scratch.name, target)
        except FileExistsError:
            if target.is_symlink() or target.read_bytes() != data:
                raise ValueError("同一协议下的输入与先前冻结清单不符")
    return name
