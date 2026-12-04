"""只读取公开归档，在单核 CPU 重算同路径统计与受控错误。结果写到标准输出。"""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource

import numpy as np
from safetensors import deserialize


OUT = Path(__file__).resolve().parent.parent
PANEL = OUT / "tv_panel_100"
GLM = OUT / "glm5_dsa_tiny/tv_cold/session"
Q4 = OUT / "qwen4_exp_tiny"
LIMITS = (0.01, 0.03, 0.05, 0.10)
INPUTS = {}


def raw(path, expected=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"输入摘要不符 {path}")
    INPUTS[str(path.relative_to(OUT))] = digest
    return data


def load(path):
    return json.loads(raw(path))


def stats(cases, width):
    """分母含缺测。每条样本仅在所有规定位置有效时才可能达标。"""
    if sorted(cases) != list(range(100)):
        raise ValueError("输入必须是 0 至 99 共 100 条不同样本")
    valid_cases = valid_positions = 0
    maxima, first = [], {}
    over = {t: 0 for t in LIMITS}
    affected = {t: 0 for t in LIMITS}
    passed = 0
    for idx in sorted(cases):
        values = cases[idx]
        if len(values) != width:
            raise ValueError(f"{idx} 的位置数量有误")
        present = [(step, v) for step, v in enumerate(values) if v is not None]
        if any(not math.isfinite(v) or not 0 <= v <= 1 for _, v in present):
            raise ValueError("归档 TV 超出范围")
        valid_positions += len(present)
        complete = len(present) == width
        valid_cases += complete
        if not present:
            continue
        peak = max(v for _, v in present)
        maxima.append(peak)
        passed += complete and peak <= LIMITS[0]
        for t in LIMITS:
            hits = [(step, v) for step, v in present if v > t]
            over[t] += len(hits)
            affected[t] += bool(hits)
            if hits and t not in first:
                first[t] = {"id": idx, "offset": hits[0][0], "tv": hits[0][1]}
    return dict(expected_cases=100, valid_cases=valid_cases, expected_positions=100 * width,
                valid_positions=valid_positions, quality_passed=passed,
                max_tv=max(maxima, default=None), positions_over=over, cases_over=affected,
                first_over=first)


def public_table(path, candidate_path, checkpoint, protocol):
    d = load(path)
    raw(candidate_path, d["candidate_sha256"])
    if (d["scope"], d["total"], d["decode_steps"], d["protocol_sha256"], d["checkpoint_sha256"]) != (
            "public", 100, 16, protocol, checkpoint):
        raise ValueError(f"归档身份或范围不符 {path}")
    result = {}
    series = []
    for column in ("full_vs_hf_full", "chunk_vs_hf_chunk"):
        index = d["columns"].index(column)
        sequences = {}
        for row in d["rows"]:
            idx = row["id"]
            if idx in sequences or len(row["chunk_ends"]) < 2 or row["chunk_ends"][-1] != row["input_length"]:
                raise ValueError(f"重复样本或错误分段 {idx}")
            values = row["tv"][index]
            sequences[idx] = [None] * 17 if values is None else values
        result[column] = stats(sequences, 17)
        series.append(sequences)
    result["base"] = stats({i: series[0][i] + series[1][i] for i in range(100)}, 34)
    result["candidate_sha256"] = d["candidate_sha256"]
    result["checkpoint_sha256"] = checkpoint
    result["candidate_nonfinite_cases"] = sum(
        (row.get("first_anomaly") or {}).get("kind") == "nonfinite_logits" for row in d["rows"])
    return result


def panel_control(name, identity, protocol):
    full, shifts = {}, []
    raw(OUT / identity["candidate"], identity["candidate_sha256"])
    for offset in range(0, 100, 10):
        d = load(PANEL / name / f"{offset:03}-{offset + 9:03}.json")
        if not (d["ok"] and d["reference"]["greedy_verified"] and
                d["identity"]["candidate_sha256"] == identity["candidate_sha256"] and
                d["identity"]["protocol_sha256"] == protocol and d["identity"]["model"] == identity["model"]):
            raise ValueError(f"面板归档身份不符 {name}/{offset}")
        expected = list(range(offset, offset + 10))
        if [c["id"] for c in d["cases"]] != expected or [r["id"] for r in d["rows"]] != expected:
            raise ValueError("原始用例与逐步结果错位")
        for c, row in zip(d["cases"], d["rows"], strict=True):
            idx = c["id"]
            if len(c["continuation"]) != 16 or d["plans"][str(idx)]["full"] != [len(c["prompt"])]:
                raise ValueError(f"整段路径或续写不符 {idx}")
            full[idx] = row["full"]["tv"]
            peak = row["shifted_max_tv"]
            if not 0 <= peak <= 1:
                raise ValueError("错位对照无有效 TV")
            shifts.append(peak)
    return {"full_vs_hf_full": stats(full, 17),
            "reference_adjacent_positions": {"cases": len(shifts), "min_case_max": min(shifts),
                                             "max_case_max": max(shifts),
                                             "cases_over": {t: sum(x > t for x in shifts) for t in LIMITS}}}


def bf16_arrays(path, digest):
    for key, tensor in deserialize(raw(path, digest)):
        if tensor["dtype"] != "BF16":
            raise ValueError(f"非 BF16 输入 {path}/{key}")
        bits = np.frombuffer(tensor["data"], dtype="<u2").astype("<u4") << 16
        yield key, bits.view("<f4").reshape(tensor["shape"]).astype(np.float64)


def vocab_control(rows):
    # 所有位置共用同一张置换表，使词表映射错误在整个请求内一致。
    width = len(next(iter(rows.values())))
    permutation = np.random.Generator(np.random.PCG64(20261203)).permutation(width)
    results = []
    for label, logits in sorted(rows.items()):
        if logits.shape != (width,) or not np.isfinite(logits).all():
            raise ValueError(f"原生 logits 形状或有限性异常 {label}")
        exp = np.exp(logits - logits.max())
        prob = exp / exp.sum()
        mixed = prob[permutation]
        results.append(dict(position=label, vocab_permutation=float(np.abs(prob - mixed).sum() / 2),
                            identity=float(np.abs(prob - prob).sum() / 2),
                            mixture_5pct=float(np.abs(prob - (0.95 * prob + 0.05 * mixed)).sum() / 2)))
    return {"vocab": width, "seed": 20261203, "generator": "PCG64",
            "permutation_sha256": hashlib.sha256(permutation.astype("<i8").tobytes()).hexdigest(),
            "rows": results}


def controls():
    folder = OUT / "explore_regression/tool_samples/isolated_runs/hf-7773b41fc9a44d579a4133b644deed39"
    manifest = load(folder / "manifest.json")
    if not manifest["provenance"]["hf_reliable"] or manifest["calibration"]["status"] != "match":
        raise ValueError("Qwen3 原生张量缺少同路径校准")
    qwen = {}
    for item in manifest["items"]:
        if (item.get("module"), item.get("port")) == ("lm_head", "output"):
            arrays = dict(bf16_arrays(folder / item["file"], item["sha256"]))
            qwen[f"step_{item['step']}_last"] = arrays["value"][0, -1]
    if sorted(qwen) != ["step_0_last", "step_1_last"]:
        raise ValueError("缺少 Qwen3 预测位置")
    meta = load(Q4 / "checkpoint/reference.json")["cases"]["public"]
    q4 = dict(bf16_arrays(Q4 / "checkpoint" / meta["file"], meta["sha256"]))
    if not meta["ok"] or len(q4) != meta["prefill"] + meta["decode"]:
        raise ValueError("Qwen4 公开张量不完整")
    return {"qwen3_hf": vocab_control(qwen), "qwen4_text_hf_public": vocab_control(q4)}


def main():
    visible = {k: os.getenv(k) for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
    core = resource.getrlimit(resource.RLIMIT_CORE)
    affinity = sorted(os.sched_getaffinity(0))
    if list(visible.values()) != ["-1"] * 3 or len(affinity) != 1 or core != (0, 0):
        raise RuntimeError("需要显式隐藏 GPU、单核 CPU 和 core=0")
    models = load(PANEL / "models.json")
    raw(PANEL / "protocol.json")
    protocol = INPUTS["tv_panel_100/protocol.json"]
    tables = {"qwen3": public_table(Q4 / "feedback_control/qwen3_100.json", OUT / models["qwen3"]["candidate"],
                                    models["qwen3"]["checkpoint_sha256"], protocol)}
    for n in (2, 4, 5, 6, 7, 9, 10):
        tables[f"glm_{n}"] = public_table(GLM / f"attempt_{n}.public_errors.json", GLM / f"attempt_{n}.py",
                                          models["glm"]["checkpoint_sha256"], protocol)
    q4id = load(Q4 / "checkpoint/manifest.json")["checkpoint_sha256"]
    for n in (6, 7):
        tables[f"qwen4_{n}"] = public_table(Q4 / f"explore/attempt_{n}.public_errors.json",
                                            Q4 / f"explore/attempt_{n}.py", q4id, protocol)
    panels = {key: panel_control(key, entry, protocol) for key, entry in models.items()}
    result = dict(public_tables=tables, historical_panel=panels, vocab_controls=controls(),
                  thresholds=dict(quality_le=0.01, severe_gt=0.10),
                  execution=dict(device="cpu", cpu_affinity=affinity, core_limit=core, uid=os.geteuid(),
                                 visibility=visible, python=platform.python_version(), numpy=np.__version__),
                  input_sha256=INPUTS)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
