"""宿主队列入口。plan 只读校验，run 顺序调用真实验收并留存每次回执。"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from nanovllm_selector.port.explore.judge import checkpoint_sha256
from nanovllm_selector.port.explore.runtime import DockerRuntime


CARDS = {"0": ("0000:03:00.0", 56831), "1": ("0000:27:00.0", 7466),
         "2": ("0000:43:00.0", 28637)}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(spec, manifest):
    model = ROOT / spec["model"]
    if spec["checkpoint_sha256"] != checkpoint_sha256(model):
        raise ValueError(f"checkpoint 摘要不符 {model}")
    checks = {spec["candidate"]: spec["candidate_sha256"], **spec.get("evidence_sha256", {})}
    for name, expected in manifest["inventory"][spec["model"]]["tokenizer_sha256"].items():
        checks[str(model / name)] = expected
    for name, expected in checks.items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"输入或证据摘要不符 {name}")
    if spec["require_reuse"]:
        return None
    return {"checkpoint_sha256": spec["checkpoint_sha256"], "reason": spec["base_only_reason"],
            "evidence": json.dumps(spec["evidence_sha256"], ensure_ascii=False, sort_keys=True)}


def resource_snapshot(gpu):
    pci, guid = CARDS[gpu]
    device = Path("/sys/bus/pci/devices") / pci
    allocations = {}
    for pid in Path("/sys/class/kfd/kfd/proc").iterdir():
        try:
            memory = int((pid / f"vram_{guid}").read_text())
        except FileNotFoundError:
            continue
        if memory:
            allocations[pid.name] = memory
    return {"pci": pci, "kfd_vram_by_pid": allocations,
            **{key: int((device / key).read_text()) for key in
               ("gpu_busy_percent", "mem_info_vram_used", "mem_info_vram_total")}}


def save(path, data):
    draft = path.with_suffix(".pending")
    draft.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    draft.replace(path)


def runtime(spec, path, gpu, limitation):
    return DockerRuntime(ROOT / spec["model"], path, device=gpu, image=spec["image"],
                         hf_attention=spec["hf_attention"], prefix_limitation=limitation, timeout=1200)


def check_policy(policy, spec, gpu, limitation):
    for field, value in (("worker_image_id", spec["image_id"]), ("checkpoint_sha256", spec["checkpoint_sha256"]),
                         ("device", gpu), ("prefix_limitation", limitation), ("threshold", 0.01),
                         ("severe_threshold", 0.10)):
        if policy[field] != value:
            raise RuntimeError(f"协议 {field} 与冻结清单不符")
    if policy["public"] == policy["holdout"]:
        raise ValueError("公开和独立语料摘要相同")


def freeze_release(manifest):
    policies = {}
    for gpu, names in manifest["queues"].items():
        for name in names:
            spec = manifest["candidates"][name]
            limitation = verify(spec, manifest)
            with tempfile.TemporaryDirectory(dir=HERE, prefix=".freeze-") as tmp:
                policy = runtime(spec, Path(tmp), gpu, limitation).acceptance_protocol
            check_policy(policy, spec, gpu, limitation)
            if not re.fullmatch("[a-f0-9]{64}", policy.get("worker_source_sha256", "")):
                raise ValueError("协议缺少定版源码摘要")
            policies[name] = policy
    identities = {p["worker_source_sha256"] for p in policies.values()}
    if len(identities) != 1:
        raise ValueError("不同队列观察到的验收源码摘要不一致")
    dest = HERE / "release.json"
    data = dict(worker_source_sha256=identities.pop(), policies=policies, frozen_sha256=file_hash(HERE / "frozen.json"))
    if dest.exists():
        if json.loads(dest.read_bytes()) != data:
            raise ValueError("已有定版记录与当前协议不同")
    else:
        save(dest, data)
    print(dest)


def evaluate(name, gpu, spec, limitation, selected, release):
    if spec["require_reuse"] and not (ROOT / "nanovllm_selector/port/explore/prefix_tv.py").is_file():
        raise RuntimeError("前缀验收模块尚未就绪")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run = HERE / "final_runs" / f"gpu{gpu}-{name}-{stamp}"
    run.mkdir(parents=True)
    rt = runtime(spec, run, gpu, limitation)
    policy = rt.acceptance_protocol
    check_policy(policy, spec, gpu, limitation)
    if policy != release["policies"][name]:
        raise RuntimeError("实际协议与定版记录不符")
    save(run / "protocol.json", policy)
    for scope in selected:
        before = resource_snapshot(gpu)
        if before["kfd_vram_by_pid"] or before["gpu_busy_percent"]:
            raise RuntimeError(f"GPU{gpu} 已有占用 {before}")
        holdout = scope == "holdout"
        started = datetime.now(timezone.utc).isoformat()
        mark = time.monotonic()
        print(f"{started} GPU{gpu} {name} {scope} {run}", flush=True)
        path = ROOT / spec["candidate"]
        if file_hash(path) != spec["candidate_sha256"]:
            raise RuntimeError("候选在运行前发生变化")
        report = rt.evaluate(path, holdout=holdout)
        elapsed = time.monotonic() - mark
        save(run / f"{scope}.json", {"started_utc": started, "elapsed_seconds": elapsed, "gpu_before": before,
                                     "model": spec["model"], "candidate": spec["candidate"], "report": report})
        if report.get("outcome") == "evaluation_error" or "tv_report" not in report:
            raise RuntimeError(f"{name}/{scope} 验收未完成 {report.get('error')}")
        table = report["tv_report"]
        if (report.get("acceptance_protocol") != policy or report.get("holdout") is not holdout
                or report.get("criterion") != policy["criterion"] or table.get("scope") != scope
                or table.get("corpus_sha256") != policy[scope] or table.get("worker_image_id") != spec["image_id"]
                or any(obj.get(k) != spec[k] for obj in (report, table)
                       for k in ("candidate_sha256", "checkpoint_sha256"))):
            raise ValueError(f"{scope} 报告未绑定冻结身份")
        print(f"{name}/{scope} {elapsed:.1f}s {table['outcome']} {table['summary']} "
              f"{str(table.get('error', ''))[:300]}", flush=True)
        if table["outcome"] == "evaluation_error" or len(table["rows"]) != policy["samples"]:
            raise RuntimeError("缺少完整回执，详见已保存的原始报告")
        if name == "glm10" and scope == "public":
            from nanovllm_selector.outputs.tv_acceptance_v1.glm10_release import measure_release
            inputs = run / table["input_manifest"]
            if file_hash(inputs) != table["input_manifest_sha256"] or file_hash(path) != spec["candidate_sha256"]:
                raise RuntimeError("GLM10 回收观测的公开输入或候选身份不符")
            cases = json.loads(inputs.read_bytes())
            observation = measure_release(rt, path, cases[:4], run, resource_snapshot)
            observation.update(candidate_sha256=spec["candidate_sha256"], checkpoint_sha256=spec["checkpoint_sha256"],
                               worker_source_sha256=policy["worker_source_sha256"], input_manifest=inputs.name)
            save(run / "glm10_release.json", observation)
            print("GLM10 连续重建观测", observation.get("checks", observation["observation"].get("error")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "freeze", "run"))
    parser.add_argument("gpu", choices=CARDS, nargs="?")
    parser.add_argument("names", nargs="*")
    parser.add_argument("--scope", choices=("public", "holdout", "both"), default="both")
    args = parser.parse_args()
    manifest = json.loads((HERE / "frozen.json").read_bytes())
    if args.action == "freeze":
        freeze_release(manifest)
        return
    if args.gpu is None:
        parser.error("plan 与 run 需要物理卡号")
    lane = manifest["queues"][args.gpu]
    names = args.names or lane
    if len(set(names)) != len(names) or any(name not in lane for name in names):
        parser.error("候选应属于已分配的队列，且每份只列一次")
    scopes = ("public", "holdout") if args.scope == "both" else (args.scope,)
    lock = None
    release = None
    if args.action == "run":
        release = json.loads((HERE / "release.json").read_bytes())
        if file_hash(HERE / "frozen.json") != release["frozen_sha256"]:
            raise ValueError("定版之后模型清单发生变化")
        lock = (HERE / f"gpu{args.gpu}.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in names:
        spec = manifest["candidates"][name]
        limitation = verify(spec, manifest)
        print(f"GPU{args.gpu} {name} {','.join(scopes)} checkpoint={spec['checkpoint_sha256']} "
              f"candidate={spec['candidate_sha256']} prefix_required={not bool(limitation)}", flush=True)
        if args.action == "run":
            evaluate(name, args.gpu, spec, limitation, scopes, release)


if __name__ == "__main__":
    main()
