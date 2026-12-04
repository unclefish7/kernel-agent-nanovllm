"""对冻结的四条公开请求连续运行 GLM10 前缀 worker，观察重建与回收。"""
import json
import os
from pathlib import Path
import sys


def worker(cases):
    from contextlib import redirect_stdout
    import torch
    from nanovllm_selector.port.explore import prefix_tv

    def sample():
        status = Path("/proc/self/status").read_text().splitlines()
        memory = next(line.split()[1] for line in status if line.startswith("VmRSS:"))
        return dict(rss_kib=int(memory), fd_count=len(os.listdir("/proc/self/fd")),
                    thread_count=len(os.listdir("/proc/self/task")), process_group=torch.distributed.is_initialized(),
                    allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                    gpu_free=torch.cuda.mem_get_info()[0], default_dtype=str(torch.get_default_dtype()),
                    default_device=str(torch.get_default_device()))

    starts = []
    create = prefix_tv._new_engine

    def observe(length):
        starts.append(dict(context_length=length, before=sample()))
        engine = create(length)
        starts[-1]["after_create"] = sample()
        return engine

    os.environ.update(GLOO_SOCKET_IFNAME="lo", NCCL_SOCKET_IFNAME="lo")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    prefix_tv._new_engine = observe
    try:
        with redirect_stdout(sys.stderr), torch.inference_mode():
            reply = prefix_tv.engine(cases)
        return dict(ok=True, ids=[c["id"] for c in cases], creates=starts, after_batch=sample(),
                    engine_reply=reply)
    finally:
        prefix_tv._new_engine = create


def measure_release(rt, candidate, cases, run, resource_snapshot):
    from tempfile import TemporaryDirectory
    from nanovllm_selector.port.explore.runtime import PYTHON, _candidate_bytes, _write_snapshot

    gpu = rt.device
    if gpu != "1" or len(cases) < 4 or any(c["scope"] != "public" for c in cases):
        raise ValueError("需使用 GPU1 及四条冻结的公开输入")
    before = resource_snapshot(gpu)
    if before["kfd_vram_by_pid"] or before["gpu_busy_percent"]:
        raise RuntimeError("GPU1 在补充观测前已被占用")
    with TemporaryDirectory(prefix=".glm10-release-", dir=run) as directory:
        job = Path(directory)
        snapshot = _write_snapshot(job, _candidate_bytes(candidate))
        try:
            reply = rt._invoke(job, [PYTHON, "-B", "/release.py"], request=cases[:4], scratch="/result",
                               mounts=[(snapshot, "/candidate.py"), (Path(__file__).resolve(), "/release.py")])
        except (OSError, RuntimeError, ValueError) as exc:
            reply = {"ok": False, "error": str(exc)}
    after = resource_snapshot(gpu)
    result = dict(host_before=before, host_after=after, observation=reply)
    if reply.get("ok") and reply.get("engine_reply", {}).get("ok"):
        creates = reply["creates"]
        hits = reply["engine_reply"]["hits"]
        result["checks"] = dict(four_actual_zero_hits=all(hits.get(str(c["id"])) == 0 for c in cases[:4]),
                                four_successful_creates=len(creates) == 4 and all("after_create" in r for r in creates),
                                group_released=all(not r["before"]["process_group"] for r in creates)
                                and not reply["after_batch"]["process_group"],
                                host_kfd_clear=not after["kfd_vram_by_pid"],
                                host_vram_at_baseline=after["mem_info_vram_used"] == before["mem_info_vram_used"])
    return result


if __name__ == "__main__":
    print(json.dumps(worker(json.load(sys.stdin)), allow_nan=False))
