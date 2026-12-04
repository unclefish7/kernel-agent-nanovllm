"""将完整词表文件与实际生产方、输入和路径绑定，在宿主评分前复核交接。"""

import hashlib
import json
from pathlib import Path


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _metadata(identity, case, paths):
    return {**identity, "case_sha256": digest(case), "paths": ",".join(sorted(paths))}


def _file_hash(stream):
    hasher = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        hasher.update(chunk)
    return hasher.hexdigest()


class Capture:
    def __init__(self, directory, identity):
        self.directory = directory
        self.identity = identity
        self.receipts = {}

    def save(self, case, scores):
        from safetensors.torch import save_file

        key = str(case["id"])
        if type(case["id"]) is not int or not 0 <= case["id"] < 100 or key in self.receipts:
            raise ValueError("重复或错误的 logits 样本编号")
        path = self.directory / f"{key}.safetensors"
        save_file(scores, path, metadata=_metadata(self.identity, case, scores))
        with path.open("rb") as stream:
            self.receipts[key] = _file_hash(stream)


def run_producer(phase, cases, run):
    from .judge import checkpoint_sha256

    identity = dict(phase=phase, checkpoint_sha256=checkpoint_sha256(Path("/model")))
    if phase.endswith("_engine"):
        identity["candidate_sha256"] = hashlib.sha256(Path("/candidate.py").read_bytes()).hexdigest()
    capture = Capture(Path("/result"), identity)
    result = run(cases, save_scores=capture.save)
    return {**result, "receipts": capture.receipts}


def verify(directory, plan, receipts, identity):
    """仅读文件头与散列；宿主不反序列化候选张量。"""
    expected_ids = {str(case["id"]) for case, paths in plan if paths}
    if (set(receipts) != expected_ids
            or {path.name for path in directory.iterdir()} != {f"{i}.safetensors" for i in expected_ids}):
        raise ValueError("logits 交接文件与该批实际完成的样本不符")
    for case, paths in plan:
        if not paths:
            continue
        key = str(case["id"])
        path = directory / f"{key}.safetensors"
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 1 <= size <= 65536:
                raise ValueError("logits 文件头长度无效")
            header = json.loads(stream.read(size))
            if (header.pop("__metadata__", None) != _metadata(identity, case, paths)
                    or set(header) != set(paths)):
                raise ValueError(f"样本 {key} 的生产方、输入或路径绑定不符")
            stream.seek(0)
            if _file_hash(stream) != receipts[key]:
                raise ValueError(f"样本 {key} 的 logits 内容与采集回执不符")
