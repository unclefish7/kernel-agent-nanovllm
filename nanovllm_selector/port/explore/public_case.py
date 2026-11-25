"""宿主和两个验收进程共用的公开输入格式与内容摘要。"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat


MAX_CASE_BYTES = 64 << 10
MAX_LENGTHS = 6
MAX_TOKENS = 1024


def read_bounded(path, limit):
    # 从同一普通文件描述符检查大小并读取，避免跟随链接或在管道上等待。
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError(f"{path.name} 不是大小在 1 至 {limit} 字节内的普通文件")
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError(f"读取期间 {path.name} 大小发生变化")
        return data


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("公开用例 JSON 含重复字段")
    return fields


@dataclass(frozen=True)
class PublicCase:
    text: str
    lengths: tuple[int, ...]

    @classmethod
    def read(cls, path: Path):
        raw = read_bounded(path, MAX_CASE_BYTES)
        try:
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
        except RecursionError as exc:
            raise ValueError("公开用例 JSON 嵌套过深") from exc
        if not isinstance(data, dict) or data.keys() != {"text", "lengths"}:
            raise ValueError("公开用例必须是含 text 和 lengths 两个字段的 JSON 对象")
        text, lengths = data["text"], data["lengths"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("公开用例 text 必须是非空白字符串")
        text.encode("utf-8")  # 拒绝不能作为 UTF-8 文本交给分词器的代理码点。
        if (not isinstance(lengths, list) or not 1 <= len(lengths) <= MAX_LENGTHS
                or any(type(n) is not int or not 1 <= n <= MAX_TOKENS for n in lengths)
                or any(a >= b for a, b in zip(lengths, lengths[1:]))):
            raise ValueError(f"公开用例 lengths 需要 1 至 {MAX_LENGTHS} 个严格递增的整数，取值 1 至 {MAX_TOKENS}")
        return cls(text, tuple(lengths))

    def to_bytes(self):
        return json.dumps({"text": self.text, "lengths": self.lengths}, ensure_ascii=False,
                          sort_keys=True, separators=(",", ":")).encode("utf-8")

    @property
    def sha256(self):
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def check_reference(self, report):
        if report.get("public_case_sha256") != self.sha256:
            raise ValueError("参照报告的 public_case_sha256 与冻结公开用例不符")
        if report.get("prompt_sha256") != hashlib.sha256(self.text.encode("utf-8")).hexdigest():
            raise ValueError("参照报告的 prompt_sha256 与公开文本不符")
        lengths = report.get("lengths")
        if (not isinstance(lengths, list) or any(type(n) is not int for n in lengths)
                or tuple(lengths) != self.lengths):
            raise ValueError("参照报告的 lengths 与公开请求序列不符")
