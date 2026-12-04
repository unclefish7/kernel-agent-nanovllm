"""TV 验收的宿主语料和可信 worker 共用的词元生成规则。

每套语料各含 40 条中英文提示和 60 段 Python 3.12 标准库代码。代码条目
记录模块、源文件 SHA-256 和起始行；许可见 outputs/tv_panel_100/PYTHON-LICENSE.txt。
宿主按需解压一套语料，worker 只需本模块和宿主选定的提示。
"""

import gzip
import hashlib
import json
from pathlib import Path
import struct


_DIGESTS = {
    "public": "90173553c041f638e5df430ee167da4f1a586856e63387a4f6837832abcd32d8",
    "holdout": "42ad6370d2e360e14df5dbc2e3c5d05becb0aab47bbf4f36e0366484788c2897",
}
_STEPS = 16
_PREFIX_LENGTH = 256


def corpus_digest(scope: str) -> str:
    """返回该套冻结语料解压后 UTF-8 JSONL 的 SHA-256。"""
    if scope not in _DIGESTS:
        raise ValueError("scope 必须为 public 或 holdout")
    return _DIGESTS[scope]


def load_cases(scope: str) -> list[dict]:
    """宿主校验并载入 100 条原文，按 id 排序，每次返回独立副本。"""
    expected = corpus_digest(scope)
    path = Path(__file__).with_name(f"tv_{scope}.jsonl.gz")
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{scope} 的冻结语料摘要不符")
    return [json.loads(line) for line in data.splitlines()]


def _tokens(scope, case_id, role, length, vocab):
    seed = f"tv-cases-v1/{scope}/{case_id}/{role}".encode("ascii")
    raw = hashlib.shake_256(seed).digest(8 * length)
    ids = [word % vocab for (word,) in struct.iter_unpack(">Q", raw)]
    # 末八位词元的奇偶编码 0..199，使二元词表也有 200 个不相交的样本。
    tag = case_id + (100 if scope == "holdout" else 0)
    for bit in range(8):
        parity = (tag >> bit) & 1
        pos = -1 - bit
        if ids[pos] % 2 != parity:
            ids[pos] = ids[pos] - 1 if ids[pos] else 1
    return ids


def make_case(scope: str, id: int, input_ids, vocab: int, context_limit: int) -> dict:
    """冻结基础输入 Y、16 步续写、共享页 P 和请求 A 的后缀 X。

    分词方先对原文应用语料的 limit。本函数只为基础路径保留 16 个位置，
    再独立判断 P+X 与 P+Y 加续写能否容纳。前缀不可用时仍返回完整样本。
    """
    corpus_digest(scope)  # 仅检查 scope，本路径也可在无语料文件的 worker 使用。
    if type(id) is not int or not 0 <= id < 100:
        raise ValueError("用例 id 必须是 0 至 99 的整数")
    if type(vocab) is not int or vocab < 2:
        raise ValueError("词表至少需要两个词元以构造分叉")
    if type(context_limit) is not int or context_limit < _STEPS + 2:
        raise ValueError("上下文不足以容纳可分段的基础输入及 16 步续写")
    ids = list(input_ids[:context_limit - _STEPS])
    if len(ids) < 2 or any(type(t) is not int or not 0 <= t < vocab for t in ids):
        raise ValueError("基础输入至少需要两个有效的词元")

    forced = _tokens(scope, id, "forced", _STEPS, vocab)
    prefix = _tokens(scope, id, "prefix", _PREFIX_LENGTH, vocab)
    source = _tokens(scope, id, "source_suffix", _STEPS, vocab)
    if source[0] == ids[0]:
        source[0] = (source[0] + 1) % vocab
    required = len(prefix) + max(len(source), len(ids) + len(forced))
    return dict(scope=scope, id=id, input_ids=ids, context_limit=context_limit,
                forced_ids=forced, prefix_ids=prefix, source_suffix_ids=source,
                prefix_available=required <= context_limit)
