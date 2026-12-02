"""冻结 100 条输入。长输入来自宿主 Python 标准库，文件摘要用于复现。"""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STDLIB = Path("/usr/lib/python3.12")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    prompts = []
    for i, text in enumerate((HERE / "short_prompts.txt").read_text().splitlines()):
        prompts.append(dict(id=i, source="original", text=text, limit=512))
    assert len(prompts) == 40
    sources = sorted((p for p in STDLIB.glob("[a-z]*.py") if p.stat().st_size >= 8192),
                     key=lambda p: digest(("tv-panel-v1:" + p.name).encode()))
    for i, path in enumerate(sources[:60]):
        raw = path.read_bytes()
        source = raw.decode()
        nodes = [n for n in ast.parse(source).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        start = nodes[0].lineno - 1 if nodes else 0
        text = "\n".join(source.splitlines()[start:])[:4800]
        prompts.append(dict(id=i + 40, source=path.name, source_sha256=digest(raw), line=start + 1,
                            limit=(31, 63, 64, 65, 96, 127, 128, 255, 257, 384)[i % 10], text=text))
    assert len({p["text"] for p in prompts}) == 100
    rules = dict(theta=0.01, required_prompts=99, total_prompts=100, decode_steps=16,
                 chunk="min(64, ceil(length / 2))", other_thresholds=[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03],
                 continuation="first 16 native reference greedy tokens, EOS stopping disabled")
    manifest = [{**{k:v for k,v in p.items() if k != "text"}, "text_sha256":digest(p["text"].encode())} for p in prompts]
    spec = dict(rules=rules, prompts=manifest)
    if (HERE/"protocol.json").exists() and json.loads((HERE/"protocol.json").read_text()) != spec:
        raise ValueError("冻结用例与原始清单不同")
    write(HERE/"protocol.json", spec)
    write(HERE/"panel.local.json", prompts)


if __name__ == "__main__":
    main()
