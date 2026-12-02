"""从固定的公开 BF16 权重抽取原生纯文本 checkpoint；仅需 Python 标准库。"""
import argparse
import hashlib
import json
from pathlib import Path

REVISION = "90fcdd52d45a200a1b6d446886638af14957117c"
SOURCE_WEIGHT_SHA = "d4e68baa72275b3cf509602542c4d5c56a4a9229a13f396dfb451dc59d2af536"
TEXT_WEIGHT_SHA = "29bb0fae2ceebe6a175719c3e9b686dda3b6e962d49b814a65d23a3a4f1d410a"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(source, dest):
    manifest = json.loads((source / "build-manifest.json").read_bytes())
    for name, entry in manifest["files"].items():
        if digest((source / name).read_bytes()) != entry["sha256"]:
            raise ValueError(f"原始文件与发布清单不符 {name}")
    raw = (source / "model.safetensors").read_bytes()
    if digest(raw) != SOURCE_WEIGHT_SHA:
        raise ValueError("原始权重与固定版本不符")
    start = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:start])
    out = {"__metadata__": header["__metadata__"]}
    data = bytearray()
    omitted = 0
    for key, tensor in sorted(header.items(), key=lambda kv: kv[1].get("data_offsets", [0])[0]):
        if key == "__metadata__":
            continue
        if key.startswith("model.visual."):
            omitted += 1
            continue
        if key.startswith("model.language_model."):
            new_key = "model." + key.removeprefix("model.language_model.")
        elif key == "lm_head.weight":
            new_key = key
        else:
            raise ValueError(f"未识别的权重 {key}")
        a, b = tensor["data_offsets"]
        offset = len(data)
        data.extend(raw[start+a:start+b])
        out[new_key] = dict(tensor, data_offsets=[offset, len(data)])
    buf = json.dumps(out, separators=(",", ":")).encode()
    buf += b" " * (-len(buf) % 8)
    weights = len(buf).to_bytes(8, "little") + buf + data
    if digest(weights) != TEXT_WEIGHT_SHA or len(out)-1 != 152 or omitted != 21:
        raise ValueError("导出权重散列或张量数不符")
    cfg = json.loads((source / "config.json").read_bytes())
    text = dict(cfg["text_config"], architectures=["Qwen4ExpForCausalLM"],
                transformers_version=cfg["transformers_version"])
    files = {"model.safetensors": weights, "config.json": (json.dumps(text, indent=2)+"\n").encode()}
    for name in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE"):
        files[name] = (source / name).read_bytes()
    dest.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = dest / name
        if path.exists():
            if path.read_bytes() != content:
                raise FileExistsError(f"同名文件内容不同 {path}")
        else:
            path.write_bytes(content)
    print(json.dumps({name: digest(content) for name, content in files.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    extract(args.source, args.dest)
