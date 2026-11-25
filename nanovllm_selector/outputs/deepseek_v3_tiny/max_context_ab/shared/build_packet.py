"""从指定的本地原始记录重建固定消息。使用 /usr/bin/python3 -B，本地 Docker 镜像按 ID 读取。"""

import argparse
import ast
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
OUTPUT = ROOT / "nanovllm_selector/outputs/deepseek_v3_tiny"
MODEL = ROOT / "tmp/models/deepseek-v3-tiny-katuni4ka"
ENGINE = ROOT / "nano-vllm"
PORT = ROOT / "nanovllm_selector/port"
SPEC = ROOT / "contracts/nanovllm/spec.yaml"
TEMPLATE = ENGINE / "nanovllm/models/qwen3.py"
PROJECT_REV = "4ca39e896016926b2eae58825d3a2a60c172d411"
ENGINE_REV = "ba57abd1ecfc2acbbc43f04db667fad6f12a2149"
IMAGE = "sha256:ce081f15b24b286c742cdd49eebd786419c30f2d64dc1a9bfad34a6f6582e0c4"
RUN = "hf-2786890cb1a74541abb2038f40c3e159"
ARCHIVE_SHA = "b469a2cac10142a58cfe766d6486e0cf2c8d81b1f893e36fa2786a0d9c10822b"
CHECKPOINT = {
    "config.json": "72740d4c8910cf6ff2d30a9c5bc1ab75605278f17fb08e5119ecb37979ccc37c",
    "generation_config.json": "75b60ff86f7c60bf17d6d8d789f17dbd367fbcfe0036ad1f1b00603eb70615a4",
    "model.safetensors": "cfbdbe3b14fae3948138aae5b254c9981826f84bd4069e5d688d8079ce437fc3",
}

HF = "transformers.models.deepseek_v3."
MODELING = HF + "modeling_deepseek_v3"
CONFIG = HF + "configuration_deepseek_v3"
ROPE = "transformers.modeling_rope_utils"
SDPA = "transformers.integrations.sdpa_attention"
MASK = "transformers.masking_utils"
CACHE = "transformers.cache_utils"
LAYERS = "nanovllm.layers."
RUNNER = "nanovllm.engine.model_runner"
CONTEXT = "nanovllm.utils.context"
LOADER = "nanovllm.utils.loader"
REGISTRY = "nanovllm.models"
HF_FILES = {
    MODELING: "6ccc6379a1d931746ec156e67dd2a78a8c102a9c12af12e968028a03f8a00689",
    CONFIG: "54472b0090ce5019f83663c3a805c3678ee00911868d939a2ac18bd2a487e711",
    ROPE: "55cc0c8cb76f592ab178b4662adcbdf4ad5012bb0b4249c0a96603141f18e9ac",
    SDPA: "dc5abe49a98dec3b9026739dfbf2e9a8f3e5272b2916b3c2d404727ac931a013",
    MASK: "7a963feed8173b8265298dd24350c166222ce6b4719442fce48ab414d0478a6a",
    CACHE: "f4e11caf14c75bdefa5e3003b93ef0e8b97fb6103375705ad944b0b344d7da8a",
}
# 顺序也是消息内源码的顺序。跨模块只合并同文件中连续的原文行。
MODULES = (
    CONFIG, MODELING, ROPE, SDPA, MASK, CACHE, REGISTRY, CONTEXT, RUNNER, LAYERS + "attention",
    LOADER, LAYERS + "embed_head", LAYERS + "linear", LAYERS + "layernorm", LAYERS + "activation",
    LAYERS + "rotary_embedding", LAYERS + "request_state", "nanovllm.utils.compilation",
)
LOG_A = "active_20261125/tools.jsonl"
LOG_B = "active_verified/tools.jsonl"
LOG_C = "codex_explore/tool.jsonl"
RUN_LINE = 43
LOG_ROWS = {
    LOG_A: {
        3: MODELING, 4: MODELING, 5: MODELING, 6: CONFIG, 8: CONFIG,
        12: LAYERS + "attention", 13: LAYERS + "attention", 14: RUNNER, 15: RUNNER,
        18: LAYERS + "linear", 19: LAYERS + "layernorm", 20: LAYERS + "linear",
        21: LAYERS + "embed_head", 22: LAYERS + "rotary_embedding", 23: CONTEXT,
        24: LAYERS + "request_state", 25: "nanovllm.utils.compilation",
    },
    LOG_B: {32: LAYERS + "activation", 36: ROPE + "._compute_yarn_parameters",
            37: ROPE + "._compute_yarn_parameters", RUN_LINE: RUN},
    LOG_C: {12: SDPA + ".sdpa_attention_forward", 13: LOADER + ".load_model"},
}
# 各日志仅锁定白名单行（升序、含原始换行）；后续追加其他行不影响复现。
LOG_HASHES = {
    LOG_A: "a2b42cb55fa90b884e9d2101cf59cb585a289e94098361179dae3622af99c13e",
    LOG_B: "6566c5ea7a94d15bb00436c7bab6d848c8c46556591379bd0c706513b7591567",
    LOG_C: "fd891241fe04694de81f8d619da7f6061e8e71cef929efd292a06103ab53f33b",
}
CPU_READS = (
    (SDPA, 47), (LOADER, 34),
    (ROPE + ".dynamic_rope_update", 60), (ROPE + ".ROPE_INIT_FUNCTIONS", 8),
    (MASK + "._ignore_causal_mask_sdpa", 44), (MASK + ".sdpa_mask_recent_torch", 130),
    (MASK + ".sdpa_mask", 1), (MASK + ".create_causal_mask", 92),
    (CACHE + ".DynamicLayer", 81), (CACHE + ".Cache.update", 40),
    (REGISTRY + ".resolve_model_class", 20), (REGISTRY + ".check_model_contract", 26),
)
# 因果语言模型的可执行定义；跳过文档对话示例、分类头与进程间通信。
EXCERPTS = {MODELING: [(1, 632), (650, 676)], CONFIG: [(1, 26), (133, 250)],
            RUNNER: [(1, 70), (141, 281), (287, 318)]}
ATTN = "model.layers.1.self_attn"
MLP0, MLP1 = "model.layers.0.mlp", "model.layers.1.mlp"
KV = "kwargs.past_key_values.layers.1."
PORTS = {
    MLP0: ("input.args.0", "output"),
    ATTN: ("input.kwargs.hidden_states", "input.kwargs.attention_mask", "input.kwargs.position_ids",
           "input.kwargs.cache_position", "input.kwargs.position_embeddings.0",
           "input.kwargs.position_embeddings.1", "input." + KV + "keys", "input." + KV + "values",
           "output.0", "post_input." + KV + "keys", "post_input." + KV + "values"),
    MLP1: ("input.args.0", "output"),
}
RUN_FIELDS = ("target", "model_class", "model_type", "dtype", "parameter_dtypes", "device",
              "device_backend", "device_name", "attn_implementation", "torch_version",
              "transformers_version", "seed", "watch", "prompt_ids", "decode_ids", "checkpoint_files")
SELECTION = ("同一原生运行同时记录第 0 层稠密 MLP、第 1 层注意力和 MoE。三步采用相同模块、"
             "调用号 0 和相同端口。普通张量按行优先顺序取前四项；层 1 的 K/V 取第一个头"
             "最后一个已存位置的前四项，均以实际元素数为限。offset 以展平后的元素计。")

SYSTEM = ("你负责在单卡 nano-vLLM 中完成模型移植。本次只有消息内的固定材料，没有额外工具。"
          "请直接回复完整 Python 文件的源码，省略 Markdown 围栏、说明和命令。")
TASK = ("为下列 checkpoint 编写一个可直接加载的完整 nano-vLLM 模型 .py。按配置声明的架构名定义入口类，"
        "实现从输入词元到最终隐藏状态的完整前向，以及 compute_logits。遵循给定引擎规约，"
        "支持拼批预填充、已有前缀和逐词解码，保持原生模型的运算顺序、数值类型和状态更新。"
        "模型特有计算须在该文件或给出的引擎组件中执行。可以使用 PyTorch 和 Transformers 的"
        "通用配置、激活及位置编码初始化工具。禁止调用 HF 原模型或其模型专用实现。"
        "仅使用本消息中的材料，直接给出完整 Python 源码。")


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(value, indent=None):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=indent,
                      separators=(",", ":") if indent is None else None)


def readable_json(value, depth=0):
    compact = dump(value)
    if len(compact) <= 512 or not isinstance(value, (list, dict)):
        return compact
    pad = "  " * (depth + 1)
    if isinstance(value, dict):
        start, end = "{", "}"
        rows = [dump(k) + ": " + readable_json(v, depth + 1) for k, v in value.items()]
    else:
        start, end = "[", "]"
        rows = [readable_json(v, depth + 1) for v in value]
    return start + "\n" + pad + (",\n" + pad).join(rows) + "\n" + "  " * depth + end


def rel(path):
    return str(path.relative_to(ROOT))


@lru_cache(maxsize=None)
def git_bytes(path):
    repo, revision = (ENGINE, ENGINE_REV) if path.is_relative_to(ENGINE) else (ROOT, PROJECT_REV)
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path.relative_to(repo)}"])


def tracked(path):
    return {"path": rel(path), "sha256": sha(git_bytes(path))}


def initial_sections():
    sys.path.insert(0, str(ROOT))
    path = PORT / "explore/session.py"
    raw = git_bytes(path)
    fn = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == "initial_messages")
    entry = {**tracked(path), "lines": [fn.lineno, fn.end_lineno],
             "function_sha256": sha(b"".join(raw.splitlines(keepends=True)[fn.lineno - 1:fn.end_lineno]))}
    scope = {"__package__": "nanovllm_selector.port.explore", "__file__": str(path),
             "json": json, "Path": Path, "hashlib": hashlib}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)

    index = ROOT / "kernels/index.md"
    blank = {index, PORT / "exact_reference.md"}

    def selected_text(path, *args, **kwargs):
        if path in blank:
            return ""
        ensure(path in (SPEC, TEMPLATE), "initial_messages 读取了白名单外的材料")
        return git_bytes(path).decode()

    sections = [
        ("本地 checkpoint 配置", MODEL / "config.json",
         json.dumps(json.loads((MODEL / "config.json").read_bytes()), ensure_ascii=False)),
        ("引擎规约", SPEC, git_bytes(SPEC).decode()),
        ("已注册模型的接口示例", TEMPLATE, git_bytes(TEMPLATE).decode()),
    ]
    with patch.object(Path, "read_text", selected_text):
        original = scope["initial_messages"](MODEL, SPEC, index, TEMPLATE)[1]["content"]
    included, inputs = [], []
    for label, path, body in sections:
        marked = label + "\n" + body
        ensure(original.count(marked) == 1, f"initial_messages 段落不唯一或不匹配 {label}")
        start = original.index(marked)
        included.append(original[start:start + len(marked)])
        origin = tracked(path) if path != MODEL / "config.json" else {"path": rel(path), "sha256": CHECKPOINT[path.name]}
        inputs.append({**origin, "section": label, "section_sha256": sha(included[-1].encode())})
    return included, {"function": "initial_messages", **entry, "sections": inputs}


def historical_pages():
    pages, logs = [], {}
    run = None
    for name, selected in LOG_ROWS.items():
        path = OUTPUT / name
        with path.open("rb") as stream:
            rows = {}
            for n, raw in enumerate(stream, 1):
                if n in selected:
                    rows[n] = raw
                if n == max(selected):
                    break
        ensure(set(rows) == set(selected) and sha(b"".join(rows.values())) == LOG_HASHES[name],
               f"日志白名单行摘要不同 {name}")
        logs[name] = {"path": rel(path), "lines": list(rows), "selected_lines_sha256": LOG_HASHES[name]}
        for n, raw in rows.items():
            event = json.loads(raw)
            origin = {"log": name, "line": n, "line_sha256": sha(raw)}
            if name == LOG_B and n == RUN_LINE:
                ensure(event["tool"] == "run_model", "原生运行日志类型错误")
                run = (origin, event["arguments"], event["result"])
                continue
            ensure(event["tool"] == "read_code", "源码行的工具名错误")
            pages.append((selected[n], event["arguments"], event["result"], origin))
    return pages, logs, run


def module_for(ref):
    return next(module for module in MODULES if ref == module or ref.startswith(module + "."))


def source_path(module):
    suffix = "/__init__.py" if module == REGISTRY else ".py"
    return module.replace(".", "/") + suffix


# 仅运行项目 worker 的 read_code 分派。历史页在同一镜像中按原文件字节复核；
# 从镜像中补入消息的源码，全都取自分派返回的 source 字段。
CPU_PROGRAM = """
import hashlib, json, sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
sys.path[:0] = ["/workspace", "/workspace/nano-vllm"]
job = json.load(sys.stdin)
for blob in job["sources"]:
    path = Path("/workspace") / blob["path"]
    data = blob["text"].encode()
    assert hashlib.sha256(data).hexdigest() == blob["sha256"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
from nanovllm_selector.port.explore.worker import dispatch
assert version("transformers") == "4.57.3"
base = Path(find_spec("transformers").origin).parent.parent
for check in job["files"]:
    data = (base / check["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == check["sha256"]
    lines = data.splitlines(keepends=True)
    for first, last, digest in check["windows"]:
        assert hashlib.sha256(b"".join(lines[first-1:last])).hexdigest() == digest
fields = ("ok", "target", "ref", "view", "source_name", "module", "file", "sha256",
          "source", "start_line", "end_line", "line", "offset", "provenance", "resolution")
results = []
for args in job["reads"]:
    result = dispatch(Path("/model"), Path("/runs"), {"tool":"read_code", "arguments":args})
    if result.get("ok") is not True:
        raise ValueError(result.get("error"))
    results.append({k: result[k] for k in fields})
print(json.dumps(results, ensure_ascii=False, allow_nan=False))
"""


def cpu_pages(history):
    reads = [{"target": "hf" if ref.startswith("transformers.") else "engine", "view": "source",
              "ref": ref, "limit": limit} for ref, limit in CPU_READS]
    files = {module: {"path": source_path(module), "sha256": digest, "windows": []}
             for module, digest in HF_FILES.items()}
    for ref, _, result, _ in history:
        module = module_for(ref)
        if module in files:
            files[module]["windows"].append([result["start_line"], result["end_line"], sha(result["source"].encode())])
    files_to_stage = [PORT / "explore/source.py", PORT / "explore/worker.py",
                      ENGINE / source_path(LOADER), ENGINE / source_path(REGISTRY)]
    dependencies = [tracked(path) for path in files_to_stage]
    snapshots = [{**tracked(path), "text": git_bytes(path).decode()} for path in files_to_stage]
    cmd = ["docker", "--host=unix:///var/run/docker.sock", "--config", str(HERE),
           "run", "--rm", "--pull=never", "--runtime=runc", "-i", "--network=none", "--read-only",
           "--ipc=private", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--no-healthcheck",
           "--log-driver=none", "--user=65534:65534", "--pids-limit=128", "--cpus=2", "--memory=3g",
           "--tmpfs=/tmp:rw,noexec,nosuid,nodev,mode=1777,size=128m", "--env=HF_HUB_OFFLINE=1",
           "--env=HF_HUB_DISABLE_TELEMETRY=1", "--env=HF_HOME=/tmp/hf", "--env=XDG_CACHE_HOME=/tmp/cache",
           "--env=OMP_NUM_THREADS=1",
           "--tmpfs=/workspace:rw,noexec,nosuid,nodev,mode=0700,uid=65534,gid=65534,size=1m"]
    cmd += ["--entrypoint=/opt/pytorch-venv/bin/python", IMAGE, "-IB", "-c", CPU_PROGRAM]
    request = {"reads": reads, "files": list(files.values()), "sources": snapshots}
    reply = subprocess.check_output(cmd, input=dump(request).encode(),
                                    timeout=120)
    results = json.loads(reply)
    ensure(len(reads) == len(results), "CPU 返回的页数错误")
    pages = [(a["ref"], a, r, {"device": "cpu", "image": IMAGE}) for a, r in zip(reads, results)]
    return pages, dependencies


def render_sources(pages):
    lines = {mod: {} for mod in MODULES}
    manifest = {}
    for ref, args, result, origin in pages:
        mod = module_for(ref)
        target = "hf" if mod in HF_FILES else "engine"
        path = source_path(mod)
        remote = ("/opt/pytorch-venv/lib/python3.12/site-packages/" if target == "hf"
                  else "/workspace/nano-vllm/") + path
        ensure(set(args) <= {"target", "view", "ref", "limit", "offset"} and
               (args["target"], args["view"], args["ref"]) == (target, "source", ref), f"请求不在白名单 {ref}")
        ensure(result["ok"] is True and result["provenance"] in ("installed_source", "checkout_source") and
               (result["target"], result["view"], result["ref"], result["source_name"], result["module"],
                result["file"]) == (target, "source", ref, ref, mod, remote), f"源码来源不符 {ref}")
        if mod not in manifest:
            expected = HF_FILES[mod] if target == "hf" else tracked(ENGINE / path)["sha256"]
            manifest[mod] = {"target": target, "file": remote, "file_sha256": expected, "pages": [], "excerpts": []}
        ensure(result["sha256"] == manifest[mod]["file_sha256"], f"源文件摘要不符 {mod}")
        text = result["source"]
        first, last = result["start_line"], result["end_line"]
        parts = text.splitlines(keepends=True)
        ensure(first == result["line"] + args.get("offset", 0) and len(parts) == last - first + 1 and parts,
               f"页边界不符 {ref}")
        if target == "engine":
            current = git_bytes(ENGINE / path).splitlines(keepends=True)
            ensure(b"".join(current[first - 1:last]) == text.encode(), f"引擎原文不符 {ref}")
        for n, line in enumerate(parts, first):
            ensure(n not in lines[mod], f"源码页重叠 {mod} 第 {n} 行")
            lines[mod][n] = line
        manifest[mod]["pages"].append({**origin, "arguments": args, "provenance": result["provenance"],
                                       "resolution": result.get("resolution"), "returned_lines": [first, last],
                                       "returned_source_sha256": sha(text.encode())})
    blocks = []
    for mod, all_lines in lines.items():
        ensure(all_lines, f"缺少源码 {mod}")
        spans = EXCERPTS.get(mod)
        if spans is None:
            ordered = sorted(all_lines)
            spans = []
            for _, group in groupby(enumerate(ordered), key=lambda pair: pair[1] - pair[0]):
                group_lines = [n for _, n in group]
                spans.append((group_lines[0], group_lines[-1]))
        for first, last in spans:
            code = "".join(all_lines[n] for n in range(first, last + 1))
            blocks.append(f"### {mod} · 第 {first}–{last} 行\n\n```python\n{code}```")
            manifest[mod]["excerpts"].append({"lines": [first, last], "sha256": sha(code.encode())})
    return blocks, {mod: manifest[mod] for mod in MODULES}


def tensor_window(directory, idx, item):
    name = f"tensor-{idx:05}.safetensors"
    ensure(item["file"] == name and "encoding" not in item, "张量文件标识错误")
    raw = (directory / name).read_bytes()
    ensure(len(raw) == item["size"] and sha(raw) == item["sha256"], f"张量摘要不符 {name}")
    length, = struct.unpack_from("<Q", raw)
    header = json.loads(raw[8:8 + length])
    ensure(set(header) == {"value"}, f"张量头含多余字段 {name}")
    dtype, fmt = {"torch.float32": ("F32", "f"), "torch.int64": ("I64", "q")}[item["dtype"]]
    shape = item["shape"]
    width = struct.calcsize("<" + fmt)
    nbytes = math.prod(shape) * width
    ensure(header["value"] == {"dtype": dtype, "shape": shape, "data_offsets": [0, nbytes]} and
           len(raw) == 8 + length + nbytes and item["nbytes"] == nbytes, f"张量形状或类型不符 {name}")
    offset, count = 0, min(4, math.prod(shape))
    if KV in item["port"]:
        ensure(len(shape) == 4 and shape[0] == 1, f"缓存布局不符 {name}")
        offset, count = (shape[2] - 1) * shape[3], min(4, shape[3])
    values = struct.unpack_from("<" + fmt * count, raw, 8 + length + offset * width)
    return {"shape": shape, "dtype": item["dtype"], "offset": offset, "values": list(values)}


def native_run(log):
    origin, args, reply = log
    directory = OUTPUT / "active_verified/runs" / RUN
    raw = (directory / "manifest.json").read_bytes()
    ensure(sha(raw) == ARCHIVE_SHA == (directory / ".complete").read_text(), "运行归档摘要不符")
    archive = json.loads(raw)
    p = archive["provenance"]
    ensure(archive["format"] == "nanovllm-explore-v1" and archive["run_id"] == reply["run_id"] == RUN and
           reply["steps"] == 3 and p["target"] == "hf" and p["probe_sha256"] is None and
           p["model_class"] == MODELING + ".DeepseekV3ForCausalLM" and p["transformers_version"] == "4.57.3" and
           p["checkpoint_files"] == CHECKPOINT, "原生运行身份不符")
    ensure(args == {"target": "hf", "prompt_ids": [5, 7, 11], "decode_ids": [13, 17],
                    "watch": [MLP1, ATTN, MLP0]} and all(p[k] == v for k, v in args.items()) and
           all(p[k] == reply["provenance"][k] for k in RUN_FIELDS), "运行实参或环境不符")
    for item in archive["items"]:
        ensure(item["module"] in PORTS and item["step"] in (0, 1, 2), "运行端口越出原生模块范围")
    key = lambda i: (i["step"], i["module"], i["call"], i["port"])
    items = {key(i): (idx, i) for idx, i in enumerate(archive["items"])}
    ensure(len(items) == len(archive["items"]), "重复端口")
    samples, steps = [], []
    for step, ids in enumerate([p["prompt_ids"], *([token] for token in p["decode_ids"])]):
        observations = []
        for module, ports in PORTS.items():
            for port in ports:
                idx, item = items[(step, module, 0, port)]
                selector = {"step": step, "module": module, "call": 0, "port": port}
                record = {"module": module, "call": 0, "port": port}
                pointer = {**selector, "item_index": idx}
                if item["kind"] == "tensor":
                    record.update(tensor_window(directory, idx, item))
                    pointer.update(file=item["file"], sha256=item["sha256"])
                else:
                    ensure(item["kind"] == "scalar" and item["type"] == "builtins.NoneType" and
                           item["value"] is None, "非预期标量")
                    record.update(type=item["type"], value=item["value"])
                samples.append(pointer)
                observations.append(record)
        steps.append({"step": step, "phase": "prefill" if step == 0 else "decode",
                      "input_ids": ids, "observations": observations})
    facts = {k: p[k] for k in RUN_FIELDS}
    evidence = {"run_id": RUN, **facts, "steps": steps}
    trace = {"run_id": RUN, "directory": rel(directory), "archive": "manifest.json", "archive_sha256": ARCHIVE_SHA,
             "completion_marker": ".complete", "request": origin, "provenance": facts, "selection": SELECTION,
             "samples": samples}
    return "## HF 原生运行记录\n\n" + SELECTION + "\n\n```json\n" + readable_json(evidence) + "\n```", trace


def build():
    for filename, digest in CHECKPOINT.items():
        ensure(sha((MODEL / filename).read_bytes()) == digest, f"checkpoint 摘要不同 {filename}")
    initial, entry = initial_sections()
    history, logs, run = historical_pages()
    extra, cpu_inputs = cpu_pages(history)
    sources, listing = render_sources([*history, *extra])
    sample, trace = native_run(run)
    user = "\n\n".join([TASK, *initial, "## HF 和 nano-vLLM 源码", *sources, sample])
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    packet = (dump(messages, 2) + "\n").encode()
    ensure(len(packet) < 220_000, "消息超过 220 KB")
    forbidden = (r"reasoning_content|assistant_content|<\s*/?\s*think\b|@probe|probe_derived|"
                 r"hf_reliable|exact_reference\.md|已有模型上的严格数值经验|attempt_\d+|holdout|"
                 r"sk-(?:proj-)?[a-zA-Z0-9_-]{16,}|hf_[a-zA-Z0-9]{20,}|gh[pousr]_[a-zA-Z0-9]{20,}|"
                 r"-----BEGIN [^-]*PRIVATE KEY-----|(?:OPENAI|DEEPSEEK)_API_KEY")
    ensure(not re.search(forbidden, SYSTEM + "\n" + user, re.I), "消息含白名单外的标记")
    script = Path(__file__).resolve()
    manifest = {
        "format": "nano-vllm-fixed-messages-v1",
        "packet": {"file": "packet.json", "sha256": sha(packet), "bytes": len(packet), "roles": ["system", "user"],
                   "tools": [], "serialization": "UTF-8，LF，顶层为 messages 数组"},
        "distribution": "两个空白会话只接收 packet.json 的 messages 数组。清单和生成脚本供实验组织者复核。",
        "whitelist": {"initial_messages": entry, "read_code": listing, "historical_jsonl": logs,
                      "native_run": trace},
        "reproduction": {"project_commit": PROJECT_REV, "engine_commit": ENGINE_REV, "checkpoint": rel(MODEL),
                         "cpu_image": IMAGE, "cpu_read_code_git_inputs": cpu_inputs, "generator": script.name,
                         "generator_sha256": sha(script.read_bytes()),
                         "check_from_repo_root": "/usr/bin/python3 -B " + rel(script) + " --check"},
    }
    encoded = (readable_json(manifest) + "\n").encode()
    total = len(packet) + len(encoded) + script.stat().st_size
    ensure(total < 220_000, f"三个交付文件合计 {total} 字节，超过 220 KB")
    return {"packet.json": packet, "manifest.json": encoded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="在内存重建并逐字节核验现有两个 JSON")
    args = parser.parse_args()
    outputs = build()
    for name, data in outputs.items():
        path = HERE / name
        if args.check or path.exists():
            ensure(path.read_bytes() == data, f"文件字节不符 {name}")
    for name, data in outputs.items():
        path = HERE / name
        if not args.check and not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        print(f"{sha(data)}  {name}  {len(data)} B")


if __name__ == "__main__":
    main()
