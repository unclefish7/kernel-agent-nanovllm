"""隔离容器内的模型探查入口。每个进程处理一个 JSON 请求。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from pathlib import Path

from .public_case import PublicCase


def checkpoint_files(model_dir):
    """记录本次实际选用的本地配置和 safetensors 权重，可复核分片来源。"""
    from .evidence import json_data

    root = model_dir.resolve(strict=True)

    def local(filename):
        if not isinstance(filename, str) or Path(filename).name != filename or "\\" in filename:
            raise ValueError("checkpoint 中存在无效的本地文件引用")
        path = (root / filename).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("checkpoint 文件超出模型目录")
        return path

    names = ["config.json"]
    if (root / "model.safetensors").is_file():
        names.append("model.safetensors")
    else:
        index_name = "model.safetensors.index.json"
        index = local(index_name)
        if index.stat().st_size > 64 << 20:
            raise ValueError("权重索引过大")
        weight_map = json_data(index.read_bytes()).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("缺少本地 safetensors 权重")
        shards = set(weight_map.values())
        if len(shards) > 1024 or any(not isinstance(s, str) or not s.endswith(".safetensors") for s in shards):
            raise ValueError("无效的 safetensors 分片索引")
        names.extend([index_name, *sorted(shards)])
    if (root / "generation_config.json").is_file():
        names.append("generation_config.json")
    result = {}
    for filename in names:
        digest = hashlib.sha256()
        with local(filename).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        result[filename] = digest.hexdigest()
    return result


def direct_state(module):
    import torch

    from .evidence import segment

    for key, value in module.named_buffers(recurse=False):
        yield "buffers." + segment(key), value
    for key, value in vars(module).items():
        if isinstance(value, torch.Tensor) and not isinstance(value, torch.nn.Parameter):
            yield "attributes." + segment(key), value


class Capture:
    def __init__(self, writer):
        self.writer = writer
        self.step = None
        self.calls = Counter()
        self.active = defaultdict(list)

    def begin(self, step):
        self.step = step
        self.calls.clear()
        self.active.clear()

    def instrument(self, stack, model, watch):
        from .evidence import alias_index

        modules = dict(model.named_modules(remove_duplicate=False))
        by_object = {}
        for path in watch:
            if path not in modules:
                raise ValueError(f"watch 找不到模块 {path!r}，请用 read_code 查询模块树")
            by_object[id(modules[path])] = []
        # 规范名取注册树中第一次出现的路径，独立于 watch 的顺序。
        for path, module in modules.items():
            if id(module) in by_object:
                by_object[id(module)].append(path)
        aliases = {paths[0]: paths for paths in by_object.values()}
        alias_index(aliases, watch)
        for canonical in aliases:
            self.attach(stack, canonical, modules[canonical])
        return aliases

    def attach(self, stack, path, module):
        def record_inputs(call, prefix, args, kwargs):
            self.writer.record(self.step, path, call, prefix + ".args", args)
            self.writer.record(self.step, path, call, prefix + ".kwargs", kwargs)

        def record_state(call, prefix):
            for field, value in direct_state(module):
                self.writer.record(self.step, path, call, f"state.{prefix}.{field}", value)

        def before(_module, args, kwargs):
            if self.step is None:
                return
            call = self.calls[path]
            self.calls[path] += 1
            self.active[path].append(call)
            record_inputs(call, "input", args, kwargs)
            record_state(call, "before")

        def after(_module, args, kwargs, output):
            if self.step is None:
                return
            call = self.active[path].pop()
            self.writer.record(self.step, path, call, "output", output)
            record_inputs(call, "post_input", args, kwargs)
            record_state(call, "after")

        stack.callback(module.register_forward_pre_hook(before, with_kwargs=True).remove)
        stack.callback(module.register_forward_hook(after, with_kwargs=True).remove)


def visible_state(model, output):
    """校准返回的非 logits 状态及模型上可读取的 buffer 和直接张量属性。"""
    import torch

    from .evidence import MAX_ITEMS, MAX_RUN_BYTES, MAX_TENSOR_BYTES, segment, snapshot, walk

    def roots():
        for key, value in output.items():
            if key != "logits":
                yield "output." + segment(key), value
        for path, module in model.named_modules():
            for field, value in direct_state(module):
                yield f"module[{path}].{field}", value

    fields = {}
    unknown = {}
    tensors = 0
    size = 0
    for root, value in roots():
        for path, kind, leaf in walk(value, root):
            if len(fields) + len(unknown) >= MAX_ITEMS:
                unknown[path] = "已达到校准状态端口上限"
                return fields, unknown, tensors
            if kind == "tensor":
                nbytes = leaf.numel() * leaf.element_size()
                if nbytes > MAX_TENSOR_BYTES or size + nbytes > MAX_RUN_BYTES:
                    unknown[path] = "状态张量超出校准容量"
                    continue
                flat = snapshot(leaf).reshape(-1).view(torch.uint8).numpy()
                fields[path] = (str(leaf.dtype), tuple(leaf.shape), hashlib.sha256(flat).hexdigest())
                tensors += 1
                size += nbytes
            elif kind == "unknown":
                unknown[path] = leaf["reason"]
            else:
                fields[path] = leaf
    return fields, unknown, tensors


class Calibration:
    def __init__(self):
        self.baseline = []
        self.size = 0
        self.steps = []

    @staticmethod
    def _cpu_blocks(logits, byte_limit):
        """按逻辑坐标顺序读取原始分数，只将有界的切片复制到 CPU。"""
        import torch

        # float8 校验时会无损扩展到 float32。累计预算耗尽时也分块处理。
        capacity = min(1 << 20, byte_limit) // max(4, logits.element_size())
        capacity = max(1, min(capacity, (logits.numel() + 1) // 2))

        def blocks(tensor):
            row = tensor.numel() // tensor.size(0)
            if row > capacity:
                for i in range(tensor.size(0)):
                    yield from blocks(tensor[i])
            else:
                width = capacity // row
                for i in range(0, tensor.size(0), width):
                    yield tensor[i:i + width]

        for view in blocks(logits.detach()):
            part = view.resolve_conj().resolve_neg().to("cpu", copy=True, memory_format=torch.contiguous_format)
            if part.is_complex():
                part = torch.view_as_real(part)
            if part.is_floating_point() and part.element_size() == 1:
                part = part.float()
            yield part

    @classmethod
    def _digest(cls, logits, byte_limit):
        import torch

        dtype, shape = str(logits.dtype), list(logits.shape)
        digest = hashlib.sha256(json.dumps([dtype, shape], separators=(",", ":")).encode() + b"\n")
        finite = True
        for part in cls._cpu_blocks(logits, byte_limit):
            if part.is_floating_point():
                finite &= bool(torch.isfinite(part).all())
                part.masked_fill_(part == 0, 0)  # 精确数值比较将正零和负零视为相等。
            elif part.dtype == torch.bool:
                part = part.ne(False)
            digest.update(part.reshape(-1).view(torch.uint8).numpy())
        return dict(dtype=dtype, shape=shape, finite=finite, sha256=digest.hexdigest())

    def sample(self, model, step, output, *, baseline):
        import torch

        from .evidence import MAX_RUN_BYTES, MAX_TENSOR_BYTES, snapshot, tensor_comparison

        logits = output.logits
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or not logits.numel():
            raise ValueError("校准需要模型各位置返回的完整 logits")
        nbytes = logits.numel() * logits.element_size()
        limit = min(MAX_TENSOR_BYTES, MAX_RUN_BYTES)
        fields, unknown, tensors = visible_state(model, output)
        if baseline:
            if nbytes <= MAX_TENSOR_BYTES and self.size + nbytes <= MAX_RUN_BYTES:
                expected = snapshot(logits)
                self.size += nbytes
            else:
                expected = self._digest(logits, limit)
            self.baseline.append((expected, fields, unknown))
            return
        expected, old_fields, old_unknown = self.baseline[step]
        if isinstance(expected, torch.Tensor) and nbytes <= limit:
            current = snapshot(logits)
            dtype_match, shape_match = expected.dtype == current.dtype, expected.shape == current.shape
            comparison = tensor_comparison(expected, current)
            finite = comparison.get("finite")
            if finite is None:
                finite = all(bool(torch.isfinite(part).all()) for side in (expected, current)
                             for part in self._cpu_blocks(side, limit))
        else:
            reference = self._digest(expected, limit) if isinstance(expected, torch.Tensor) else expected
            actual = self._digest(logits, limit)
            dtype_match, shape_match = reference["dtype"] == actual["dtype"], reference["shape"] == actual["shape"]
            finite = reference["finite"] and actual["finite"]
            if not dtype_match:
                reason = "dtype"
            elif not shape_match:
                reason = "shape"
            elif not finite:
                reason = "nonfinite"
            else:
                reason = "equal" if reference["sha256"] == actual["sha256"] else "values"
            comparison = dict(status="match" if reason == "equal" else "mismatch", reason=reason, finite=finite,
                              method="sha256", detail="digest_only", reference=reference, actual=actual)
        changed = sorted(path for path in old_fields.keys() | fields.keys()
                         if old_fields.get(path) != fields.get(path))
        # 公开字段变化本身也是差异；不可见的状态单独列出。
        changed.extend(sorted(old_unknown.keys() ^ unknown.keys()))
        state = dict(status="mismatch" if changed else "match", tensors=tensors,
                     fields=len(fields), changed_count=len(changed), changed_paths=changed[:8],
                     unknown_count=len(unknown), unknown_paths=sorted(unknown)[:8])
        self.steps.append(dict(step=step, finite=finite, dtype_match=dtype_match, shape_match=shape_match,
                               exact=comparison["status"] == "match", logits=comparison, state=state))
        self.baseline[step] = None
        if isinstance(expected, torch.Tensor):
            self.size -= expected.numel() * expected.element_size()

    def result(self):
        reliable = all(row["exact"] and row["state"]["status"] == "match" for row in self.steps)
        return dict(status="match" if reliable else "mismatch", steps=self.steps,
                    state_scope="返回的非 logits 字段、已注册 buffer 和模块直接张量属性；其他内部状态未知")


def prepare_probe(source, model):
    import torch

    scope = {"__name__": "__nanovllm_probe__", "torch": torch}
    exec(compile(source, "<agent-probe>", "exec"), scope)
    callback = scope.get("probe")
    if not callable(callback):
        raise ValueError("探针需要定义 probe(model, step, inputs, output)")
    if "setup" in scope:
        if not callable(scope["setup"]):
            raise ValueError("setup 需要是可调用对象")
        scope["setup"](model)
    return callback


class ProbeModuleLookupError(Exception):
    """探针访问了当前 Transformers 模块上不存在的属性。"""

    def __init__(self, error, module_path):
        super().__init__(str(error))
        self.module_path = module_path


def forwards(model, prompt, decode, writer, watch, callback, calibration, *, prompt_chunks=None):
    import torch
    from transformers.generation.configuration_utils import GenerationMode
    from transformers.generation.utils import ALL_CACHE_NAMES

    from .evidence import MAX_ITEMS, name

    sequence = torch.tensor([prompt + decode], device=model.device, dtype=torch.long)
    chunks = [len(prompt)] if prompt_chunks is None else prompt_chunks
    widths = chunks + [1] * len(decode)
    config = deepcopy(model.generation_config)
    config.use_cache = True
    config.num_beams = config.num_return_sequences = 1
    kwargs = {"attention_mask": torch.ones_like(sequence[:, :widths[0]]), "use_cache": True}
    model._prepare_cache_for_generation(config, kwargs, GenerationMode.GREEDY_SEARCH, 1, sequence.shape[1])
    kwargs = model._get_initial_cache_position(widths[0], sequence.device, kwargs)
    capture = Capture(writer) if writer is not None else None
    with ExitStack() as stack:
        aliases = capture.instrument(stack, model, watch) if capture is not None else {}
        end = 0
        for step, width in enumerate(widths):
            start, end = end, end + width
            if step and width > 1:
                # HF 的逐步更新已为下一词元准备好位置与掩码，扩展到这次完整的输入段。
                position = kwargs.get("cache_position")
                if position is not None:
                    offsets = torch.arange(width, device=position.device, dtype=position.dtype)
                    kwargs["cache_position"] = position[:1] + offsets
                mask = kwargs.get("attention_mask")
                if mask is not None:
                    kwargs["attention_mask"] = torch.cat((mask, mask.new_ones((mask.shape[0], width - 1))), dim=-1)
                types = kwargs.get("token_type_ids")
                if types is not None:
                    kwargs["token_type_ids"] = torch.cat((types, types[:, -1:].expand(-1, width - 1)), dim=-1)
            inputs = model.prepare_inputs_for_generation(sequence[:, :end], **kwargs)
            if prompt_chunks is not None:
                ids = inputs.get("input_ids")
                if ids is not None:
                    matches = isinstance(ids, torch.Tensor) and torch.equal(ids, sequence[:, start:end])
                else:
                    embeds = inputs.get("inputs_embeds")
                    matches = isinstance(embeds, torch.Tensor) and embeds.shape[:2] == (1, width)
                if not matches:
                    raise ValueError(f"HF 生成接口未按 prompt_chunks 准备第 {step} 步的 {width} 个词元")
            inputs["return_dict"] = True
            if capture is not None:
                capture.begin(step)
            output = model(**inputs)
            if capture is not None:
                capture.step = None
            if calibration is not None:
                calibration.sample(model, step, output, baseline=writer is None)
            if callback is not None:
                values = callback(model, step, inputs, output)
                if (not isinstance(values, dict) or len(values) > MAX_ITEMS or
                        any(not name(k, 192) or not isinstance(v, torch.Tensor) for k, v in values.items())):
                    raise ValueError("probe 需要返回名称映射到张量的字典")
                writer.record(step, "@probe", 0, "output", values)
            if step + 1 < len(widths):
                kwargs = model._update_model_kwargs_for_generation(output, kwargs, is_encoder_decoder=False)
                carried = [v for k, v in output.items() if k != "logits" and v is not None]
                named_cache = any(output.get(k) is not None for k in ALL_CACHE_NAMES)
                if named_cache and prompt_chunks is not None:
                    named_cache = any(kwargs.get(k) is not None for k in ALL_CACHE_NAMES)
                if not named_cache and not any(v is state for v in kwargs.values() for state in carried):
                    raise ValueError("模型未向下一步传递可确认的返回状态")
    return aliases


def execute(model_dir, arguments, device, writer, calibration):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    # 两次加载的初始随机状态一致，兼容从配置重建的非持久 buffer。
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype="auto", local_files_only=True,
                                                 trust_remote_code=False, use_safetensors=True)
    model = model.to(device).eval()
    actual_device = model.device
    backend = actual_device.type
    if backend == "cuda" and torch.version.hip:
        backend = "rocm"
    info = dict(model_class=f"{type(model).__module__}.{type(model).__qualname__}",
                model_type=model.config.model_type, dtype=str(model.dtype), device=str(actual_device),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}),
                device_backend=backend, attn_implementation=model.config._attn_implementation,
                torch_version=str(torch.__version__), transformers_version=transformers.__version__)
    if actual_device.type == "cuda":
        info["device_name"] = torch.cuda.get_device_name(actual_device)
    # 在探针的 setup 之前保存原生对象，探针临时挂上的模块没有对应的静态原模型路径。
    native_modules = list(model.named_modules()) if arguments["target"] == "probe" else []
    try:
        with torch.inference_mode():
            probe = prepare_probe(arguments["probe"], model) if arguments["target"] == "probe" else None
            info["module_aliases"] = forwards(model, arguments["prompt_ids"], arguments.get("decode_ids", []),
                                              writer, arguments.get("watch", [""]), probe, calibration,
                                              prompt_chunks=arguments.get("prompt_chunks"))
    except AttributeError as exc:
        if arguments["target"] == "probe" and isinstance(exc.obj, torch.nn.Module):
            path = next((path for path, child in native_modules if child is exc.obj), None)
            if path is not None:
                raise ProbeModuleLookupError(exc, path) from exc
        raise
    return info


def compact_run_reply(reply):
    """聊天工具在 30000 字符处折叠结果。优先保留可直接调用的键和逐步校准结论。"""
    if len(json.dumps(reply, ensure_ascii=False)) <= 28000:
        return reply
    run_id = reply["run_id"]
    full = reply["provenance"]
    provenance = {k: v for k, v in full.items() if len(json.dumps(v, ensure_ascii=False)) <= 1024}
    provenance["omitted_fields"] = sorted(full.keys() - provenance.keys())
    if "module_aliases" not in provenance:
        provenance["aliases_observe"] = dict(run_id=run_id, view="aliases")
    calibration = reply["calibration"]
    if "steps" in calibration:
        steps = []
        for row in calibration["steps"]:
            facts = {k: row[k] for k in ("step", "finite", "dtype_match", "shape_match", "exact")}
            facts["state"] = {k: row["state"][k] for k in ("status", "tensors", "changed_count", "unknown_count")}
            steps.append(facts)
        calibration = dict(calibration, steps=steps)
    return dict(reply, provenance=provenance, calibration=calibration,
                details_observe=dict(run_id=run_id, limit=0))


def resolve_prompt(model_dir, arguments, public_case):
    from .evidence import MAX_TOKENS

    if ("prompt_ids" in arguments) == ("public_prompt_length" in arguments):
        raise ValueError("run_model 需要在 prompt_ids 与 public_prompt_length 中指定一项")
    if "prompt_ids" in arguments:
        return arguments["prompt_ids"], {"prompt_source": "prompt_ids"}
    length = arguments["public_prompt_length"]
    if type(length) is not int or not 1 <= length <= MAX_TOKENS:
        raise ValueError(f"public_prompt_length 必须是 1 到 {MAX_TOKENS} 之间的正整数")
    decode = arguments.get("decode_ids", [])
    if not isinstance(decode, list) or length + len(decode) > MAX_TOKENS:
        raise ValueError(f"提示和 decode_ids 合计最多 {MAX_TOKENS} 个词元")

    from ..evaluate import FILLER_TEXT
    from .judge import _inputs

    text = FILLER_TEXT if public_case is None else public_case.text
    _, (ids,) = _inputs(model_dir, text, [length])
    info = dict(prompt_source="default_public", public_prompt_length=length,
                prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
    if public_case is not None:
        info.update(prompt_source="public_case", public_case_sha256=public_case.sha256)
    return ids, info


def run_model(model_dir, runs, arguments, *, public_case: PublicCase | None = None):
    import torch

    from .evidence import (
        MAX_RUN_BYTES, MAX_TENSOR_BYTES, Writer, check_watch, checked_prompt_chunks, run_directory, selector_page,
        token_ids_sha256,
    )

    allowed = {"run_id", "target", "prompt_ids", "public_prompt_length", "prompt_chunks", "decode_ids", "watch", "probe"}
    if set(arguments) - allowed or not {"run_id", "target"} <= arguments.keys():
        raise ValueError("run_model 参数无效")
    target = arguments["target"]
    if target not in ("hf", "probe"):
        raise ValueError("target 需要为 hf 或 probe")
    prompt, prompt_info = resolve_prompt(model_dir, arguments, public_case)
    arguments = dict(arguments, prompt_ids=prompt)
    decode, watch = arguments.get("decode_ids", []), arguments.get("watch", [""])
    chunks = checked_prompt_chunks(arguments, decode)
    if "public_prompt_length" in arguments:
        arguments["prompt_chunks"] = chunks
    prompt_info["token_ids_sha256"] = token_ids_sha256(prompt)
    check_watch(watch)
    source = arguments.get("probe")
    if target == "probe" and (not isinstance(source, str) or not 0 < len(source.encode()) <= 65536):
        raise ValueError("probe 模式需要最多 65536 字节的 Python 源码")
    if target == "hf" and "probe" in arguments:
        raise ValueError("仅 probe 模式接收探针源码")
    run_id = arguments["run_id"]
    with run_directory(runs, run_id) as fd, ExitStack() as settings:
        settings.callback(torch.set_deterministic_debug_mode, torch.get_deterministic_debug_mode())
        torch.use_deterministic_algorithms(True)
        writer = Writer(fd)
        files = checkpoint_files(model_dir)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        calibration = Calibration() if target == "hf" else None
        if calibration is not None:
            execute(model_dir, arguments, device, None, calibration)
        try:
            info = execute(model_dir, arguments, device, writer, calibration)
        except ProbeModuleLookupError as exc:
            return dict(ok=False, status="error", error=str(exc)[:2000],
                        hint="探针正在观察 Transformers 原生模型。用 next_read_code 查询这个对象的注册子模块；"
                             "函数调用可以从相邻模块的输入或输出观测。",
                        next_read_code={"target": "hf", "view": "tree", "ref": exc.module_path})
        result = calibration.result() if calibration is not None else {"status": "probe_derived"}
        reliable = result["status"] == "match" if calibration is not None else None
        provenance = dict(target=target, model_dir=str(model_dir), checkpoint_files=files,
                          prompt_ids=prompt, prompt_chunks=chunks, decode_ids=decode, watch=watch, hf_reliable=reliable,
                          seed=0, state_scope="input 与 post_input 为调用前后实参；state 为直接 buffer 和张量属性；未公开的内部状态未知",
                          probe_sha256=hashlib.sha256(source.encode()).hexdigest() if source else None,
                          tensor_limit_bytes=MAX_TENSOR_BYTES, run_limit_bytes=MAX_RUN_BYTES, **prompt_info, **info)
        writer.finish(run_id, provenance, result)
        reply = dict(ok=True, status="unreliable" if reliable is False else "ok", hf_reliable=reliable,
                     run_id=run_id, steps=len(chunks) + len(decode), item_count=len(writer.items),
                     **selector_page(writer.items, {"run_id": run_id}, provenance),
                     provenance=provenance, calibration=result)
        return compact_run_reply(reply)


def dispatch(model_dir: Path, runs: Path, request: dict, *, public_case: PublicCase | None = None) -> dict:
    if not isinstance(request, dict) or set(request) != {"tool", "arguments"} or not isinstance(request["arguments"], dict):
        raise ValueError("需要含 tool 和 arguments 的 JSON 对象")
    tool, arguments = request["tool"], request["arguments"]
    if tool == "read_code":
        from .source import read_code

        return read_code(model_dir, arguments)
    if tool == "run_model":
        return run_model(model_dir, runs, arguments, public_case=public_case)
    if tool == "observe":
        from .evidence import observe

        return observe(runs, arguments)
    if tool == "compare":
        from .evidence import compare

        return compare(runs, arguments)
    raise ValueError(f"未知工具 {tool!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--public-case", type=Path, help="宿主只读提供的本次公开用例")
    options = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(262145)
        if len(raw) > 262144:
            raise ValueError("工具请求超过 256 KiB")
        with redirect_stdout(sys.stderr):
            case = PublicCase.read(options.public_case) if options.public_case is not None else None
            result = dispatch(options.model, options.runs, json.loads(raw), public_case=case)
        line = json.dumps(result, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        line = json.dumps({"ok": False, "status": "error", "error": str(exc)[:2000]}, ensure_ascii=False)
    print(line, flush=True)


if __name__ == "__main__":
    main()
