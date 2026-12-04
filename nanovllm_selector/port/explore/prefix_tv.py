"""在同一完整页上先完成来源请求，再独立测量目标请求的 17 个预测位置。"""

import atexit
import copy
from contextlib import ExitStack
import gc
import inspect
import json
from pathlib import Path

from .measurement import STEPS, _matrix, distances
from .runtime import HIP_DRIVER_MAP_ERROR


PAGE = 256
MODEL = Path("/model")
CANDIDATE = Path("/candidate.py")
RESULT = Path("/result")
ENG = Path("/eng")
REF = Path("/ref")


def _filename(case):
    key = str(case["id"])
    if not key or key in {".", ".."} or Path(key).name != key:
        raise ValueError("无效的前缀用例编号")
    return key + ".safetensors"


def _length(case, config):
    prefix, source, target, forced = (case[k] for k in ("prefix_ids", "source_suffix_ids", "input_ids", "forced_ids"))
    if len(prefix) != PAGE or not source or not target or source[0] == target[0] or len(forced) != STEPS:
        raise ValueError("需要 256 个共同词元、从页边界分叉的非空后缀及 16 个续词")
    if any(type(t) is not int or not 0 <= t < config.vocab_size for ids in (prefix, source, target, forced) for t in ids):
        raise ValueError("冻结输入含有无效词元")
    length = PAGE + max(len(source), len(target) + STEPS)
    if case["context_limit"] != config.max_position_embeddings or length > case["context_limit"]:
        raise ValueError("前缀用例与检查点上下文上限不符")
    return length


def _error(exc):
    return f"{type(exc).__name__}: {exc}"[:512]


class _WorkerRuntimeError(RuntimeError):
    """验收进程的资源或生命周期故障。"""


def _runtime_failure(exc, where):
    return dict(ok=False, stage="runtime", outcome="evaluation_error", error=f"{where}：{_error(exc)}")


def _is_runtime_failure(exc):
    import torch

    return (isinstance(exc, (_WorkerRuntimeError, MemoryError, OSError, torch.OutOfMemoryError,
                             torch.distributed.DistError)) or HIP_DRIVER_MAP_ERROR.search(_error(exc)) is not None)


def _collect(cases, setup, save_scores):
    from safetensors.torch import save_file

    issues, hits = {}, {}
    try:
        config, run = setup()
    except Exception as exc:
        if _is_runtime_failure(exc):
            return _runtime_failure(exc, "初始化前缀 worker")
        return dict(ok=True, issues={str(c["id"]): _error(exc) for c in cases}, hits={})
    valid = []
    longest = 0
    for case in cases:
        try:
            name = _filename(case)
            longest = max(longest, _length(case, config))
            valid.append((case, name))
        except Exception as exc:
            issues[str(case["id"])] = _error(exc)
    for case, name in valid:
        try:
            scores = run(case, longest, hits)
        except Exception as exc:
            if _is_runtime_failure(exc):
                return _runtime_failure(exc, f"前缀用例 {case['id']}")
            issues[str(case["id"])] = _error(exc)
            continue
        try:
            tensors = {"prefix": scores}
            if save_scores is None:
                save_file(tensors, RESULT / name)
            else:
                save_scores(case, tensors)
        except Exception as exc:
            return _runtime_failure(exc, f"保存前缀用例 {case['id']} 的产物")
    return dict(ok=True, issues=issues, hits=hits)


def _engine_trace(llm, case, vocab, hits, nonfinite):
    import torch
    from nanovllm import SamplingParams
    from nanovllm.utils.context import get_context

    p, x, y, forced = (case[k] for k in ("prefix_ids", "source_suffix_ids", "input_ids", "forced_ids"))
    runner = llm.model_runner
    rows = []
    prefix_page = None

    def step(ids, start, *, prefill=True, target=False, force=None):
        calls = 0
        row_count = len(rows)

        def observe(module, args):
            nonlocal calls, prefix_page
            calls += 1
            tokens, positions = args
            ctx = get_context()
            end = start + len(ids)
            if ctx.is_prefill != prefill:
                raise ValueError("引擎 prefill/decode 阶段与冻结路径不符")
            if prefill:
                q, k = ctx.cu_seqlens_q.tolist(), ctx.cu_seqlens_k.tolist()
                if len(k) != 2 or q != [0, tokens.numel()] or k[0] != 0:
                    raise ValueError("引擎未提交预期的单请求 prefill")
                observed = k[1] - q[1]
                if target:
                    hits[str(case["id"])] = observed
                if observed != start or k[1] != end:
                    raise ValueError(f"预期历史 {start}，实际历史 {observed}，实际输入长度 {q[1]}")
            elif ctx.context_lens.tolist() != [end]:
                raise ValueError("引擎 decode 实际历史长度与冻结位置不符")
            if tokens.tolist() != ids or positions.tolist() != list(range(start, end)):
                raise ValueError("引擎实际词元或位置与冻结输入不符")
            if start == 0 and ctx.slot_mapping.numel():
                slots = ctx.slot_mapping.tolist()
                if slots[0] % PAGE or slots != list(range(slots[0], slots[0] + PAGE)):
                    raise ValueError("来源请求的 P 未写入完整物理页")
                prefix_page = slots[0] // PAGE
            if start and (prefix_page is not None or target):
                table = [] if ctx.block_tables is None else ctx.block_tables[0].tolist()
                if not table or table[0] != prefix_page or prefix_page in table[1:]:
                    raise ValueError("后缀或续写未从来源请求的独立 P 页读取历史")
                slots = [table[pos // PAGE] * PAGE + pos % PAGE for pos in range(start, end)]
                if ctx.slot_mapping.tolist() != slots:
                    raise ValueError("后缀或续写的写入槽与实际页表、位置不符")

        def capture(module, args):
            logits = args[0]
            if logits.shape != (1, vocab):
                raise ValueError("候选采样前的 logits 形状与完整词表不符")
            row = logits[0].detach().to("cpu", copy=True)
            if not row.isfinite().all().item():
                nonfinite.append(len(rows))
            rows.append(row)

        llm.scheduler.max_num_batched_tokens = len(ids)
        with ExitStack() as stack:
            stack.enter_context(runner.model.register_forward_pre_hook(observe))
            if target:
                stack.enter_context(runner.sampler.register_forward_pre_hook(capture))
            if force is not None:
                stack.enter_context(runner.sampler.register_forward_hook(
                    lambda module, args, output: torch.full_like(output, force)))
            finished, _ = llm.step()
        if calls != 1 or len(rows) != row_count + int(target):
            raise ValueError("引擎实际调用次数与冻结路径不符")
        return finished

    def request(prompt, count):
        llm.add_request(prompt, SamplingParams(temperature=1e-8, max_tokens=count, ignore_eos=True))

    request(p + x, 1)
    if step(p, 0) or len(step(x, PAGE)) != 1 or not llm.is_finished():
        raise ValueError("来源请求未按 P、X 两段完成")
    request(p + y, STEPS + 1)
    finished = step(y, PAGE, target=True, force=forced[0])
    for i, token in enumerate(forced):
        if finished:
            raise ValueError("目标请求在用完预定续词前提前结束")
        finished = step([token], PAGE + len(y) + i, prefill=False, target=True,
                        force=forced[i + 1] if i + 1 < STEPS else None)
    if (len(finished) != 1 or len(finished[0][1]) != STEPS + 1 or finished[0][1][:-1] != forced
            or not llm.is_finished()):
        raise ValueError("引擎完成请求的实际续词与预定历史不符")
    scores = torch.stack(rows)
    _matrix(scores, vocab, require_finite=False)
    return scores


def _release_allocator():
    import torch

    # 在上一条 run 和异常处理均退栈后执行，否则 traceback、权重装载器的引用环仍持有页池。
    gc.collect()
    if torch.cuda.is_initialized():
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
        except Exception as exc:
            raise _WorkerRuntimeError(f"回收前缀 worker 的显存或重置峰值失败：{_error(exc)}") from exc


def _destroy_worker_group():
    import torch.distributed as dist

    if dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception as exc:
            raise _WorkerRuntimeError(f"释放前缀 worker 的默认进程组失败：{_error(exc)}") from exc


def _new_engine(length):
    import torch
    from nanovllm import LLM
    from nanovllm.utils.context import reset_context

    dtype, device = torch.get_default_dtype(), torch.get_default_device()
    if torch.distributed.is_initialized():
        raise _WorkerRuntimeError("独占单卡 worker 构造引擎前已存在默认进程组")
    _release_allocator()
    try:
        # 普通参数有版本计数，可以发现推理过程中对共享权重的原地写入。
        with torch.inference_mode(False), torch.no_grad():
            return LLM(str(MODEL), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=1,
                       max_num_batched_tokens=length, max_model_len=length, gpu_memory_utilization=0.35)
    except Exception as exc:
        # ModelRunner 在 warmup 前建组并修改默认张量设置，构造失败时还没有可 exit 的实例。
        torch.set_default_device(device)
        torch.set_default_dtype(dtype)
        reset_context()
        _destroy_worker_group()
        reason = str(exc)
        if (reason.startswith(("单个 KV 块需要 ", "请求状态需要 ")) and "显存预算只剩" in reason
                or reason == "显存预算不足以容纳请求状态和 warmup 峰值"
                or "trying to initialize the default process group twice" in reason):
            raise _WorkerRuntimeError(reason) from exc
        raise


def _engine_setup(lifetime, nonfinite):
    from nanovllm.models import ARCH
    from nanovllm.utils.context import reset_context
    from transformers import AutoConfig
    from .judge import _candidate_class

    config = AutoConfig.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    cls = _candidate_class(CANDIDATE, CANDIDATE.read_bytes(), config.architectures)
    ARCH[cls.__name__] = cls
    llm = None

    def close():
        nonlocal llm
        reset_context()
        if llm is not None:
            current, llm = llm, None
            atexit.unregister(current.exit)
            try:
                current.exit()
            except Exception as exc:
                raise _WorkerRuntimeError(f"退出前缀引擎失败：{_error(exc)}") from exc
            finally:
                # exit 在 synchronize 时也可能抛错。_new_engine 已确认构造前没有外部默认组。
                _destroy_worker_group()

    lifetime.callback(_release_allocator)
    lifetime.callback(close)

    def run(case, length, hits):
        nonlocal llm
        if llm is None:
            llm = _new_engine(length)
        runner = llm.model_runner
        original = runner.model
        reuse = False
        try:
            if type(original) is not cls or llm.scheduler.block_size != PAGE:
                raise ValueError("实际候选模型或 KV 页大小与协议不符")
            # 固定槽保留引擎原绑定，KV 视图也必须指向实际物理页池。
            shared = list(runner.request_states.buffers)
            for module in original.modules():
                if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                    shared.extend((module.k_cache, module.v_cache))
            try:
                versions = [p._version for p in original.parameters()]
                runner.model = _fork_model(original, shared)
            except (TypeError, RuntimeError, ValueError, copy.Error) as exc:
                if _is_runtime_failure(exc):
                    raise
                # 无法隔离的模型仍可使用当前干净引擎测一对，结束后整体释放。
                versions = None
            bad_steps = nonfinite[str(case["id"])] = []
            scores = _engine_trace(llm, case, config.vocab_size, hits, bad_steps)
            manager = llm.scheduler.block_manager
            if manager is not None:
                if manager.used_block_ids or len(manager.free_block_ids) != len(manager.blocks):
                    raise ValueError("目标请求结束后仍有未释放的 KV 页")
                manager.hash_to_block_id.clear()
            reuse = versions is not None and versions == [p._version for p in original.parameters()]
            return scores
        finally:
            runner.model = original
            if not reuse:
                close()

    return config, run


def engine(cases, *, save_scores=None):
    nonfinite = {}
    try:
        with ExitStack() as lifetime:
            reply = _collect(cases, lambda: _engine_setup(lifetime, nonfinite), save_scores)
    except Exception as exc:
        return _runtime_failure(exc, "释放前缀 worker")
    if not reply["ok"]:
        return reply
    for key, steps in nonfinite.items():
        if steps:
            reason = f"候选词表出现非有限分数，首个 step={steps[0]}"
            if key in reply["issues"]:
                reason += "，另有 " + reply["issues"][key]
            else:
                # 只有形状、历史及交接文件均完整时，宿主才可继续比较其余位置。
                reply.setdefault("nonfinite_steps", {})[key] = steps
            reply["issues"][key] = reason[:512]
    return reply


def _fork_model(model, shared=()):
    # 每个分支独占模块、普通 buffer 及 Python 请求状态。
    memo = {id(param): param for param in model.parameters()}
    memo.update({id(tensor): tensor for tensor in shared})
    fork = copy.deepcopy(model, memo)
    originals = {id(module) for module in model.modules()}
    if any(id(module) in originals for module in fork.modules()):
        raise ValueError("复制后的模型仍共享可变子模块")
    return fork


def _tensor_attributes(model):
    import torch

    return {(path, key): id(value) for path, mod in model.named_modules() for key, value in vars(mod).items()
            if isinstance(value, torch.Tensor)}


def _hf_trace(model, case, hits):
    import torch
    from ..evaluate import _full_kv, _kv_snapshot

    p, x, y, forced = (case[k] for k in ("prefix_ids", "source_suffix_ids", "input_ids", "forced_ids"))
    params = inspect.signature(model.forward).parameters
    if "position_ids" not in params and "cache_position" not in params:
        raise ValueError("无法核实 HF 实际输入位置")

    def forward(branch, ids, start, cache, *, report_hit=False):
        end = start + len(ids)
        tokens = torch.tensor([ids], device=branch.device)
        positions = torch.arange(start, end, device=branch.device)
        kwargs = dict(input_ids=tokens, attention_mask=tokens.new_ones((1, end)), past_key_values=cache,
                      use_cache=True, return_dict=True)
        if "position_ids" in params:
            kwargs["position_ids"] = positions.unsqueeze(0)
        if "cache_position" in params:
            kwargs["cache_position"] = positions
        if "logits_to_keep" in params:
            kwargs["logits_to_keep"] = 1

        def verify(module, args, actual):
            if actual["input_ids"].tolist() != [ids]:
                raise ValueError("HF 实际输入词元与冻结输入不符")
            for name in ("position_ids", "cache_position"):
                if name in kwargs and actual[name].reshape(-1).tolist() != list(range(start, end)):
                    raise ValueError("HF 实际位置与冻结输入不符")
            before = actual["past_key_values"]
            observed = 0 if before is None else int(before.get_seq_length())
            if report_hit:
                hits[str(case["id"])] = observed
            if observed != start or before is not cache:
                raise ValueError("HF 实际传入的快照或缓存长度与冻结历史不符")

        with branch.register_forward_pre_hook(verify, with_kwargs=True):
            out = branch(**kwargs)
        logits = out.logits
        if (logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] not in (1, len(ids))
                or logits.shape[2] != model.config.vocab_size):
            raise ValueError("HF 未返回当前单请求的完整词表 logits")
        past = out.past_key_values
        if (set(out.keys()) != {"logits", "past_key_values"} or not _full_kv(past)
                or any(layer.get_seq_length() != end for layer in past.layers)):
            raise ValueError("HF 未返回与实际输入长度一致、可完整隔离的 KV 状态")
        return out

    baseline = _tensor_attributes(model)
    out = forward(model, p, 0, None)
    if _tensor_attributes(model) != baseline:
        raise ValueError("HF 模块自行保存了请求张量，无法确认其多词后缀能延续快照")
    frozen = _kv_snapshot(out.past_key_values, PAGE, PAGE)
    target_model = _fork_model(model)
    forward(model, x, PAGE, out.past_key_values)
    if _tensor_attributes(model) != baseline:
        raise ValueError("来源请求在完整 KV 外写入其他模块状态")
    hit = int(frozen.get_seq_length())
    if hit != PAGE:
        raise ValueError(f"HF 恢复的前缀长度为 {hit}")
    out = forward(target_model, y, hit, frozen, report_hit=True)
    rows = [out.logits[0, -1].detach().to("cpu", copy=True)]
    for i, token in enumerate(forced):
        out = forward(target_model, [token], hit + len(y) + i, out.past_key_values)
        rows.append(out.logits[0, -1].detach().to("cpu", copy=True))
    scores = torch.stack(rows)
    _matrix(scores, model.config.vocab_size)
    return scores


def _reference_setup():
    from ..evaluate import load_reference_model

    template = load_reference_model(str(MODEL))

    def run(case, length, hits):
        return _hf_trace(_fork_model(template), case, hits)

    return template.config, run


def reference(cases, *, save_scores=None):
    return _collect(cases, _reference_setup, save_scores)


def score(cases):
    """比较宿主选定的完整产物。候选非有限行返回 null，其他位置照常评分。"""
    from safetensors.torch import load_file

    vocab = json.loads((MODEL / "config.json").read_bytes())["vocab_size"]
    rows = []
    for case in cases:
        name = _filename(case)
        actual, expected = load_file(ENG / name), load_file(REF / name)
        if set(actual) != {"prefix"} or set(expected) != {"prefix"}:
            raise ValueError("前缀产物缺少指定路径的完整 logits")
        rows.append(dict(id=case["id"], tv=distances(actual["prefix"], expected["prefix"], vocab)))
    return dict(ok=True, rows=rows)
