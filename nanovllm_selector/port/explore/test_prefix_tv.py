"""复用验收的 CPU 回归，用真实调度器和微型 Transformers 模型核对分叉。"""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.utils.context import get_context

from nanovllm_selector.port import evaluate
from nanovllm_selector.port.explore import prefix_tv


def case(i):
    return dict(id=i, prefix_ids=[7, 8] * 128, source_suffix_ids=[9, 10],
                input_ids=[4, 5, 6], forced_ids=list(range(16)), context_limit=1024)


class Candidate(torch.nn.Module):
    def forward(self, ids, pos):
        return torch.nn.functional.one_hot(ids[-1:], 32).float()

    def compute_logits(self, hidden):
        return hidden


class Sampler(torch.nn.Module):
    def forward(self, logits, temperatures):
        return logits.mul_(2).argmax(-1)


def cpu_engine(trace, *, disabled=False, damage=None):
    """保留引擎的分配、调度、输入准备和请求结束逻辑，仅替换 GPU 张量传输和计算。"""
    llm = LLMEngine.__new__(LLMEngine)
    runner = ModelRunner.__new__(ModelRunner)
    runner.rank, runner.world_size, runner.block_size = 0, 1, 256
    runner.enforce_eager = True
    runner.request_states = SimpleNamespace(nbytes=0, buffers=[])
    runner.kv_cache = torch.empty(2, 1, 8, 256, 1, 1)
    runner._batch_tensor = lambda data, dtype: torch.tensor(data, dtype=dtype)
    runner.model, runner.sampler = Candidate(), Sampler()
    def observe(module, args):
        ids, pos = args
        trace.append((ids.tolist(), pos.tolist(), get_context().is_prefill))
        if damage:
            return damage(len(trace), ids, pos)
    runner.model.register_forward_pre_hook(observe)
    llm.model_runner = runner
    llm.scheduler = Scheduler(SimpleNamespace(max_num_batched_tokens=1024, max_num_seqs=1, eos=[],
        kvcache_block_size=256, num_kvcache_blocks=8, prefix_cache_disabled_reason="固定请求状态" if disabled else None))
    llm.exit = lambda: None
    return llm


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=Path(__file__).resolve().parents[3] / "tmp", prefix="prefix-tv-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("eng", "ref", "model"):
            (self.root / name).mkdir()
        self.config = LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                                  num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024)
        self.config.architectures = ["Candidate"]
        self.config.save_pretrained(self.root / "model")
        (self.root / "candidate.py").write_text("# CPU 测试候选")
        for name, path in (("MODEL", "model"), ("CANDIDATE", "candidate.py"), ("ENG", "eng"), ("REF", "ref")):
            patched = patch.object(prefix_tv, name, self.root / path)
            patched.start()
            self.addCleanup(patched.stop)

    def engine(self, cases, *, prepare=None, save_scores=None, **options):
        traces = []
        def build(*args, **kwargs):
            traces.append([])
            llm = cpu_engine(traces[-1], **options)
            if prepare:
                prepare(llm.model_runner)
            return llm
        with patch("nanovllm.LLM", side_effect=build), patch.dict("nanovllm.models.ARCH"), \
                patch("nanovllm_selector.port.explore.judge._candidate_class", return_value=Candidate), \
                patch.object(prefix_tv, "RESULT", self.root / "eng"):
            return prefix_tv.engine(cases, save_scores=save_scores), traces

    def test_engine_runs_a_then_b_on_shared_page_and_isolates_repeated_cases(self):
        cases = [case(2), case(3)]
        reply, traces = self.engine(cases)
        self.assertEqual(reply, dict(ok=True, issues={}, hits={"2": 256, "3": 256}))
        self.assertEqual(len(traces), 1)
        for i, c in enumerate(cases):
            trace = traces[0][19*i:19*(i+1)]
            pieces = [c["prefix_ids"], c["source_suffix_ids"], c["input_ids"], *([t] for t in c["forced_ids"])]
            self.assertEqual([ids for ids, _, _ in trace], pieces)
            self.assertEqual([p[0] for _, p, _ in trace], [0, 256, 256, *range(259, 275)])
            self.assertEqual([flag for _, _, flag in trace], [True] * 3 + [False] * 16)
            rows = load_file(self.root / "eng" / f"{c['id']}.safetensors")["prefix"]
            expected = torch.nn.functional.one_hot(torch.tensor([6, *range(16)]), 32).float()
            torch.testing.assert_close(rows, expected, rtol=0, atol=0)

    def test_disabled_reuse_reports_actual_zero(self):
        reply, _ = self.engine([case(0)], disabled=True)
        self.assertEqual(reply["hits"], {"0": 0})
        self.assertIn("0", reply["issues"])
        self.assertFalse(any((self.root / "eng").iterdir()))

    def test_wrong_actual_position_or_forced_input_is_not_scored(self):
        for step, alter_ids in [(2, False), (3, False), (6, True)]:
            def damage(n, ids, pos):
                if n == step:
                    return (ids + 1, pos) if alter_ids else (ids, pos + 1)
            with self.subTest(step=step):
                reply, _ = self.engine([case(0)], damage=damage)
                self.assertIn("0", reply["issues"])
                self.assertFalse(any((self.root / "eng").iterdir()))

    def test_engine_rejects_wrong_physical_page_despite_correct_hit_count(self):
        def damage(n, ids, pos):
            if n == 3:
                get_context().block_tables[0, 0] += 1
        report, _ = self.engine([case(0)], damage=damage)
        self.assertEqual(report["hits"], {"0": 256})
        self.assertIn("0", report["issues"])
        self.assertFalse(any((self.root / "eng").iterdir()))

    def test_source_suffix_must_read_p_and_write_its_own_slots(self):
        for field in ("block_tables", "slot_mapping"):
            def damage(n, ids, pos):
                if n == 2:
                    getattr(get_context(), field).view(-1)[0] += 1
            with self.subTest(field=field):
                report, _ = self.engine([case(0)], damage=damage)
                self.assertIn("0", report["issues"])
                self.assertFalse(any((self.root / "eng").iterdir()))

    def test_mid_request_failure_rebuilds_before_next_pair(self):
        def damage(n, ids, pos):
            if ids.tolist() == [4, 5, 11]:
                return ids, pos + 1
        report, traces = self.engine([{**case(0), "input_ids": [4, 5, 11]}, case(1)], damage=damage)
        self.assertEqual(set(report["issues"]), {"0"})
        self.assertEqual(len(traces), 2)
        self.assertEqual([p.name for p in (self.root / "eng").iterdir()], ["1.safetensors"])

    def test_failed_initialization_does_not_poison_next_engine(self):
        alive = [False]
        attempted = []
        dtype = torch.get_default_dtype()
        def prepare(runner):
            attempted.append(torch.get_default_dtype())
            if len(attempted) == 1:
                alive[0] = True
                torch.set_default_dtype(torch.float64)
                raise RuntimeError("初始化中断")
            if alive[0]:
                raise RuntimeError("上一次初始化留下了进程组")
        def destroy():
            alive[0] = False
        try:
            with patch("torch.distributed.is_initialized", side_effect=lambda: alive[0]), \
                    patch("torch.distributed.destroy_process_group", side_effect=destroy):
                report, _ = self.engine([case(0), case(1)], prepare=prepare)
        finally:
            torch.set_default_dtype(dtype)
        self.assertEqual(set(report["issues"]), {"0"})
        self.assertEqual(attempted, [dtype, dtype])

    def test_four_disabled_pairs_collect_old_runner_before_emptying_allocator_and_resetting_peak(self):
        old = []
        events = []
        def empty():
            events.append(("empty", sum(ref() is not None for ref in old)))
        def reset(device=0):
            events.append(("reset", device))
        def prepare(runner):
            events.append(("build", len(old)))
            # 模拟模块、权重装载器及 runner 持有的引用环。
            runner.cycle = runner
            old.append(weakref.ref(runner))
        with patch("torch.cuda.is_initialized", return_value=True), \
                patch("torch.cuda.empty_cache", side_effect=empty), \
                patch("torch.cuda.reset_peak_memory_stats", side_effect=reset):
            report, _ = self.engine([case(i) for i in range(4)], disabled=True, prepare=prepare)
        self.assertEqual(report["hits"], {str(i): 0 for i in range(4)})
        self.assertTrue(all("实际历史 0" in report["issues"][str(i)] for i in range(4)))
        expected = []
        for i in range(4):
            expected.extend([("empty", 0), ("reset", 0), ("build", i)])
        self.assertEqual(events, expected + [("empty", 0), ("reset", 0)])

    def test_negative_state_or_kv_budget_is_a_runtime_failure_and_destroys_owned_group(self):
        faults = (ValueError("请求状态需要 32 字节，显存预算只剩 -7130317 字节"),
                  ValueError("单个 KV 块需要 32768 字节，显存预算只剩 -349420 字节"),
                  torch.OutOfMemoryError("分配失败"))
        for fault in faults:
            alive = [False]
            dtype, device = torch.get_default_dtype(), torch.get_default_device()
            def fail(runner):
                alive[0] = True
                torch.set_default_dtype(torch.float64)
                torch.set_default_device("meta")
                raise fault
            try:
                with self.subTest(fault=fault), patch("torch.distributed.is_initialized", side_effect=lambda: alive[0]), \
                        patch("torch.distributed.destroy_process_group", side_effect=lambda: alive.clear()) as destroy:
                    report, traces = self.engine([case(0), case(1)], prepare=fail)
                    self.assertFalse(report["ok"])
                    self.assertEqual((report["stage"], report["outcome"]), ("runtime", "evaluation_error"))
                    self.assertIn(str(fault), report["error"])
                    self.assertNotIn("issues", report)
                    self.assertEqual(len(traces), 1)
                    destroy.assert_called_once()
                    self.assertEqual((torch.get_default_dtype(), torch.get_default_device()), (dtype, device))
            finally:
                torch.set_default_dtype(dtype)
                torch.set_default_device(device)

    def test_existing_process_group_is_preserved_and_reported_as_runtime(self):
        with patch("torch.distributed.is_initialized", return_value=True), \
                patch("torch.distributed.destroy_process_group") as destroy:
            report, traces = self.engine([case(0)])
        self.assertEqual(report.get("outcome"), "evaluation_error")
        self.assertEqual(traces, [])
        destroy.assert_not_called()

    def test_allocator_cleanup_error_is_a_runtime_failure_before_construction(self):
        with patch("torch.cuda.is_initialized", return_value=True), \
                patch("torch.cuda.empty_cache", side_effect=[RuntimeError("清理 allocator 失败"), None]), \
                patch("torch.cuda.reset_peak_memory_stats"):
            report, builds = self.engine([case(0)])
        self.assertEqual(report.get("outcome"), "evaluation_error")
        self.assertIn("清理 allocator 失败", report["error"])
        self.assertEqual(builds, [])

    def test_copy_that_shares_a_submodule_requires_fresh_engine_per_pair(self):
        class Opaque(torch.nn.Module):
            def __deepcopy__(self, memo):
                return self
        report, traces = self.engine([case(0), case(1)], prepare=lambda r: r.model.add_module("opaque", Opaque()))
        self.assertEqual(report["issues"], {})
        self.assertEqual(len(traces), 2)

    def test_next_pair_preserves_unwritten_physical_slot_and_starts_a_at_zero(self):
        starts = []
        def prepare(runner):
            spare = runner.kv_cache[0, 0, -1, -1, 0, 0]
            spare.fill_(13)
            def watch(module, args):
                ctx = get_context()
                pos = args[1][0].item()
                if pos == 0:
                    starts.append((int(ctx.cu_seqlens_k[-1] - ctx.cu_seqlens_q[-1]), spare.item()))
                if pos == 274:
                    self.assertNotIn(7, ctx.block_tables[0].tolist())
                    spare.fill_(41)
            runner.model.register_forward_pre_hook(watch)
        report, traces = self.engine([case(0), case(1)], prepare=prepare)
        self.assertEqual(report["issues"], {})
        self.assertEqual(len(traces), 1)
        self.assertEqual(starts, [(0, 13), (0, 41)])

    def test_engine_marks_first_nonfinite_without_hf_and_retains_other_steps_for_tv(self):
        def corrupt(module, scores):
            token = scores[0].argmax().item()
            if token in (6, 8):
                scores[0, 0] = float("nan") if token == 6 else float("inf")
            return scores
        with patch.object(Candidate, "compute_logits", corrupt):
            report, _ = self.engine([case(1)])
        self.assertFalse(any((self.root / "ref").iterdir()))
        self.assertEqual(report["hits"], {"1": 256})
        self.assertIn("step=0", report["issues"]["1"])
        self.assertEqual(report["nonfinite_steps"], {"1": [0, 7, 9]})
        save_file({"prefix": torch.zeros(17, 32)}, self.root / "ref/1.safetensors")
        row, = prefix_tv.score([case(1)])["rows"]
        self.assertEqual([i for i, tv in enumerate(row["tv"]) if tv is None], [0, 7, 9])
        self.assertTrue(all(tv > 0 for tv in row["tv"] if tv is not None))

    def reference(self, model, cases, **options):
        with patch.object(evaluate, "load_reference_model", return_value=model), \
                patch.object(prefix_tv, "RESULT", self.root / "ref"), torch.inference_mode():
            return prefix_tv.reference(cases, **options)

    def test_both_workers_deliver_original_case_and_complete_scores_to_custom_writer(self):
        cases = [case(3), case(4)]
        for worker in ("engine", "reference"):
            received = []
            def writer(c, tensors):
                received.append((c, tensors))
            if worker == "engine":
                reply, _ = self.engine(cases, save_scores=writer)
            else:
                reply = self.reference(LlamaForCausalLM(self.config).eval(), cases, save_scores=writer)
            with self.subTest(worker=worker):
                self.assertEqual(reply["issues"], {})
                self.assertEqual(len(received), 2)
                for (actual_case, tensors), expected in zip(received, cases, strict=True):
                    self.assertIs(actual_case, expected)
                    self.assertEqual(set(tensors), {"prefix"})
                    self.assertEqual(tensors["prefix"].shape, (17, 32))
                self.assertFalse(any((self.root / ("eng" if worker == "engine" else "ref")).iterdir()))

    def test_artifact_io_failure_is_not_a_candidate_issue(self):
        def fail(case, tensors):
            raise OSError("产物绑定失败")
        report, _ = self.engine([case(0)], save_scores=fail)
        self.assertEqual(report.get("outcome"), "evaluation_error")
        self.assertIn("产物绑定失败", report["error"])
        self.assertNotIn("issues", report)

    def test_hf_restores_p_after_a_and_scores_only_target_history(self):
        model = LlamaForCausalLM(self.config).eval()
        c = case(4)
        events = []
        def observe(module, args, kwargs):
            cache = kwargs.get("past_key_values")
            events.append((kwargs["input_ids"].tolist()[0], 0 if cache is None else int(cache.get_seq_length())))
        with model.register_forward_pre_hook(observe, with_kwargs=True):
            report = self.reference(model, [c])
        self.assertEqual(report, dict(ok=True, hits={"4": 256}, issues={}))
        self.assertEqual(events[:3], [(c["prefix_ids"], 0), (c["source_suffix_ids"], 256), (c["input_ids"], 256)])
        self.assertEqual(events[3:], [([t], 259 + i) for i, t in enumerate(c["forced_ids"])])
        with torch.inference_mode():
            past = model(torch.tensor([c["prefix_ids"]]), use_cache=True).past_key_values
            expected = []
            for ids in [c["input_ids"], *([t] for t in c["forced_ids"])]:
                out = model(torch.tensor([ids]), past_key_values=past, use_cache=True)
                past = out.past_key_values
                expected.append(out.logits[0, -1])
        actual = load_file(self.root / "ref/4.safetensors")["prefix"]
        torch.testing.assert_close(actual, torch.stack(expected), atol=1e-6, rtol=1e-5)

    def test_hf_refuses_module_managed_history_and_unknown_cache(self):
        for unknown in (True, False):
            model = LlamaForCausalLM(self.config).eval()
            def alter(module, args, output):
                if unknown:
                    output.past_key_values.extra_history = [1]
                else:
                    module.other_keys = output.logits.detach()
            with self.subTest(unknown=unknown), model.register_forward_hook(alter):
                report = self.reference(model, [case(0), case(1)])
                self.assertEqual(set(report["issues"]), {"0", "1"})
                self.assertFalse(any((self.root / "ref").iterdir()))

    def test_hf_snapshot_and_next_case_isolate_inplace_buffer_writes(self):
        model = LlamaForCausalLM(self.config).eval()
        model.register_buffer("cursor", torch.zeros((), dtype=torch.long))
        before = []
        def update(module, args, kwargs):
            before.append(module.cursor.item())
            module.cursor.add_(kwargs["input_ids"].numel())
        with model.register_forward_pre_hook(update, with_kwargs=True):
            report = self.reference(model, [case(0), case(1)])
        self.assertEqual(report["issues"], {})
        self.assertEqual(before, [0, 256, 256, *range(259, 275)] * 2)
        self.assertEqual(model.cursor.item(), 0)

    def test_hf_checks_actual_tokens_positions_and_logits_shape(self):
        for field in ("input_ids", "position_ids", "logits"):
            model = LlamaForCausalLM(self.config).eval()
            def change_input(module, args, kwargs):
                if kwargs["input_ids"].shape[-1] == 3:
                    kwargs[field].add_(1)
            def change_output(module, args, output):
                output.logits = output.logits.expand(2, -1, -1)
            handle = (model.register_forward_hook(change_output) if field == "logits"
                      else model.register_forward_pre_hook(change_input, with_kwargs=True))
            with self.subTest(field=field), handle:
                report = self.reference(model, [case(0)])
                self.assertIn("0", report["issues"])
                self.assertFalse(any((self.root / "ref").iterdir()))

    def test_invalid_case_does_not_hide_next_case(self):
        cases = [{**case(0), "input_ids": [9, 1]}, case(1)]
        report, _ = self.engine(cases)
        self.assertEqual(set(report["issues"]), {"0"})
        self.assertEqual(report["hits"].get("1"), 256)
        self.assertEqual([p.name for p in (self.root / "eng").iterdir()], ["1.safetensors"])

    def test_score_reads_only_requested_artifacts_and_preserves_nonfinite_step(self):
        actual = torch.zeros(17, 32)
        actual[1, 0] = 2
        actual[7, 8] = float("nan")
        save_file({"prefix": actual}, self.root / "eng/1.safetensors")
        save_file({"prefix": torch.zeros_like(actual)}, self.root / "ref/1.safetensors")
        result = prefix_tv.score([case(1)])
        self.assertTrue(result["ok"])
        row, = result["rows"]
        expected = [0.0] * 17
        expected[1] = math.exp(2) / (31 + math.exp(2)) - 1 / 32
        expected[7] = None
        self.assertEqual(row["id"], 1)
        self.assertAlmostEqual(row["tv"][1], expected[1], places=15)
        self.assertEqual(row["tv"][:1] + row["tv"][2:], expected[:1] + expected[2:])
        json.dumps(result, allow_nan=False)

    def test_real_qwen3_cpu_prefix_worker_and_hf_agree_for_two_pairs(self):
        from nanovllm.models import ARCH, qwen3
        from nanovllm.utils.loader import load_model
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(vocab_size=32, hidden_size=8, intermediate_size=16, head_dim=4,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                            max_position_embeddings=1024, tie_word_embeddings=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            hf = Qwen3ForCausalLM(config).eval()
        hf.save_pretrained(self.root / "model")
        cases = [case(0), {**case(1), "input_ids": [3, 1]}]

        def build(*args, **kwargs):
            llm = cpu_engine([])
            runner = llm.model_runner
            runner.model = ARCH["Qwen3ForCausalLM"](config)
            load_model(runner.model, str(self.root / "model"))
            runner.kv_cache = torch.empty(2, 1, 8, 256, 1, 4)
            attn = runner.model.model.layers[0].self_attn.attn
            attn.k_cache, attn.v_cache = runner.kv_cache[:, 0].unbind()
            return llm

        with patch.dict(ARCH), patch("nanovllm.LLM", side_effect=build) as loads, \
                patch("torch.distributed.get_rank", return_value=0), patch("torch.distributed.get_world_size", return_value=1), \
                patch.object(prefix_tv, "CANDIDATE", Path(qwen3.__file__)), \
                patch.object(prefix_tv, "RESULT", self.root / "eng"), torch.inference_mode():
            capture = prefix_tv.engine(cases)
        self.assertEqual(capture, dict(ok=True, hits={"0": 256, "1": 256}, issues={}))
        self.assertEqual(loads.call_count, 1)
        self.assertEqual(self.reference(hf, cases), capture)
        for row in prefix_tv.score(cases)["rows"]:
            self.assertEqual(len(row["tv"]), 17)
            self.assertLess(max(row["tv"]), 1e-5)
