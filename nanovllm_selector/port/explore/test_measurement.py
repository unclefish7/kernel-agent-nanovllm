"""公开 TV 面板的协议、实测边界和隔离交接回归测试。"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nanovllm_selector.port.explore.runtime import DockerRuntime, ROOT


class PublicMeasurementTests(unittest.TestCase):
    def test_threshold_history_and_missing_rows(self):
        from nanovllm_selector.port.explore.measurement import Report

        report = Report("a" * 64)
        case = dict(id=0, input_ids=[1, 2, 3, 4, 5], forced_ids=list(range(16)), corpus_limit=512,
                    context_limit=256, effective_limit=240)
        full = [0.01] * 16 + [0.0012345678901234567]
        legacy = [0, 0.02] + [0] * 15
        matched = [0, 0, 0.03] + [0] * 14
        report.add(case, [2, 3, 5], [full, legacy, matched])
        result = report.finish()
        self.assertEqual(result["scope"], "public")
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing_ids"], list(range(1, 100)))
        row, = result["rows"]
        self.assertEqual(row["over"], ["0" * 17, "01" + "0" * 15, "001" + "0" * 14])
        self.assertEqual(row["tv"], [full, legacy, matched])
        self.assertEqual(result["first_exceedance"]["step"], 1)
        self.assertEqual(row["first_exceedance"]["column"], "chunk_vs_hf_full")
        self.assertEqual((row["input_length"], row["corpus_limit"], row["effective_limit"]), (5, 512, 240))
        self.assertEqual(result["replay"], {**case, "chunk_ends": [2, 3, 5], "prompt_chunks": [2, 1, 2]})
        self.assertIsNone(result["summary"]["legacy"]["meets_99_of_100"])
        self.assertEqual(result["summary"]["matched"]["passed"], 0)
        json.dumps(result, allow_nan=False)

    def test_historical_rule_and_unavailable_matched_path(self):
        from nanovllm_selector.port.explore.measurement import Report

        report = Report("a" * 64)
        for i in range(100):
            case = dict(id=i, input_ids=[1, 2], forced_ids=[0] * 16, corpus_limit=31,
                        context_limit=256, effective_limit=31)
            full = [0.0] * 17
            legacy = [0.1 if i == 7 else 0.0] + [0] * 16
            report.add(case, [1, 2], [full, legacy, None if i == 3 else full])
        result = report.finish()
        self.assertEqual(result["summary"]["legacy"], {"measured": 100, "passed": 99, "meets_99_of_100": True})
        self.assertEqual(result["missing_ids"], [3])
        self.assertIsNone(result["rows"][3]["over"][2])
        self.assertIsNone(result["rows"][0]["first_exceedance"])

    def test_nonfinite_cells_have_separate_first_event_replay_and_coverage(self):
        from nanovllm_selector.port.explore.measurement import Report

        report = Report("test")
        for i in range(100):
            case = dict(id=i, input_ids=[i, 2, 3, 4, 5], forced_ids=[i] * 16,
                        corpus_limit=31, effective_limit=31, context_limit=256)
            full = [0] * 17
            split = [0] * 17
            if i == 1:
                full[3] = 0.125
            if i == 3:
                split[1] = None
            report.add(case, [2, 3, 5], [full, split, split])
        result = json.loads(json.dumps(report.finish(), allow_nan=False))
        row = result["rows"][3]
        self.assertEqual(row["over"], ["0" * 17, "0?" + "0" * 15, "0?" + "0" * 15])
        self.assertIsNone(row["first_exceedance"])
        self.assertEqual(row["first_anomaly"], dict(step=1, column="chunk_vs_hf_full", kind="nonfinite_logits"))
        self.assertEqual(result["first_anomaly"], {"id": 3, **row["first_anomaly"]})
        self.assertEqual(result["first_exceedance"], dict(id=1, step=3, column="full_vs_hf_full", tv=0.125))
        self.assertEqual(result["replay"]["id"], 1)
        self.assertEqual(result["anomaly_replay"]["input_ids"], [3, 2, 3, 4, 5])
        self.assertEqual(result["anomaly_replay"]["forced_ids"], [3] * 16)
        self.assertEqual(result["anomaly_replay"]["prompt_chunks"], [2, 1, 2])
        self.assertEqual(result["missing_ids"], [3])
        self.assertEqual(result["completed"], 99)
        self.assertEqual(result["summary"]["full"], {"measured": 100, "passed": 99, "meets_99_of_100": True})
        for name in ("legacy", "matched"):
            self.assertEqual(result["summary"][name], {"measured": 99, "passed": 98, "meets_99_of_100": None})

    def test_hf_budget_leaves_exactly_sixteen_positions_for_scoring(self):
        from nanovllm_selector.port.explore.measurement import prompt_limit

        self.assertEqual(prompt_limit(384, 256), 240)
        self.assertEqual(prompt_limit(65, 256), 65)
        self.assertEqual(prompt_limit(512, 18), 2)
        with self.assertRaises(ValueError):
            prompt_limit(512, 17)

    def test_frozen_corpus_checked_against_tracked_manifest(self):
        from nanovllm_selector.port.explore.measurement import load_panel

        folder = ROOT / "nanovllm_selector/outputs/tv_panel_100"
        panel = load_panel(folder)
        self.assertEqual([r["id"] for r in panel], list(range(100)))
        self.assertEqual(len({r["text"] for r in panel}), 100)
        with TemporaryDirectory(dir=ROOT / "tmp") as temp:
            copy_dir = Path(temp)
            (copy_dir / "protocol.json").write_bytes((folder / "protocol.json").read_bytes())
            panel[39]["text"] += "changed"
            (copy_dir / "panel.local.json").write_text(json.dumps(panel))
            with self.assertRaisesRegex(ValueError, "39"):
                load_panel(copy_dir)

    def test_adjacent_fp64_values_survive_json_and_first_order_breaks_ties(self):
        from nanovllm_selector.port.explore.measurement import Report

        report = Report("a" * 64)
        above = math.nextafter(0.01, 1)
        below = math.nextafter(0.01, 0)
        case = dict(id=5, input_ids=[1, 2], forced_ids=[1] * 16, corpus_limit=31, effective_limit=31,
                    context_limit=256)
        report.add(case, [1, 2], [[below] + [above] * 16, [above] * 17, [above] * 17])
        report.add({**case, "id": 7}, [1, 2], [[above] * 17] * 3)
        result = json.loads(json.dumps(report.finish(), allow_nan=False))
        self.assertEqual(result["first_exceedance"], dict(id=5, step=0, column="chunk_vs_hf_full", tv=above))
        self.assertEqual(result["rows"][1]["first_exceedance"]["column"], "full_vs_hf_full")
        self.assertEqual(result["rows"][0]["tv"][0][:2], [below, above])
        self.assertEqual(result["rows"][0]["over"][0], "0" + "1" * 16)

    def test_historical_qwen3_full_panel_keeps_100_full_and_21_legacy(self):
        from itertools import accumulate
        from nanovllm_selector.port.explore.measurement import PANEL, Report

        report = Report("fixture")
        for path in sorted((PANEL / "qwen3").glob("[0-9]*.json")):
            archive = json.loads(path.read_bytes())
            for old, scores in zip(archive["cases"], archive["rows"], strict=True):
                i = old["id"]
                case = dict(id=i, input_ids=old["prompt"], forced_ids=old["continuation"],
                            corpus_limit=512, effective_limit=512, context_limit=40960)
                ends = list(accumulate(archive["plans"][str(i)]["chunk"]))
                report.add(case, ends, [scores["full"]["tv"], scores["chunk"]["tv"], None])
        result = report.finish()
        self.assertEqual(result["summary"]["full"], {"measured": 100, "passed": 100, "meets_99_of_100": True})
        self.assertEqual(result["summary"]["legacy"], {"measured": 100, "passed": 21, "meets_99_of_100": False})
        self.assertEqual(result["summary"]["matched"], {"measured": 0, "passed": 0, "meets_99_of_100": None})

    def test_batch_fits_even_for_wide_vocab_and_fp32(self):
        from nanovllm_selector.port.explore.measurement import batch_size
        from nanovllm_selector.port.explore.runtime import MAX_ARTIFACT_BYTES

        for vocab in (64, 151936, 300000, 1000000):
            n = batch_size(vocab)
            self.assertGreaterEqual(n, 1)
            self.assertLessEqual(n * (2 * 17 * vocab * 4 + 4096), MAX_ARTIFACT_BYTES)

    def test_real_partition_validation_accepts_unequal_widths(self):
        from nanovllm_selector.port.explore.measurement import check_ends

        check_ends([2, 3, 5], 5)
        for invalid in ([5], [3, 3, 5], [True, 3, 5], [3, 4], [1, 5]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check_ends(invalid, 5)

    def test_runtime_isolates_stages_and_keeps_completed_batch_on_failure(self):
        with TemporaryDirectory(dir=ROOT / "tmp") as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text('{"vocab_size":128}')
            (model / "model.safetensors").write_bytes(b"fixture")
            candidate = root / "test.py"
            candidate.write_text("raise Exception('宿主不能执行候选')")
            runtime = DockerRuntime(model, root / "results", image="test-worker")
            calls = []

            def invoke(job, command, *, request, mounts=(), scratch=None, collect=None):
                mode = command[-1]
                calls.append((mode, {dest for _, dest in mounts}))
                if len(calls) == 5:
                    raise TimeoutError("测试超时")
                if collect:
                    collect.mkdir()
                    (collect / "0.safetensors").write_bytes(b"fixture")
                if mode == "reference":
                    return dict(ok=True, reference={}, cases=[dict(id=0, input_ids=[1, 2, 3], forced_ids=[2] * 16,
                                                     corpus_limit=512, context_limit=256, effective_limit=240)])
                if mode == "engine":
                    return dict(ok=True, chunk_ends=[[1, 3]])
                self.assertEqual(request[0]["chunk_ends"], [1, 3])
                if mode == "chunk_reference":
                    return dict(ok=True, issues={})
                return dict(ok=True, rows=[dict(id=0, tv=[[0] * 17] * 3)])

            with patch.object(runtime, "_invoke", side_effect=invoke), patch(
                    "nanovllm_selector.port.explore.measurement.batch_size", return_value=1):
                self.assertTrue(hasattr(runtime, "public_errors"), "DockerRuntime 缺少公开测量入口")
                result = runtime.public_errors(candidate)
            self.assertEqual(calls[:4], [("reference", set()), ("engine", {"/candidate.py"}),
                                         ("chunk_reference", set()), ("score", {"/ref", "/eng", "/chunk"})])
            self.assertEqual(result["candidate_sha256"], hashlib.sha256(candidate.read_bytes()).hexdigest())
            self.assertEqual((result["complete"], result["completed"]), (False, 1))
            self.assertIn("超时", result["error"])
            self.assertEqual(list(runtime.out_dir.iterdir()), [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "需要 PyTorch")
    def test_full_vocabulary_fp64_tv_and_nonfinite(self):
        import torch
        from nanovllm_selector.port.explore.measurement import distances

        a = torch.tensor([[0., 0., 0.]] * 17)
        b = torch.tensor([[0., 0., 1.]] * 17)
        expected = math.e / (2 + math.e) - 1 / 3
        original = distances(a, b, 3)
        self.assertAlmostEqual(original[0], expected, places=14)
        a[1, 0], a[2, 1], a[15, 2] = float("nan"), -float("inf"), float("inf")
        mixed = distances(a, b, 3)
        self.assertEqual(mixed, [None if i in (1, 2, 15) else v for i, v in enumerate(original)])
        self.assertEqual(distances(torch.full_like(a, float("nan")), b, 3), [None] * 17)
        b[2, 1] = float("nan")
        with self.assertRaises(ValueError):
            distances(a, b, 3)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "需要 PyTorch")
    def test_score_keeps_other_paths_and_next_prompt_when_one_step_is_invalid(self):
        import torch
        from nanovllm_selector.port.explore.measurement import score

        good = torch.zeros((17, 3))
        chunk = good.clone()
        chunk[1, 0] = float("nan")
        chunk[2, 1] = 1
        def tensors(path):
            if path.startswith("/eng/"):
                return {"full": good, "chunk": chunk if path.endswith("/0.safetensors") else good}
            return {"full" if path.startswith("/ref/") else "chunk": good}
        with patch.object(Path, "read_bytes", return_value=b'{"vocab_size":3}'), \
                patch("safetensors.torch.load_file", side_effect=tensors):
            rows = score([{"id": 0}, {"id": 1}])["rows"]
        self.assertEqual(rows[0]["tv"][0], [0] * 17)
        for vector in rows[0]["tv"][1:]:
            self.assertIsNone(vector[1])
            self.assertGreater(vector[2], 0.01)
            self.assertEqual(vector[3:], [0] * 14)
        self.assertEqual(rows[0]["chunk_equal_logits"], "1?0" + "1" * 14)
        self.assertEqual(rows[1]["tv"], [[0] * 17] * 3)
        json.dumps(rows, allow_nan=False)

    @unittest.skipUnless(importlib.util.find_spec("nanovllm") and importlib.util.find_spec("torch"),
                         "需要 nano-vLLM 和 PyTorch")
    def test_engine_captures_later_forced_steps_after_nonfinite_decode(self):
        from types import SimpleNamespace
        import torch
        from nanovllm.utils.context import set_context, reset_context
        from nanovllm_selector.port.explore.measurement import engine_path

        class Scores(torch.nn.Module):
            def forward(self, ids, positions):
                # 提示有三个 token。只损坏消费第一个续词后的分数。
                return torch.tensor([[0., float("nan") if positions[-1].item() == 3 else 1.]])

        class Greedy(torch.nn.Module):
            def forward(self, logits):
                return logits.argmax(-1)

        runner = SimpleNamespace(model=Scores(), sampler=Greedy())

        def generate(prompts, params, *, use_tqdm):
            prompt, = prompts
            generated = []
            for step in range(params.max_tokens):
                if step == 0:
                    ids, positions = torch.tensor(prompt), torch.arange(len(prompt))
                    set_context(True, cu_seqlens_q_list=[0, len(prompt)], cu_seqlens_k_list=[0, len(prompt)])
                else:
                    ids, positions = torch.tensor(generated[-1:]), torch.tensor([len(prompt) + step - 1])
                    set_context(False, context_lens_list=[len(prompt) + step])
                generated.append(runner.sampler(runner.model(ids, positions)).item())
            return [{"token_ids": generated}]

        self.addCleanup(reset_context)
        engine = SimpleNamespace(model_runner=runner, scheduler=SimpleNamespace(), generate=generate)
        case = dict(input_ids=[1, 0, 1], forced_ids=[0, 1] * 8)
        scores, ends = engine_path(engine, case, 3, 2)
        self.assertEqual(ends, [3])
        self.assertEqual(torch.isfinite(scores).all(-1).tolist(), [True, False] + [True] * 15)

    @unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
                         "需要 Transformers 和 PyTorch")
    def test_native_hf_truncates_then_replays_uneven_chunks_and_forced_tokens(self):
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        from nanovllm_selector.port.explore.measurement import reference, hf_chunk

        with TemporaryDirectory(dir=ROOT / "tmp") as temp, torch.inference_mode():
            folder = Path(temp)
            tokenizer = Tokenizer(models.WordLevel({"?": 0, "word": 1}, unk_token="?"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="?").save_pretrained(folder)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=8, intermediate_size=16,
                                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                     max_position_embeddings=256)).eval()
            with patch("nanovllm_selector.port.evaluate.load_reference_model", return_value=model):
                data = reference([dict(id=17, text="word " * 400, limit=384)], model_dir=folder, result_dir=folder)
            case, = data["cases"]
            self.assertEqual((len(case["input_ids"]), case["effective_limit"], case["context_limit"]), (240, 240, 256))
            full = load_file(folder / "17.safetensors")["full"]
            self.assertEqual(case["forced_ids"], full.argmax(-1)[:-1].tolist())
            case["chunk_ends"] = [64, 110, 172, 231, 240]
            history = []
            def observe(module, args, kwargs):
                history.append(kwargs["input_ids"][0].tolist())
            with model.register_forward_pre_hook(observe, with_kwargs=True):
                chunk = hf_chunk(model, case)
            self.assertEqual([len(ids) for ids in history], [64, 46, 62, 59, 9] + [1] * 16)
            self.assertEqual(sum(history, []), case["input_ids"] + case["forced_ids"])
            self.assertEqual(chunk.shape, (17, 8))
