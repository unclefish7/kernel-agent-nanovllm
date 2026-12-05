"""正式 TV 验收必须保留能力覆盖，并独立处理质量和硬错误。"""

import math
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import tv_acceptance as tv


class AcceptanceTests(unittest.TestCase):
    def table(self, *, prefix=True):
        table = tv.Acceptance("public", test_prefix=prefix)
        for i in range(100):
            case = dict(id=i, input_ids=[2, 3], forced_ids=list(range(16)),
                        prefix_ids=[7] * 256, source_suffix_ids=[4, 5], chunk_ends=[1, 2])
            row = table.record(case)
            for path in table.paths:
                table.scores(row, path, [0.0] * 17)
            if prefix:
                row["prefix_hit"] = 256
        return table

    def test_low_quality_rate_can_pass_and_threshold_is_inclusive(self):
        t = self.table()
        for row in t.rows:
            t.scores(row, "chunk", [0.1] + [0.01] * 16)
        r = t.finish()
        self.assertTrue(r["ok"])
        self.assertEqual(r["summary"]["base"]["passed"], 0)
        self.assertEqual(r["summary"]["prefix"]["passed"], 100)
        self.assertEqual(r["quality_rank"], [0, 0.5, -0.1])
        self.assertEqual(r["replay"]["id"], 0)
        self.assertIsNone(r["first_severe"])

    def test_one_severe_step_fails_and_returns_its_replay(self):
        t = self.table(prefix=False)
        t.scores(t.rows[1], "full", [0.03] * 17)
        t.scores(t.rows[95], "chunk", [0.0] * 16 + [math.nextafter(0.1, 1)])
        r = t.finish()
        self.assertFalse(r["ok"])
        self.assertEqual(r["outcome"], "candidate_failed")
        self.assertEqual((r["first_severe"]["id"], r["first_severe"]["step"]), (95, 16))
        self.assertEqual(r["severe_replay"]["id"], 95)

    def test_reference_gap_is_not_candidate_failure_or_a_smaller_denominator(self):
        t = self.table()
        t.rows[1]["tv"]["chunk"] = None
        t.issue(t.rows[1], "chunk", "reference", "无法恢复状态")
        r = t.finish()
        self.assertEqual(r["outcome"], "reference_unreliable")
        self.assertEqual((r["summary"]["base"]["measured"], r["summary"]["base"]["total"]), (99, 100))
        self.assertEqual(r["summary"]["base"]["outcome"], "reference_unreliable")
        self.assertEqual(r["summary"]["prefix"]["outcome"], "passed")
        self.assertFalse(r["ok"])

    def test_nonfinite_base_step_remains_fatal_but_prefix_miss_is_separate(self):
        for fault in ("miss", "nan"):
            with self.subTest(fault=fault):
                t = self.table()
                if fault == "miss":
                    t.rows[27]["prefix_hit"] = 0
                else:
                    t.scores(t.rows[27], "chunk", [0] * 16 + [None])
                r = t.finish()
                self.assertEqual(r["ok"], fault == "miss")
                self.assertEqual(r["outcome"], "passed" if fault == "miss" else "candidate_failed")
                self.assertEqual(r["summary"]["prefix" if fault == "miss" else "base"]["outcome"], "candidate_failed")
                result = r["prefix_certification"] if fault == "miss" else r
                self.assertEqual(result["hard_replay"]["id"], 27)

    def test_prefix_problems_never_change_base_verdict_or_rank(self):
        for fault, expected in (("reference", "reference_unreliable"), ("severe", "candidate_failed"),
                                ("nonfinite", "candidate_failed"), ("evaluation", "evaluation_error")):
            with self.subTest(fault=fault):
                t = self.table()
                row = t.rows[9]
                if fault in ("reference", "evaluation"):
                    row["tv"]["prefix"] = None
                    t.issue(row, "prefix", fault, "前缀测量无结果")
                else:
                    t.scores(row, "prefix", [0] * 16 + [0.2 if fault == "severe" else None])
                r = t.finish()
                self.assertTrue(r["ok"])
                self.assertEqual(r["quality_rank"], [1, 1, 0])
                self.assertEqual(r["prefix_certification"]["outcome"], expected)
                self.assertIsNone(r["first_hard_error"])
                self.assertIsNone(r["first_reference_error"])

    def test_prefix_worker_failure_preserves_base_scores_and_engine_hit(self):
        from types import SimpleNamespace
        from .tv_cases import make_case

        case = make_case("public", 0, [2, 3], 16, 2048)
        case.update(chunk_ends=[1, 2], corpus_limit=8, effective_limit=8, context_limit=2048)
        row = {"id": 0, "tv": {"full": [0.] * 17, "chunk": [0.] * 17}, "nonfinite_steps": {}}
        responses = iter([
            dict(ok=True, cases=[case], issues={}, reference={}, receipts={}),
            dict(ok=True, chunk_ends=[[1, 2]], receipts={}),
            dict(ok=True, rows=[row]),
            dict(ok=True, issues={}, hits={"0": 256}, receipts={}),
            dict(ok=False, stage="runtime", outcome="evaluation_error", error="worker 超时"),
        ])
        runtime = SimpleNamespace(_invoke=lambda *args, **kw: next(responses))
        table = tv.Acceptance("public", test_prefix=True)
        job = Path("unused")
        with patch.object(tv, "verify"):
            _, receipts = tv._batch(runtime, job, job / "candidate", [dict(id=0, limit=8)], 16, table, "x", "y")
        self.assertIn("prefix_engine", receipts)
        self.assertNotIn("prefix_reference", receipts)
        result = table.finish()
        self.assertEqual(result["summary"]["base"]["measured"], 1)
        self.assertIsNone(result["first_evaluation_error"])
        separate = result["prefix_certification"]
        self.assertEqual((separate["outcome"], separate["hits"]), ("evaluation_error", 1))
        self.assertIn("worker 超时", separate["error"])

    def test_incomplete_sample_ids_cannot_certify(self):
        t = self.table()
        t.rows.pop()
        self.assertFalse(t.finish()["ok"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "需要 PyTorch")
    def test_candidate_is_checked_even_when_reference_for_its_path_is_absent(self):
        import torch

        valid = torch.zeros((17, 3))
        invalid = valid.clone()
        invalid[4, 1] = float("inf")
        def tensors(path):
            if path.parent.name == "eng":
                return {"full": valid, "chunk": invalid}
            return {"full": valid}
        with patch.object(Path, "read_bytes", return_value=b'{"vocab_size":3}'), \
                patch.object(Path, "exists", return_value=True), \
                patch("safetensors.torch.load_file", side_effect=tensors):
            row, = tv.score_base([dict(id=5, paths=["full"])])["rows"]
        self.assertEqual(row["tv"], {"full": [0.0] * 17})
        self.assertEqual(row["nonfinite_steps"], {"chunk": [4]})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "需要 PyTorch")
    def test_reference_cannot_take_first_row_of_an_unexpected_batch(self):
        from types import SimpleNamespace
        import torch
        from .measurement import hf_chunk

        class Reference(torch.nn.Module):
            config = SimpleNamespace(vocab_size=3)

            def forward(self, input_ids, position_ids):
                return SimpleNamespace(logits=torch.zeros(2, input_ids.shape[-1], 3))

        def run(model, prompt, forced, *args, **kwargs):
            for step, ids in enumerate([prompt] + [[t] for t in forced]):
                start = 0 if step == 0 else len(prompt) + step - 1
                model(input_ids=torch.tensor([ids]), position_ids=torch.arange(start, start + len(ids))[None])

        case = dict(input_ids=[1, 2], forced_ids=[1] * 16, chunk_ends=[2])
        with patch("nanovllm_selector.port.explore.worker.forwards", side_effect=run), \
                self.assertRaisesRegex(ValueError, "词表"):
            hf_chunk(Reference(), case, verify_inputs=True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "需要 PyTorch")
    def test_logit_handoff_binds_case_producer_checkpoint_and_actual_bytes(self):
        import torch
        from .runtime import ROOT
        from .tv_artifacts import Capture, verify

        a, b = dict(id=0, input_ids=[2, 1]), dict(id=1, input_ids=[1, 2])
        plan = [(a, ["full"]), (b, ["full"])]
        identity = dict(phase="tv_engine", checkpoint_sha256="a" * 64, candidate_sha256="b" * 64)
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp:
            directory = Path(tmp)
            capture = Capture(directory, identity)
            for c in (a, b):
                capture.save(c, {"full": torch.ones(17, 3)})
            verify(directory, plan, capture.receipts, identity)
            for changed in (dict(phase="tv_reference"), dict(checkpoint_sha256="c" * 64),
                            dict(candidate_sha256="d" * 64)):
                with self.assertRaises(ValueError):
                    verify(directory, plan, capture.receipts, {**identity, **changed})
            with self.assertRaises(ValueError):
                verify(directory, [(dict(a, input_ids=[0, 2]), ["full"]), plan[1]], capture.receipts, identity)
            first = directory / "0.safetensors"
            first.write_bytes((directory / "1.safetensors").read_bytes())
            with self.assertRaises(ValueError):
                verify(directory, plan, capture.receipts, identity)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "需要 PyTorch")
    def test_base_reference_each_path_starts_with_its_own_module_state(self):
        from types import SimpleNamespace
        import torch

        model = torch.nn.Module()
        model.config = SimpleNamespace(vocab_size=3, max_position_embeddings=1000, _attn_implementation="eager")
        model.dtype = torch.float32
        model.register_buffer("cursor", torch.tensor(0))
        starts = []
        def run(branch, case, **kwargs):
            starts.append(branch.cursor.item())
            branch.cursor.add_(1)
            if case["id"] == 0 and len(case["chunk_ends"]) == 1:
                raise ValueError("该路径中止")
            return torch.zeros(17, 3)
        tokenizer = SimpleNamespace(encode=lambda _: [1, 2])
        with patch("nanovllm_selector.port.evaluate.load_reference_model", return_value=model), \
                patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                patch("nanovllm_selector.port.explore.measurement.hf_chunk", side_effect=run), \
                patch("safetensors.torch.save_file"):
            r = tv.prepare_reference([dict(scope="public", id=i, limit=2, text="x") for i in range(2)])
        self.assertEqual(starts, [0] * 4)
        self.assertIn("full", r["issues"]["0"])

    def test_frozen_inputs_cannot_change_across_candidates(self):
        from .runtime import ROOT
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp:
            directory = Path(tmp)
            policy = {"criterion": "matched_tv_v2"}
            cases = [{"id": 0, "forced_ids": [3]}]
            name = tv.freeze_inputs(directory, "public", policy, cases)
            self.assertEqual(tv.freeze_inputs(directory, "public", policy, cases), name)
            with self.assertRaisesRegex(ValueError, "输入"):
                tv.freeze_inputs(directory, "public", policy, [{"id": 0, "forced_ids": [4]}])
            self.assertNotEqual(tv.freeze_inputs(directory, "holdout", policy, cases), name)
