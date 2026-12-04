"""验证 TV 冻结语料、worker 隔离和上下文边界，均可离线运行。"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from . import tv_cases


class TVCaseTests(unittest.TestCase):
    def test_public_matches_every_historical_manifest_entry(self):
        folder = Path(__file__).resolve().parents[2] / "outputs/tv_panel_100"
        manifest = json.loads((folder / "protocol.json").read_bytes())["prompts"]
        for case, old in zip(tv_cases.load_cases("public"), manifest, strict=True):
            with self.subTest(id=old["id"]):
                self.assertEqual((case["id"], case["limit"]), (old["id"], old["limit"]))
                self.assertEqual(hashlib.sha256(case["text"].encode()).hexdigest(), old["text_sha256"])

    def test_corpora_are_disjoint_and_load_fresh_records(self):
        seen = set()
        for scope in ("public", "holdout"):
            rows = tv_cases.load_cases(scope)
            self.assertEqual([r["id"] for r in rows], list(range(100)))
            self.assertGreater(len({r["limit"] for r in rows}), 1)
            for row in rows:
                self.assertGreaterEqual(row["limit"], 2)
                self.assertTrue(row["text"].strip())
                self.assertNotIn(row["text"], seen)
                seen.add(row["text"])
            rows[0]["text"] = ""
            self.assertTrue(tv_cases.load_cases(scope)[0]["text"])

    def test_all_token_samples_are_isolated_even_in_a_binary_vocabulary(self):
        for vocab in (2, 3, 32000):
            sequences = {key: set() for key in ("prefix_ids", "forced_ids", "source_suffix_ids")}
            for scope in ("public", "holdout"):
                for i in range(100):
                    case = tv_cases.make_case(scope, i, [i % vocab, 0], vocab, 512)
                    with self.subTest(scope=scope, id=i, vocab=vocab):
                        self.assertNotEqual(case["source_suffix_ids"][0], case["input_ids"][0])
                        self.assertTrue(case["prefix_available"])
                        for key, size in (("prefix_ids", 256), ("forced_ids", 16), ("source_suffix_ids", 16)):
                            ids = tuple(case[key])
                            self.assertEqual(len(ids), size)
                            self.assertTrue(all(0 <= token < vocab for token in ids))
                            self.assertNotIn(ids, sequences[key])
                            sequences[key].add(ids)

    def test_prefix_budget_never_changes_base_or_frozen_streams(self):
        original = list(range(65))
        exact = tv_cases.make_case("public", 43, original, 128, 337)
        self.assertTrue(exact["prefix_available"])
        self.assertEqual(exact["input_ids"], original)
        for context, suffix_len in ((337, 65), (336, 64), (280, 8), (274, 2), (273, 0),
                                    (272, 0), (256, 0), (81, 0), (80, 0), (18, 0)):
            with self.subTest(context=context):
                case = tv_cases.make_case("public", 43, original, 128, context)
                self.assertEqual(case["prefix_available"], suffix_len >= 2)
                self.assertEqual(case["target_suffix_ids"], original[:suffix_len])
                self.assertEqual(case["input_ids"], original[:context - 16])
                if suffix_len:
                    p, x, y = (case[k] for k in ("prefix_ids", "source_suffix_ids", "target_suffix_ids"))
                    self.assertNotEqual(x[0], y[0])
                    self.assertLessEqual(len(p + x), context)
                    self.assertLessEqual(len(p + y + case["forced_ids"]), context)
                for key in ("prefix_ids", "forced_ids", "source_suffix_ids"):
                    self.assertEqual(case[key], exact[key])
        self.assertEqual(original, list(range(65)))

    def test_full_base_budget_and_prefix_suffix_can_both_be_used(self):
        case = tv_cases.make_case("holdout", 69, list(range(384)), 512, 384)
        self.assertEqual(case["input_ids"], list(range(368)))
        self.assertEqual(case["target_suffix_ids"], list(range(112)))
        self.assertTrue(case["prefix_available"])

    def test_observed_checkpoint_hits_prevent_a_prefix_waiver(self):
        archive = Path(__file__).resolve().parents[2] / "outputs"
        baseline = "explore_baselines_20261125"
        for evidence in ("glm5_dsa_tiny/tv_cold/session/attempt_9.report.json",
                         f"{baseline}/qwen3/attempt_1.report.json",
                         f"{baseline}/llama/attempt_1.report.json",
                         f"{baseline}/minicpm5/attempt_1.report.json",
                         "deepseek_v3_tiny/verified/attempt_1.report.json"):
            with self.subTest(evidence=evidence):
                report = json.loads((archive / evidence).read_bytes())
                self.assertTrue(report["prefix_reuse"]["enabled"])
                self.assertGreaterEqual(max(report["cached_prefix_tokens"]), 256)
                checkpoint = report["checkpoint_sha256"]
                tv_cases.validate_prefix_limitation(checkpoint, None)
                limitation = dict(checkpoint_sha256=checkpoint, reason="本次没有命中", evidence="候选报告")
                with self.assertRaises(ValueError) as exc:
                    tv_cases.validate_prefix_limitation(checkpoint, limitation)
                self.assertIn(evidence, str(exc.exception))

    def test_unlisted_checkpoint_can_only_use_its_own_limitation(self):
        unknown = "0" * 64
        limitation = dict(checkpoint_sha256=unknown, reason="无法恢复请求状态", evidence="宿主实验")
        tv_cases.validate_prefix_limitation(unknown, limitation)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            tv_cases.validate_prefix_limitation("1" * 64, limitation)

    def test_tokens_do_not_depend_on_call_order_or_candidates(self):
        args = ("holdout", 37, [6, 4, 1], 13, 512)
        first = tv_cases.make_case(*args)
        tv_cases.make_case("public", 0, [0, 0], 2, 18)
        first["forced_ids"].clear()
        again = tv_cases.make_case(*args)
        self.assertEqual(again, tv_cases.make_case(*args))
        changed = tv_cases.make_case("holdout", 37, [10, 7, 7], 13, 999)
        for key in ("forced_ids", "prefix_ids"):
            self.assertEqual(again[key], changed[key])

    def test_frozen_token_recipe_for_all_200_cases(self):
        streams = []
        for scope in ("public", "holdout"):
            for i in range(100):
                case = tv_cases.make_case(scope, i, [6, 4, 1], 32000, 512)
                streams.append([case[k] for k in ("forced_ids", "prefix_ids", "source_suffix_ids")])
        data = json.dumps(streams, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "6690592a01b6a38d643fd880706b23af3c014d4379abf860073facbcd9be5eb0")

    def test_worker_requires_only_source_and_host_reads_only_selected_corpus(self):
        # 在虚拟 worker 路径执行源码，随后允许宿主逐个读取指定语料。
        code = """
import gzip, hashlib, json, pathlib, struct, sys
from pathlib import Path
path = Path(sys.argv[1])
source = path.read_bytes()
allowed = None
def deny_reads(event, args):
    if event == 'open' and args[0] != allowed:
        raise AssertionError(args[0])
sys.addaudithook(deny_reads)
module = {'__name__': 'tv_cases', '__file__': '/worker/tv_cases.py'}
exec(compile(source, module['__file__'], 'exec'), module)
for scope in ('public', 'holdout'):
    assert len(module['make_case'](scope, 37, [1, 0], 2, 18)['forced_ids']) == 16
module['__file__'] = str(path)
for scope in ('public', 'holdout'):
    allowed = str(path.with_name(f'tv_{scope}.jsonl.gz'))
    cases = module['load_cases'](scope)
    data = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + chr(10)
                   for r in cases).encode()
    assert hashlib.sha256(data).hexdigest() == module['corpus_digest'](scope)
"""
        subprocess.run([sys.executable, "-IB", "-c", code, tv_cases.__file__], check=True)

    def test_invalid_scope_or_impossible_base_fails_explicitly(self):
        for fn in (tv_cases.load_cases, tv_cases.corpus_digest):
            with self.assertRaises(ValueError):
                fn("other")
        for args in (("other", 0, [0, 1], 2, 512), ("public", 100, [0, 1], 2, 512),
                     ("public", 0, [0], 2, 512), ("public", 0, [0, 2], 2, 512),
                     ("public", 0, [0, 0], 1, 512), ("public", 0, [0, 1], 2, 17)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                tv_cases.make_case(*args)
