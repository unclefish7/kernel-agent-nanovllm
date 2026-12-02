"""在 CPU 和本地微型模型上验证探查 worker 的 JSON 协议与落盘证据。"""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM


WORKER = "nanovllm_selector.port.explore.worker"
PROBE = """
calls = 0

class Pair(torch.nn.Module):
    def forward(self, x, *, extra):
        x.add_(1)
        extra["state"][0].mul_(2)
        return x, extra["state"][0]

def setup(model):
    global calls
    calls += 1
    model.pair = Pair()

    def before(module, args, kwargs):
        global first
        first = kwargs["input_ids"].clone()
        x = torch.tensor([1, 2])
        extra = {"state": [torch.tensor([3])], "opaque": object()}
        module.pair(x, extra=extra)
        module.pair(x, extra=extra)
        x.zero_()
        extra["state"][0].zero_()

    model.register_forward_pre_hook(before, with_kwargs=True)

def probe(model, step, inputs, output):
    base = torch.arange(300, dtype=torch.int64).reshape(3, 100) + 2**54
    changed = base.clone()
    changed[2, 99] += 1
    return {"ids": first, "calls": torch.tensor(calls), "logits": output.logits,
            "base": base, "changed": changed, "float": base.double(),
            "bad": torch.tensor([float("inf")]), "position": (inputs["cache_position"] if "cache_position" in inputs else inputs["position_ids"][0])}
"""


def key(run_id, step, module, port, call=0):
    return dict(run_id=run_id, step=step, module=module, call=call, port=port)


class GenerationInputTests(unittest.TestCase):
    @torch.inference_mode()
    def test_unequal_chunks_and_decode_match_native_cached_forwards(self):
        from .worker import forwards

        model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=24,
                                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
        expected, seen = [], []
        cache = None
        end = 0
        for ids in ([2, 3], [4, 5, 6], [7], [8]):
            end += len(ids)
            out = model(input_ids=torch.tensor([ids]), past_key_values=cache,
                        attention_mask=torch.ones(1, end, dtype=torch.long), use_cache=True)
            cache = out.past_key_values
            expected.append(out.logits.clone())
        def record(module, args, kwargs, output):
            seen.append(output.logits.clone())
        with model.register_forward_hook(record, with_kwargs=True):
            forwards(model, [2, 3, 4, 5, 6], [7, 8], None, [], None, None, prompt_chunks=[2, 3])
        self.assertEqual(len(seen), len(expected))
        for actual, native in zip(seen, expected, strict=True):
            torch.testing.assert_close(actual, native, rtol=0, atol=0)

    @torch.inference_mode()
    def test_reference_preserves_tensor_history_owned_by_a_module(self):
        from ..evaluate import reference_trace

        config = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=24,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        model = LlamaForCausalLM(config).eval()
        def record_history(module, args, kwargs):
            ids = kwargs["input_ids"]
            past = kwargs.get("past_key_values")
            length = past.get_seq_length() if past is not None else 0
            if length:
                self.assertEqual(module.token_history.shape[1], length)
                ids = torch.cat((module.token_history, ids), dim=1)
            module.token_history = ids.clone()

        handle = model.register_forward_pre_hook(record_history, with_kwargs=True)
        self.addCleanup(handle.remove)
        info = {}
        prefill, decode = reference_trace(model, [[2, 4, 6], [2, 4, 9]], [0, 2], [7, 5], info)
        self.assertEqual([len(prefill), len(decode)], [2, 2])
        self.assertEqual(info["prefix_strategy"], "rebuild_and_step")
        self.assertEqual(info["module_state_paths"], ["token_history"])
        self.assertFalse(hasattr(model, "token_history"))

    @torch.inference_mode()
    def test_exploration_and_reference_feed_only_new_tokens_at_their_positions(self):
        from ..evaluate import _generation_steps
        from .worker import forwards

        history = [5, 2, 4, 7, 1, 3, 6]
        for path, widths in (("explore", [2, 3, 1, 1]), ("reference", [5, 1, 1])):
            with self.subTest(path=path):
                config = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=24,
                                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
                model = LlamaForCausalLM(config).eval()
                seen = []

                def check_step(_module, args, kwargs):
                    start = sum(seen)
                    width = widths[len(seen)]
                    self.assertEqual(kwargs["input_ids"].tolist(), [history[start:start + width]])
                    positions = kwargs["cache_position"] if "cache_position" in kwargs else kwargs["position_ids"][0]
                    self.assertEqual(positions.tolist(), list(range(start, start + width)))
                    seen.append(width)

                hook = model.register_forward_pre_hook(check_step, with_kwargs=True)
                try:
                    if path == "explore":
                        forwards(model, history[:5], history[5:], None, [], None, None, prompt_chunks=[2, 3])
                    else:
                        list(_generation_steps(model, history, 5, False, {}))
                finally:
                    hook.remove()
                self.assertEqual(seen, widths)


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast

        parent = Path(__file__).resolve().parents[3] / "tmp" / "explore-evidence-cpu"
        parent.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=parent, prefix="fixture-")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.model = cls.root / "model"
        cls.runs = cls.root / "runs"
        cls.runs.mkdir()
        config = LlamaConfig(vocab_size=23, hidden_size=16, intermediate_size=24,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            LlamaForCausalLM(config).save_pretrained(cls.model, safe_serialization=True)
        vocab = {"[UNK]": 0, "[BOS]": 1, "The": 2, "quick": 3, "field": 4, "公开": 5}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.post_processor = processors.TemplateProcessing(single="[BOS] $A", special_tokens=[("[BOS]", 1)])
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
        cls.tokenizer.save_pretrained(cls.model)

    def request(self, tool, **arguments):
        from nanovllm_selector.port.explore.worker import dispatch

        return dispatch(self.model, self.runs, {"tool": tool, "arguments": arguments})

    def cli(self, tool, *, worker_options=(), **arguments):
        process = subprocess.run(
            [sys.executable, "-B", "-m", WORKER, "--model", str(self.model), "--runs", str(self.runs), *worker_options],
            input=json.dumps({"tool": tool, "arguments": arguments}), text=True,
            capture_output=True, timeout=90, check=True,
        )
        return json.loads(process.stdout.splitlines()[-1])

    def capture(self, run_id="probe"):
        directory = self.runs / run_id
        if directory.exists():
            return
        directory.mkdir()
        result = self.request("run_model", target="probe", run_id=run_id, prompt_ids=[1, 4, 7],
                              decode_ids=[2, 6], watch=["", "pair"], probe=PROBE)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["steps"], 3)

    def test_missing_probe_attribute_returns_source_lookup_for_actual_hf_module(self):
        run_id = "missing-attr"
        (self.runs / run_id).mkdir()
        script = "def setup(model):\n    model.model.layers[0].self_attn.candidate_only\n" \
                 "def probe(model, step, inputs, output):\n    return {}"
        result = self.cli("run_model", target="probe", run_id=run_id, prompt_ids=[1, 2], probe=script)
        self.assertFalse(result["ok"])
        self.assertIn("candidate_only", result["error"])
        lookup = result["next_read_code"]
        self.assertEqual(lookup, {"target": "hf", "view": "tree", "ref": "model.layers.0.self_attn"})
        tree = self.request("read_code", **lookup)
        self.assertTrue(tree["ok"])
        self.assertIn("model.layers.0.self_attn.o_proj", [row["ref"] for row in tree["items"]])

    def test_probe_created_module_is_not_reported_as_a_native_source_path(self):
        run_id = "probe-created-attr"
        (self.runs / run_id).mkdir()
        script = """def setup(model):
    model.extra = torch.nn.Identity()
    model.extra.missing
def probe(model, step, inputs, output):
    return {}"""
        result = self.cli("run_model", target="probe", run_id=run_id, prompt_ids=[1, 2], probe=script)
        self.assertFalse(result["ok"])
        self.assertNotIn("next_read_code", result)

    def test_boundary_snapshots_keep_positional_keyword_tuple_and_repeated_calls(self):
        self.capture()
        for call, port, values in [
            (0, "input.args.0", [1, 2]), (0, "input.kwargs.extra.state.0", [3]),
            (0, "output.0", [2, 3]), (0, "output.1", [6]),
            (1, "input.args.0", [2, 3]), (1, "output.1", [12]),
            (0, "post_input.kwargs.extra.state.0", [6]),
        ]:
            with self.subTest(call=call, port=port):
                result = self.request("observe", **key("probe", 0, "pair", port, call))
                self.assertEqual(result["values"], values)
        opaque = self.request("observe", **key("probe", 0, "pair", "input.kwargs.extra.opaque"))
        self.assertEqual(opaque["status"], "not_captured")
        self.assertTrue(opaque["item"]["reason"])

    def test_forced_decode_uses_positions_returned_cache_and_exact_setup_inputs(self):
        self.capture()
        for step, inputs, positions in [(0, [1, 4, 7], [0, 1, 2]), (1, [2], [3]), (2, [6], [4])]:
            for port, values in [("output.ids", inputs), ("output.position", positions), ("output.calls", [1])]:
                item = self.request("observe", **key("probe", step, "@probe", port))
                self.assertEqual(item["values"], values)
                self.assertIs(item["item"]["probe_derived"], True)
        path = "kwargs.past_key_values.layers.0.keys"
        before = self.request("observe", **key("probe", 1, "", "input." + path))
        after = self.request("observe", **key("probe", 1, "", "post_input." + path))
        self.assertEqual(before["item"]["shape"], [1, 1, 3, 8])
        self.assertEqual(after["item"]["shape"], [1, 1, 4, 8])
        previous = key("probe", 0, "", "output.past_key_values.layers.0.keys")
        self.assertEqual(self.request("compare", reference=previous,
                                      actual=key("probe", 1, "", "input." + path))["status"], "match")

    def test_prompt_chunks_match_independent_cached_forwards_and_probe_steps(self):
        prompt = [1, 4, 7, 3, 5, 8]
        segments = [[1, 4], [7, 3, 5], [8], [2], [6]]
        args = dict(prompt_ids=prompt, prompt_chunks=[2, 3, 1], decode_ids=[2, 6])
        hf, probe = "chunked-hf", "chunked-probe"
        (self.runs / hf).mkdir()
        (self.runs / probe).mkdir()
        native = self.request("run_model", target="hf", run_id=hf, watch=[""], **args)
        script = """def probe(model, step, inputs, output):
    return {"ids": inputs["input_ids"], "positions": (inputs["cache_position"] if "cache_position" in inputs else inputs["position_ids"][0]), "logits": output.logits}
"""
        measured = self.cli("run_model", target="probe", run_id=probe, watch=[], probe=script, **args)
        for run in (native, measured):
            self.assertEqual(run["steps"], len(segments))
            self.assertEqual(run["provenance"]["prompt_chunks"], [2, 3, 1])
        self.assertTrue(native["hf_reliable"])
        self.assertEqual([row["step"] for row in native["calibration"]["steps"]], list(range(len(segments))))

        model = LlamaForCausalLM.from_pretrained(self.model, local_files_only=True).eval()
        start, past = 0, None
        with torch.inference_mode():
            for step, ids in enumerate(segments):
                tokens = torch.tensor([ids])
                end = start + len(ids)
                expected = model(input_ids=tokens, past_key_values=past, use_cache=True,
                                 attention_mask=torch.ones(1, end, dtype=torch.long))
                past = expected.past_key_values
                if step == 1:
                    self.assertFalse(torch.equal(expected.logits, model(input_ids=tokens).logits))
                for port, values in (("ids", ids), ("positions", list(range(start, end)))):
                    observed = self.request("observe", **key(probe, step, "@probe", "output." + port))
                    self.assertEqual(observed["values"], values)
                selector = key(hf, step, "", "output.logits")
                logits = self.request("observe", **selector, limit=256)
                self.assertEqual(logits["item"]["shape"], list(expected.logits.shape))
                self.assertEqual(logits["values"], expected.logits.flatten().tolist())
                compared = self.request("compare", reference=selector, actual=key(probe, step, "@probe", "output.logits"))
                self.assertEqual(compared["status"], "match")
                start = end
        self.assertEqual(self.request("compare", reference=key(hf, 0, "", "output.past_key_values.layers.0.keys"),
                                     actual=key(hf, 1, "", "input.kwargs.past_key_values.layers.0.keys"))["status"],
                         "match")

    def test_prompt_chunks_validate_sizes_and_combined_step_limit(self):
        from nanovllm_selector.port.explore.evidence import MAX_STEPS
        from nanovllm_selector.port.explore.session import TOOLS

        schema = next(t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == "run_model")
        self.assertEqual(schema["properties"]["prompt_chunks"]["items"], {"type": "integer", "minimum": 1})
        self.assertNotIn("prompt_chunks", schema["required"])
        directory = self.runs / "chunk-limits"
        directory.mkdir()
        args = dict(target="probe", run_id=directory.name, prompt_ids=[1, 4, 7], watch=[],
                    probe="def probe(model, step, inputs, output): return {'position': (inputs['cache_position'] if 'cache_position' in inputs else inputs['position_ids'][0])}")
        for chunks in (None, [], "3", [1, 0, 2], [-1, 4], [True, 2], [1.0, 2], [1, 1], [4]):
            with self.subTest(chunks=chunks), self.assertRaisesRegex(ValueError, "prompt_chunks"):
                self.request("run_model", **args, prompt_chunks=chunks)
        with self.assertRaisesRegex(ValueError, "步"):
            self.request("run_model", **args, prompt_chunks=[1, 2], decode_ids=[2] * (MAX_STEPS - 1))
        self.assertEqual(list(directory.iterdir()), [])
        run = self.request("run_model", **args, prompt_chunks=[1, 2], decode_ids=[2] * (MAX_STEPS - 2))
        self.assertEqual(run["steps"], MAX_STEPS)
        observed = self.request("observe", **key(directory.name, MAX_STEPS - 1, "@probe", "output.position"))
        self.assertEqual(observed["values"], [MAX_STEPS])

    def test_public_prompt_length_replays_official_tokens_in_hf_and_probe(self):
        from ..evaluate import FILLER_TEXT
        from .judge import _inputs
        from .public_case import PublicCase
        from .worker import run_model

        custom = PublicCase("公开 field " * 320, (256, 540))
        case_file = self.root / "worker-public-case.json"
        case_file.write_bytes(custom.to_bytes())
        for source, case, text in (("default_public", None, FILLER_TEXT), ("public_case", custom, custom.text)):
            with self.subTest(source=source):
                args = dict(public_prompt_length=540, prompt_chunks=[256, 284], decode_ids=[6])
                expected = _inputs(self.model, text, [540])[1][0]
                self.assertEqual(expected, self.tokenizer.encode(text)[:540])
                hf, probe = source + "-hf", source + "-probe"
                (self.runs / hf).mkdir()
                (self.runs / probe).mkdir()
                native = run_model(self.model, self.runs, dict(args, run_id=hf, target="hf"), public_case=case)
                self.assertTrue(native["hf_reliable"])
                self.assertEqual([row["step"] for row in native["calibration"]["steps"]], [0, 1, 2])
                measured = self.cli("run_model", worker_options=("--public-case", str(case_file)) if case else (),
                                    run_id=probe, target="probe", watch=[], **args,
                                    probe="def probe(model, step, inputs, output): return {'ids': inputs['input_ids']}")
                self.assertTrue(measured["ok"], measured.get("error"))
                for run_id in (hf, probe):
                    p = self.request("observe", run_id=run_id, limit=0)["provenance"]
                    self.assertEqual((p["prompt_source"], p["public_prompt_length"], p["prompt_chunks"]),
                                     (source, 540, [256, 284]))
                    self.assertEqual(p["prompt_ids"], expected)
                    self.assertEqual(p["token_ids_sha256"], hashlib.sha256(json.dumps(expected).encode()).hexdigest())
                    self.assertEqual(p["prompt_sha256"], hashlib.sha256(text.encode()).hexdigest())
                    self.assertEqual(p.get("public_case_sha256"), case.sha256 if case else None)
                for step, ids in enumerate((expected[:256], expected[256:], [6])):
                    actual = key(probe, step, "@probe", "output.ids")
                    values = []
                    for offset in range(0, len(ids), 256):
                        values.extend(self.request("observe", **actual, offset=offset, limit=256)["values"])
                    self.assertEqual(values, ids)
                    result = self.request("compare", reference=key(hf, step, "", "input.kwargs.input_ids"), actual=actual)
                    self.assertEqual(result["status"], "match")
        with self.assertRaisesRegex(ValueError, "分词器"):
            run_model(self.model, self.runs, dict(args, run_id=hf, target="hf"),
                      public_case=PublicCase("field", (1,)))

    def test_prompt_choice_limits_and_chunk_error_give_an_explicit_public_alternative(self):
        from .evidence import MAX_TOKENS
        from .session import TOOLS

        run_id = "invalid-prompt-choice"
        (self.runs / run_id).mkdir()
        for extra, error in [
            ({}, "prompt_ids.*public_prompt_length"),
            (dict(prompt_ids=[1], public_prompt_length=1), "prompt_ids.*public_prompt_length"),
            *((dict(public_prompt_length=n), "public_prompt_length") for n in (None, 0, -1, True, 1.5, MAX_TOKENS + 1)),
            (dict(public_prompt_length=MAX_TOKENS, decode_ids=[1]), "词元"),
            (dict(public_prompt_length=3, holdout=True), "参数"),
            (dict(public_prompt_length=3, public_case="/not-an-agent-input"), "参数"),
        ]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, error):
                self.request("run_model", target="hf", run_id=run_id, **extra)
        with self.assertRaises(ValueError) as caught:
            self.request("run_model", target="hf", run_id=run_id, prompt_ids=[1] * 762, prompt_chunks=[256, 284])
        for phrase in ("762", "540", "prompt_chunks", "public_prompt_length=540", "公开文本", "prompt_ids"):
            self.assertIn(phrase, str(caught.exception))
        self.assertEqual(list((self.runs / run_id).iterdir()), [])
        schema = next(t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == "run_model")
        self.assertEqual(schema["required"], ["target"])
        self.assertEqual(schema["properties"]["public_prompt_length"]["minimum"], 1)
        self.assertFalse({"holdout", "public_case", "text"} & schema["properties"].keys())

    def test_prompt_id_digest_and_legacy_evidence(self):
        run_id = "explicit-prompt-digest"
        directory = self.runs / run_id
        directory.mkdir()
        args = dict(prompt_ids=[3, 1, 4], target="hf", run_id=run_id, watch=[])
        result = self.request("run_model", **args)["provenance"]
        self.assertEqual(result["prompt_source"], "prompt_ids")
        self.assertNotIn("prompt_sha256", result)
        path = directory / "manifest.json"
        manifest = json.loads(path.read_bytes())
        p = manifest["provenance"]
        p["prompt_ids"].reverse()
        self.seal(path, manifest)
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.request("observe", run_id=run_id)
        p["prompt_ids"] = args["prompt_ids"]
        del p["prompt_source"], p["token_ids_sha256"]
        self.seal(path, manifest)
        self.assertEqual(self.request("observe", run_id=run_id)["provenance"]["prompt_ids"], args["prompt_ids"])

    def test_old_manifest_keeps_single_prefill_and_validates_new_step_counts(self):
        run_id = "legacy-chunks"
        (self.runs / run_id).mkdir()
        self.request("run_model", target="hf", run_id=run_id, prompt_ids=[1, 4, 7], decode_ids=[2], watch=[""])
        path = self.runs / run_id / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["provenance"].pop("prompt_chunks", None)
        self.seal(path, manifest)
        original = path.read_bytes()
        listing = self.request("observe", run_id=run_id, limit=0)
        self.assertEqual(listing["provenance"]["prompt_chunks"], [3])
        last = key(run_id, 1, "", "input.kwargs.input_ids")
        self.assertEqual(self.request("observe", **last)["values"], [2])
        self.assertEqual(self.request("compare", reference=last, actual=last)["status"], "match")
        self.assertEqual(path.read_bytes(), original)
        for chunks in ([2], [1, 2]):
            manifest["provenance"]["prompt_chunks"] = chunks
            self.seal(path, manifest)
            with self.subTest(chunks=chunks), self.assertRaises(ValueError):
                self.request("observe", run_id=run_id)
        manifest["provenance"]["prompt_chunks"] = [3]
        manifest["items"][0]["step"] = 2
        self.seal(path, manifest)
        with self.assertRaisesRegex(ValueError, "step"):
            self.request("observe", run_id=run_id)

    def test_chunked_run_rejects_shortened_inputs_and_lost_returned_state(self):
        prepare = LlamaForCausalLM.prepare_inputs_for_generation
        update = LlamaForCausalLM._update_model_kwargs_for_generation

        def shorten(model, *args, **kwargs):
            inputs = prepare(model, *args, **kwargs)
            inputs["input_ids"] = inputs["input_ids"][:, -1:]
            return inputs

        def drop_cache(model, *args, **kwargs):
            state = update(model, *args, **kwargs)
            state.pop("past_key_values")
            return state

        cases = [("prepare_inputs_for_generation", shorten, dict(prompt_ids=[1, 4, 7], prompt_chunks=[3]), "prompt_chunks"),
                 ("prepare_inputs_for_generation", shorten, dict(public_prompt_length=3), "prompt_chunks"),
                 ("_update_model_kwargs_for_generation", drop_cache, dict(prompt_ids=[1, 4, 7], prompt_chunks=[1, 2]), "返回状态")]
        for index, (method, replacement, prompt, error) in enumerate(cases):
            run_id = f"incomplete-{index}"
            directory = self.runs / run_id
            directory.mkdir()
            with self.subTest(method=method), patch.object(LlamaForCausalLM, method, replacement), self.assertRaisesRegex(
                ValueError, error
            ):
                self.request("run_model", run_id=run_id, target="hf", watch=[], **prompt)
            self.assertFalse((directory / ".complete").exists())

    def test_saved_hf_run_lists_keys_and_compares_with_probe_in_a_fresh_worker(self):
        self.capture()
        (self.runs / "native").mkdir()
        native = self.cli("run_model", target="hf", run_id="native", prompt_ids=[1, 4, 7],
                          decode_ids=[2, 6], watch=["", "lm_head"])
        self.assertEqual(native["status"], "ok", native)
        self.assertEqual(native["provenance"]["dtype"], "torch.float32")
        self.assertTrue(native["provenance"]["attn_implementation"])
        self.assertEqual(native["calibration"]["status"], "match")
        self.assertEqual([row["step"] for row in native["calibration"]["steps"]], [0, 1, 2])
        self.assertTrue(all(row["exact"] and row["finite"] for row in native["calibration"]["steps"]))
        self.assertGreater(native["calibration"]["steps"][0]["state"]["tensors"], 0)
        listing = self.cli("observe", run_id="native", step=1, module="lm_head")
        ports = {item["port"] for item in listing["items"]}
        self.assertTrue({"input.args.0", "output"} <= ports)
        self.assertEqual(listing["provenance"]["prompt_ids"], [1, 4, 7])
        self.assertEqual(listing["provenance"]["target"], "hf")
        self.assertFalse(listing["items"][0]["probe_derived"])
        result = self.cli("compare", reference=key("native", 2, "", "output.logits"),
                          actual=key("probe", 2, "@probe", "output.logits"))
        self.assertEqual(result["status"], "match")

    def test_run_result_delivers_copyable_ranked_tensor_selectors_and_complete_pages(self):
        (self.runs / "receipt").mkdir()
        result = self.cli("run_model", target="probe", run_id="receipt", prompt_ids=[1, 4, 7],
                          decode_ids=[2], watch=["", "pair"], probe=PROBE)
        self.assertIn("selectors", result)
        first = result["selectors"]
        self.assertLessEqual(len(first), 8)
        self.assertEqual(first[0], key("receipt", 0, "@probe", "output.ids"))
        root_logits = key("receipt", 0, "", "output.logits")
        probe_logits = key("receipt", 0, "@probe", "output.logits")
        self.assertLess(first.index(probe_logits), first.index(root_logits))
        self.assertLess(first.index(root_logits), first.index(key("receipt", 0, "pair", "output.0")))
        self.assertEqual(self.request("observe", **first[0])["values"], [1, 4, 7])
        self.assertEqual(self.request("compare", reference=first[first.index(root_logits)],
                                      actual=first[first.index(probe_logits)])["status"], "match")

        collected = []
        while True:
            page = result["selector_page"]
            self.assertEqual(page["offset"], len(collected))
            self.assertEqual(page["provenance"]["target"], "probe")
            self.assertIs(page["provenance"]["probe_derived"], True)
            collected.extend(result["selectors"])
            if page["next_observe"] is None:
                break
            self.assertTrue(result["selectors"])
            result = self.request("observe", **page["next_observe"])
        manifest = json.loads((self.runs / "receipt" / "manifest.json").read_bytes())
        expected = [key("receipt", row["step"], row["module"], row["port"], row["call"])
                    for row in manifest["items"] if row["kind"] == "tensor"]
        self.assertCountEqual(collected, expected)
        self.assertEqual(len(collected), page["total"])

    def test_unique_tensor_query_reads_values_and_repeated_calls_require_disambiguation(self):
        self.capture()
        unique = dict(run_id="probe", step=0, module="@probe", port="output.ids")
        result = self.request("observe", **unique, offset=1, limit=1)
        self.assertEqual(result.get("values"), [4])
        self.assertEqual(result["item"]["selector"], dict(unique, call=0))
        listing = self.request("observe", **unique, view="selectors")
        self.assertEqual(listing["selectors"], [dict(unique, call=0)])
        self.assertEqual(self.request("observe", **dict(unique, step=9))["status"], "not_captured")

        repeated = dict(run_id="probe", step=0, module="pair", port="output.0")
        ambiguous = self.request("observe", **repeated, offset=1, limit=1)
        self.assertEqual((ambiguous["status"], ambiguous["total"]), ("ambiguous", 2))
        self.assertNotIn("values", ambiguous)
        chosen = ambiguous["items"][0]["selector"]
        self.assertEqual(chosen, dict(repeated, call=1))
        self.assertEqual(self.request("observe", **chosen)["values"], [3, 4])

    def test_shared_object_has_one_hook_pair_all_registration_paths_and_one_ordinal_per_call(self):
        source = """
def setup(model):
    model.first = torch.nn.Identity()
    model.second = model.first
    model.third = model.first
    def before(module, args):
        module.second(torch.tensor(7))
        module.first(torch.tensor(13))
        module.second(torch.tensor(5))
    model.register_forward_pre_hook(before)

def probe(model, step, inputs, output):
    return {"hooks": torch.tensor([len(model.first._forward_pre_hooks), len(model.first._forward_hooks)])}
"""
        for run_id, watch in [("aliases", ["second", "first"]), ("one-alias", ["second"])]:
            with self.subTest(watch=watch):
                (self.runs / run_id).mkdir()
                result = self.request("run_model", target="probe", run_id=run_id, prompt_ids=[1],
                                      decode_ids=[2], watch=watch, probe=source)
                counts = self.request("observe", **key(run_id, 0, "@probe", "output.hooks"))
                self.assertEqual(counts["values"], [1, 1])
                self.assertEqual(result["provenance"]["module_aliases"], {"first": ["first", "second", "third"]})
                for step in (0, 1):
                    query = dict(run_id=run_id, step=step, module="second", port="output")
                    listing = self.request("observe", **query)
                    self.assertEqual(listing["status"], "ambiguous")
                    self.assertEqual([row["call"] for row in listing["items"]], [0, 1, 2])
                    for row, value in zip(listing["items"], [7, 13, 5]):
                        self.assertEqual(row["canonical_module"], "first")
                        self.assertEqual(row["aliases"], ["first", "second", "third"])
                        self.assertEqual(row["caller_status"], "unknown")
                        self.assertIsNone(row["caller_path"])
                        self.assertEqual(row["selector"]["module"], "first")
                        self.assertEqual(self.request("observe", **row["selector"])["values"], [value])
                one = key(run_id, 0, "first", "output", call=2)
                self.assertEqual(self.request("compare", reference=one, actual=dict(one, module="third"))["status"],
                                 "match")
                manifest = json.loads((self.runs / run_id / "manifest.json").read_bytes())
                outputs = [row for row in manifest["items"] if row["port"] == "output" and row["kind"] == "tensor"]
                self.assertEqual([(r["step"], r["module"], r["call"]) for r in outputs],
                                 [(s, "first", c) for s in range(2) for c in range(3)])

    def test_long_alias_registry_keeps_structured_selectors_in_the_actual_tool_message(self):
        from nanovllm_selector.port.explore.session import _tool_reply

        source = """
def setup(model):
    model.tap = torch.nn.Identity()
    for i in range(320):
        setattr(model, "branch_" + str(i) + "_" + "x" * 100, model.tap)
    def before(module, args):
        module.tap(torch.tensor([3]))
        module.tap(torch.tensor([9]))
    model.register_forward_pre_hook(before)

def probe(model, step, inputs, output):
    return {"score": output.logits[0, -1, :1]}
"""
        (self.runs / "long-aliases").mkdir()
        result = self.cli("run_model", target="probe", run_id="long-aliases", prompt_ids=[1],
                          watch=["tap"], probe=source)

        def delivered(response):
            return json.loads(_tool_reply({"id": "test-call", "result": response})["content"])

        message = delivered(result)
        self.assertFalse(message.get("truncated"), "别名表挤掉了传给 agent 的结构化字段")
        self.assertEqual(message["selectors"][0]["module"], "@probe")
        self.assertEqual(message["selector_page"]["provenance"]["caller_status"], "unknown")
        native = next(k for k in message["selectors"] if k["module"] == "tap")
        value = delivered(self.request("observe", **native))
        self.assertEqual(value["values"], [3])
        repeated = {k: v for k, v in native.items() if k != "call"}
        choices = delivered(self.request("observe", **repeated, limit=1))
        self.assertEqual((choices.get("status"), choices.get("total")), ("ambiguous", 2))
        more = delivered(self.request("observe", **choices["next_observe"]))
        self.assertEqual(more["items"][0]["selector"], dict(native, call=1))
        names = []
        page_args = dict(value["item"]["aliases_observe"], limit=128)
        while page_args:
            response = delivered(self.request("observe", **page_args))
            names.extend(row["alias"] for row in response["aliases"])
            self.assertTrue(all(row["canonical_module"] == "tap" for row in response["aliases"]))
            page_args = response["alias_page"]["next_observe"]
        self.assertEqual(names, ["tap"] + ["branch_" + str(i) + "_" + "x" * 100 for i in range(320)])

    def test_hook_sensitive_forward_marks_saved_hf_evidence_unreliable(self):
        original = LlamaForCausalLM.forward

        def sensitive(model, *args, **kwargs):
            output = original(model, *args, **kwargs)
            if model._forward_hooks:
                output.logits.add_(1)
            return output

        (self.runs / "sensitive").mkdir()
        with patch.object(LlamaForCausalLM, "forward", sensitive):
            result = self.request("run_model", run_id="sensitive", target="hf", prompt_ids=[1], watch=[""])
        self.assertEqual(result["status"], "unreliable")
        self.assertTrue(result["ok"], "宿主按此字段收集已完成的运行，包括校准失配的诊断证据")
        self.assertEqual(result["calibration"]["status"], "mismatch")
        self.assertFalse(self.request("observe", run_id="sensitive")["provenance"]["hf_reliable"])

    def test_state_drift_with_equal_logits_is_visible_in_calibration(self):
        original = LlamaForCausalLM.forward

        def sensitive(model, *args, **kwargs):
            output = original(model, *args, **kwargs)
            model.cursor = torch.tensor(int(bool(model._forward_hooks)))
            return output

        (self.runs / "state-drift").mkdir()
        with patch.object(LlamaForCausalLM, "forward", sensitive):
            result = self.request("run_model", run_id="state-drift", target="hf", prompt_ids=[1], watch=[""])
        row = result["calibration"]["steps"][0]
        self.assertTrue(row["exact"])
        self.assertIn("module[].attributes.cursor", row["state"]["changed_paths"])
        self.assertEqual(result["status"], "unreliable")

    def test_native_and_probe_use_the_scorers_deterministic_mode_and_restore_caller(self):
        original_mode = torch.get_deterministic_debug_mode()
        self.addCleanup(torch.set_deterministic_debug_mode, original_mode)
        torch.set_deterministic_debug_mode("warn")
        modes = []
        forward = LlamaForCausalLM.forward

        def record_mode(model, *args, **kwargs):
            modes.append(torch.get_deterministic_debug_mode())
            return forward(model, *args, **kwargs)

        with patch.object(LlamaForCausalLM, "forward", record_mode):
            for target in ("hf", "probe"):
                run_id = "deterministic-" + target
                (self.runs / run_id).mkdir()
                script = {"probe": "def probe(model, step, inputs, output): return {}"} if target == "probe" else {}
                result = self.request("run_model", run_id=run_id, target=target, prompt_ids=[1, 2], watch=[], **script)
                self.assertTrue(result["provenance"]["deterministic_algorithms"])
                self.assertEqual(torch.get_deterministic_debug_mode(), 1)
        self.assertEqual(modes, [2, 2, 2])
        (self.runs / "deterministic-error").mkdir()
        with self.assertRaisesRegex(ValueError, "fixture error"):
            self.request("run_model", run_id="deterministic-error", target="probe", prompt_ids=[1], watch=[],
                         probe="def probe(model, step, inputs, output): raise ValueError('fixture error')")
        self.assertEqual(torch.get_deterministic_debug_mode(), 1)

    def test_compare_scans_all_coordinates_checks_dtype_shape_finiteness_and_missing_step(self):
        self.capture()
        base = key("probe", 0, "@probe", "output.base")
        different = self.request("compare", reference=base, actual=dict(base, port="output.changed"))
        self.assertEqual(different["status"], "mismatch")
        self.assertEqual(different["mismatch_count"], 1)
        self.assertEqual(different["mismatches"][0]["index"], [2, 99])
        self.assertEqual(different["mismatches"][0]["actual"], 2**54 + 300)
        for a, b, reason in [
            (base, dict(base, port="output.float"), "dtype"),
            (key("probe", 0, "", "output.logits"), key("probe", 1, "", "output.logits"), "shape"),
            (dict(base, port="output.bad"), dict(base, port="output.bad"), "nonfinite"),
        ]:
            result = self.request("compare", reference=a, actual=b)
            self.assertEqual((result["status"], result["reason"]), ("mismatch", reason))
        self.assertEqual(self.request("compare", reference=base, actual=dict(base, step=9))["status"],
                         "not_captured")
        page = self.request("observe", **base, offset=298, limit=1)
        self.assertEqual(page["values"], [2**54 + 298])
        self.assertEqual(page["total"], 300)

    def test_observe_keeps_live_strides_before_materializing_values(self):
        from nanovllm_selector.port.explore import evidence

        source = """
def probe(model, step, inputs, output):
    view = torch.arange(15).reshape(3, 5)[:, 1:4].transpose(0, 1)
    return {"view": view, "dense": view.contiguous(), "expanded": view[:1].expand(3, -1)}
"""
        run_id = "layout"
        (self.runs / run_id).mkdir()
        self.request("run_model", target="probe", run_id=run_id, prompt_ids=[1], watch=[], probe=source)
        view = key(run_id, 0, "@probe", "output.view")
        dense = dict(view, port="output.dense")
        self.assertEqual(self.request("compare", reference=view, actual=dense)["status"], "match")
        for selector, stride in ((view, [1, 5]), (dense, [3, 1]), (dict(view, port="output.expanded"), [0, 5])):
            item = self.request("observe", **selector)["item"]
            self.assertEqual(item["stride"], stride)
        manifest = json.loads((self.runs / run_id / "manifest.json").read_bytes())
        for index, item in enumerate(manifest["items"]):
            if item.get("port") != "output.view":
                continue
            old = {k: v for k, v in item.items() if k != "stride"}
            evidence.validate_item(old, index, run_id, manifest["provenance"])
            for invalid in (None, [1], [1, -1], [True, 5]):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    evidence.validate_item(dict(old, stride=invalid), index, run_id, manifest["provenance"])

    def test_refuses_run_reuse_incomplete_data_and_unsafe_file_references(self):
        self.capture()
        run = dict(target="hf", prompt_ids=[1], decode_ids=[], watch=[""], run_id="probe")
        with self.assertRaises((ValueError, FileExistsError)):
            self.request("run_model", **run)
        with self.assertRaises(ValueError):
            self.request("observe", run_id="../model")
        (self.runs / "pending").mkdir()
        with self.assertRaises(ValueError):
            self.request("observe", run_id="pending")
        self.capture("tampered")
        path = self.runs / "tampered" / "manifest.json"
        manifest = json.loads(path.read_text())
        item = next(row for row in manifest["items"] if row["kind"] == "tensor")
        artifact = path.parent / item["file"]
        payload = artifact.read_bytes()
        artifact.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        with self.assertRaises(ValueError):
            self.request("observe", **key("tampered", item["step"], item["module"], item["port"], item["call"]))
        artifact.write_bytes(payload)
        item["file"] = "../model.safetensors"
        self.seal(path, manifest)
        with self.assertRaises(ValueError):
            self.request("observe", run_id="tampered")

    def seal(self, path, manifest):
        raw = json.dumps(manifest).encode()
        path.write_bytes(raw)
        path.with_name(".complete").write_text(hashlib.sha256(raw).hexdigest())

    def test_reader_checks_file_headers_and_host_assigned_source_before_listing(self):
        run_id = "probe-" + "a" * 32
        self.capture(run_id)
        path = self.runs / run_id / "manifest.json"
        manifest = json.loads(path.read_bytes())
        item = next(row for row in manifest["items"] if row["kind"] == "tensor" and row["shape"] == [2])
        item["shape"] = [1, 2]
        self.seal(path, manifest)
        with self.assertRaises(ValueError):
            self.request("observe", run_id=run_id)
        item["shape"] = [2]
        manifest["provenance"].update(target="hf", probe_sha256=None, hf_reliable=True)
        manifest["items"] = [row for row in manifest["items"] if row["module"] != "@probe"]
        manifest["calibration"] = {"status": "match"}
        self.seal(path, manifest)
        with self.assertRaises(ValueError):
            self.request("observe", run_id=run_id)

    def test_cap_fails_before_an_oversized_probe_tensor_is_written(self):
        from nanovllm_selector.port.explore import evidence

        directory = self.runs / "capacity"
        directory.mkdir()
        with patch.object(evidence, "MAX_TENSOR_BYTES", 4), self.assertRaisesRegex(ValueError, r"@probe.*output.large"):
            self.request("run_model", run_id="capacity", target="probe", prompt_ids=[1], watch=[],
                         probe="def probe(model, step, inputs, output): return {'large': torch.zeros(10)}")
        self.assertEqual([p.name for p in directory.iterdir()], [".started"])

    def test_root_logits_limit_explains_how_to_collect_only_probe_outputs(self):
        from nanovllm_selector.port.explore import evidence

        probe = "def probe(model, step, inputs, output): return {'score': output.logits[:, -1, :1]}"
        with patch.object(evidence, "MAX_TENSOR_BYTES", 128):
            (self.runs / "with-root").mkdir()
            with self.assertRaisesRegex(ValueError, r"output.logits.*watch=\[\]"):
                self.request("run_model", target="probe", run_id="with-root", prompt_ids=[1, 2, 3], probe=probe)
            (self.runs / "only-probe").mkdir()
            run = self.request("run_model", target="probe", run_id="only-probe", prompt_ids=[1, 2, 3],
                               probe=probe, watch=[])
            self.assertTrue(run["ok"])
            result = self.request("observe", **key("only-probe", 0, "@probe", "output.score"))
            self.assertEqual(len(result["values"]), 1)

    def test_probe_dictionary_exposes_escaped_names_empty_and_complex_tensors(self):
        (self.runs / "numeric").mkdir()
        source = """
def probe(model, step, inputs, output):
    return {"phase.real": torch.tensor([2+3j], dtype=torch.complex128), "empty": torch.empty(0, 2)}
"""
        self.request("run_model", run_id="numeric", target="probe", prompt_ids=[1], watch=[], probe=source)
        parent = key("numeric", 0, "@probe", "output")
        directory = self.request("observe", **parent)
        self.assertEqual({i["port"] for i in directory["items"]}, {"output.phase~1real", "output.empty"})
        phase = dict(parent, port="output.phase~1real")
        observation = self.request("observe", **phase)
        self.assertEqual(observation["item"]["dtype"], "torch.complex128")
        self.assertEqual(observation["values"], [{"real": 2.0, "imag": 3.0}])
        self.assertEqual(self.request("compare", reference=phase, actual=phase)["status"], "match")
        empty = self.request("observe", **dict(parent, port="output.empty"))
        self.assertEqual((empty["item"]["shape"], empty["values"]), ([0, 2], []))

    def test_failed_probe_leaves_an_unusable_run_and_cannot_overwrite_it(self):
        (self.runs / "failed").mkdir()
        args = dict(run_id="failed", target="probe", prompt_ids=[1], watch=[],
                    probe="def probe(model, step, inputs, output): return {'bad': 2}")
        with self.assertRaises(ValueError):
            self.request("run_model", **args)
        with self.assertRaises(ValueError):
            self.request("observe", run_id="failed")
        with self.assertRaises((ValueError, FileExistsError)):
            self.request("run_model", **args)


    def test_chunked_hf_narrow_watch_calibrates_large_logits_and_archives_only_watched_tensors(self):
        from . import evidence

        run_id = "narrow-calibration"
        (self.runs / run_id).mkdir()
        watched = "model.layers.0.self_attn.k_proj"
        with patch.object(evidence, "MAX_TENSOR_BYTES", 320):
            run = self.request("run_model", run_id=run_id, target="hf", prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                               prompt_chunks=[4, 5], decode_ids=[10], watch=[watched])
            self.assertTrue(run["hf_reliable"])
            stored = self.request("observe", run_id=run_id, limit=0)
            rows = stored["calibration"]["steps"]
            self.assertEqual([row["logits"].get("detail") for row in rows], ["digest_only", "digest_only", None])
            self.assertEqual(rows[2]["logits"]["mismatch_count"], 0)
            observed = self.request("observe", **key(run_id, 1, watched, "output"))
            self.assertEqual(observed["item"]["shape"], [1, 5, 8])
            root = self.request("observe", **key(run_id, 1, "", "output.logits"))
            self.assertEqual(root["status"], "not_captured")


class CalibrationTests(unittest.TestCase):
    @staticmethod
    def sample(calibration, model, step, logits, *, baseline):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        calibration.sample(model, step, CausalLMOutputWithPast(logits=logits), baseline=baseline)

    def test_strided_logits_cover_the_last_block_with_bounded_copies(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        from . import evidence, worker

        reference = torch.arange(102, dtype=torch.bfloat16).reshape(2, 17, 3).transpose(1, 2)
        actual = reference.contiguous()
        reference[0, 0, 0] = -0.0
        storages = {t.untyped_storage().data_ptr() for t in (reference, actual)}
        limit = 16

        class BoundedCopies(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if (isinstance(result, torch.Tensor) and result.numel() * result.element_size() > limit
                        and result.untyped_storage().data_ptr() not in storages):
                    raise AssertionError(f"{func} 物化了超过单块预算的张量 {tuple(result.shape)}")
                return result

        model = torch.nn.Module()
        for change in (False, True):
            calibration = worker.Calibration()
            if change:
                actual[-1, -1, -1] += 1
            with self.subTest(change=change), patch.object(evidence, "MAX_TENSOR_BYTES", limit), BoundedCopies():
                self.sample(calibration, model, 0, reference, baseline=True)
                self.sample(calibration, model, 0, actual, baseline=False)
                row = calibration.result()["steps"][0]
                self.assertEqual(row["exact"], not change)
                self.assertTrue(row["finite"] and row["dtype_match"] and row["shape_match"])
                self.assertEqual(row["logits"]["reason"], "values" if change else "equal")
                self.assertEqual(row["logits"]["detail"], "digest_only")
        self.assertTrue(reference[0, 0, 0].signbit().item())

    def test_digest_checks_both_sides_for_nonfinite_values_dtype_and_shape(self):
        from . import evidence, worker

        model = torch.nn.Module()
        a = torch.arange(17, dtype=torch.float32).reshape(1, 1, 17)
        nan, inf = a.clone(), a.clone()
        nan[0, 0, -1], inf[0, 0, -1] = float("nan"), float("inf")
        for left, right, shapes, dtypes, finite, reason in (
            (a, a.double(), True, False, True, "dtype"),
            (a, a.transpose(1, 2), False, True, True, "shape"),
            (a, nan, True, True, False, "nonfinite"),
            (inf, a, True, True, False, "nonfinite"),
            (inf, inf.clone(), True, True, False, "nonfinite"),
            (a[:, :, :1], inf, False, True, False, "shape"),
            (a, a[:, :, :1], False, True, True, "shape"),
        ):
            calibration = worker.Calibration()
            with self.subTest(reason=reason, shapes=shapes), patch.object(evidence, "MAX_TENSOR_BYTES", 16):
                self.sample(calibration, model, 0, left, baseline=True)
                self.sample(calibration, model, 0, right, baseline=False)
                row = calibration.result()["steps"][0]
                self.assertEqual((row["shape_match"], row["dtype_match"], row["finite"]), (shapes, dtypes, finite))
                self.assertFalse(row["exact"])
                self.assertEqual(row["logits"]["reason"], reason)

    def test_cumulative_budget_preserves_pointwise_details_and_visible_state(self):
        from . import evidence, worker

        calibration = worker.Calibration()
        model = torch.nn.Module()
        model.register_buffer("cursor", torch.tensor(0))
        scores = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
        with patch.object(evidence, "MAX_TENSOR_BYTES", 32), patch.object(evidence, "MAX_RUN_BYTES", 40):
            for step, tensor in enumerate((scores, scores, scores[:, :1, :1])):
                self.sample(calibration, model, step, tensor, baseline=True)
            changed = scores.clone()
            changed[0, 1, 2] += 1
            self.sample(calibration, model, 0, changed, baseline=False)
            model.cursor.fill_(1)
            self.sample(calibration, model, 1, scores, baseline=False)
            model.cursor.zero_()
            self.sample(calibration, model, 2, scores[:, :1, :1], baseline=False)
        first, second, last = calibration.result()["steps"]
        self.assertEqual(calibration.result()["status"], "mismatch")
        self.assertEqual(first["logits"]["mismatch_count"], 1)
        self.assertEqual(first["logits"]["mismatches"], [{"index": [0, 1, 2], "reference": 5.0, "actual": 6.0}])
        self.assertTrue(second["exact"])
        self.assertEqual(second["logits"]["detail"], "digest_only")
        self.assertIn("module[].buffers.cursor", second["state"]["changed_paths"])
        self.assertEqual(last["logits"]["mismatch_count"], 0)

    @unittest.skipUnless(hasattr(torch, "float8_e4m3fn"), "需要 float8 dtype")
    def test_float8_shape_drift_still_reports_finiteness_under_both_budgets(self):
        from . import evidence, worker

        scores = torch.tensor([0., -0., 1., 2.], dtype=torch.float8_e4m3fn).reshape(1, 1, 4)
        bad = torch.tensor([0., -0., 1., float("nan")], dtype=scores.dtype).reshape(1, 2, 2)
        model = torch.nn.Module()
        for limit in (16, 2):
            calibration = worker.Calibration()
            with self.subTest(limit=limit), patch.object(evidence, "MAX_TENSOR_BYTES", limit):
                self.sample(calibration, model, 0, scores, baseline=True)
                self.sample(calibration, model, 0, bad, baseline=False)
                row = calibration.result()["steps"][0]
                self.assertFalse(row["finite"] or row["exact"] or row["shape_match"])
                self.assertTrue(row["dtype_match"])
                self.assertEqual(row["logits"]["reason"], "shape")


if __name__ == "__main__":
    unittest.main()
