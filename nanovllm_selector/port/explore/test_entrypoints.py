"""主入口的默认模式、兼容入口和弃用工具之间的边界。"""

from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[3]


class EntrypointTests(unittest.TestCase):
    def run_python(self, *args):
        result = subprocess.run([sys.executable, "-B", *args], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_project_help_shows_explore_options_only(self):
        help_text = self.run_python("-m", "nanovllm_selector", "--help")
        self.assertIn("--prefix-limitation", help_text)
        self.assertNotIn("--no-toolbox", help_text)
        self.assertNotIn("--no-exact", help_text)

    def test_explore_without_graph_does_not_load_graph_prompt(self):
        self.run_python("-c", """
from pathlib import Path
import sys
from nanovllm_selector.port import iterate
from nanovllm_selector.port.explore.session import initial_messages
r = Path.cwd()
initial_messages(r / 'nanovllm_selector/fixtures/llama-3.2-1b', r / 'contracts/nanovllm/spec.yaml',
                 r / 'kernels/index.md', r / 'nano-vllm/nanovllm/models/qwen3.py')
assert 'nanovllm_selector.port.prompt' not in sys.modules
assert not any(name.startswith('nanovllm_selector.deprecated') for name in sys.modules)
""")

    def test_graph_cli_still_builds_the_same_prompt_through_both_names(self):
        archived = self.run_python("-m", "nanovllm_selector.deprecated.graph_port.cli", "--dry-run")
        self.assertIn("nodes:", archived)
        self.assertEqual(self.run_python("-m", "nanovllm_selector.port.cli", "--dry-run"), archived)
