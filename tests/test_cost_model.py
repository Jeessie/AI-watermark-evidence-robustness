"""The attack runs must be checkable against the plan's cost model, not just documented."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from attacks.check_cost_model import attack_configs, main, reasoning_tokens, summarise_usage, usage_rows


def cache_entry(model, usage, *, api_base="https://api.deepseek.com"):
    return {"key": f"{model}-{usage}", "request": {"model": model, "api_base": api_base},
            "response": {"choices": [{"message": {"content": "x"}}], "usage": usage}}


def attacked_row(model, effort=None, backend="cloud"):
    return {"id": "d", "text": "t", "attack_config": {"backend": backend, "model": model,
                                                    "api_base": "https://api.deepseek.com",
                                                    "reasoning_effort": effort}}


class CostModelTests(unittest.TestCase):
    def write_cache(self, path, entries):
        Path(path).write_text("".join(json.dumps(entry) + "\n" for entry in entries),
                              encoding="utf-8")

    def test_both_provider_spellings_of_reasoning_tokens_are_read(self):
        self.assertEqual(reasoning_tokens({"usage": {"reasoning_tokens": 12}}), 12)
        self.assertEqual(reasoning_tokens(
            {"usage": {"completion_tokens_details": {"reasoning_tokens": 7}}}), 7)
        self.assertEqual(reasoning_tokens({"usage": {"prompt_tokens": 5}}), 0)
        self.assertEqual(reasoning_tokens({}), 0)

    def test_zero_reasoning_gate_passes_and_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "clean.jsonl"
            dirty = Path(tmp) / "dirty.jsonl"
            self.write_cache(clean, [cache_entry("deepseek-flash", {"reasoning_tokens": 0,
                                                                   "prompt_tokens": 10})])
            self.write_cache(dirty, [cache_entry("deepseek-flash", {"reasoning_tokens": 31})])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["usage", str(clean), "--require-zero-reasoning"]), 0)
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["usage", str(dirty), "--require-zero-reasoning"]), 2)

    def test_usage_is_tallied_per_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.jsonl"
            self.write_cache(path, [cache_entry("a", {"reasoning_tokens": 0, "prompt_tokens": 3}),
                                    cache_entry("b", {"reasoning_tokens": 5, "prompt_tokens": 4})])
            models = summarise_usage(usage_rows([path]))
            self.assertEqual(models["a"]["prompt_tokens"], 3)
            self.assertEqual(models["b"]["reasoning_tokens"], 5)

    def test_one_frozen_model_across_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            same_a, same_b = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"
            other = Path(tmp) / "c.jsonl"
            same_a.write_text(json.dumps(attacked_row("deepseek-flash", "none")) + "\n", encoding="utf-8")
            same_b.write_text(json.dumps(attacked_row("deepseek-flash", "none")) + "\n", encoding="utf-8")
            other.write_text(json.dumps(attacked_row("deepseek-flash", "medium")) + "\n", encoding="utf-8")
            self.assertEqual(len({json.dumps(v, sort_keys=True)
                                  for v in attack_configs([same_a, same_b]).values()}), 1)
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["config", str(same_a), str(same_b)]), 0)
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["config", str(same_a), str(other)]), 2)

    def test_a_row_without_provenance_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bare.jsonl"
            path.write_text(json.dumps({"id": "d"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "no attack_config"):
                attack_configs([path])


if __name__ == "__main__":
    unittest.main()
