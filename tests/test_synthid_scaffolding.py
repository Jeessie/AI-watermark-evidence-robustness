import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import generate_synthid

from generate_synthid import dry_run, load_config, read_prompts, validate_config


N5 = Path("configs/SynthID_m30_n5.json")
N2 = Path("configs/SynthID_m30_n2.json")


class ConfigTests(unittest.TestCase):
    def test_shipped_configs_are_valid_and_differ_only_as_documented(self):
        n5, n2 = load_config(N5), load_config(N2)
        self.assertEqual((n5["watermark"]["ngram_len"], n5["watermark"]["tournament_layers"]), (5, 30))
        self.assertEqual((n2["watermark"]["ngram_len"], n2["watermark"]["tournament_layers"]), (2, 30))
        self.assertEqual(n5["generation"], n2["generation"])
        self.assertEqual(n5["keys"]["key_ids"], n2["keys"]["key_ids"])
        self.assertEqual(n5["null_mean"], n2["null_mean"])
        self.assertNotEqual(n5["output"]["path"], n2["output"]["path"])

    def test_cross_family_and_bad_null_mean_are_rejected(self):
        config = load_config(N5)
        for field, wrong, message in (("watermark_family", "kgw", "watermark_family"),
                                      ("null_mean", 0.25, "null_mean")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                validate_config(dict(config, **{field: wrong}))

    def test_changed_continuation_length_is_rejected(self):
        config = load_config(N5)
        generation = dict(config["generation"], new_tokens=500)
        with self.assertRaisesRegex(ValueError, "600"):
            validate_config(dict(config, generation=generation))

    def test_kgw_keys_cannot_be_mistaken_for_synthid_keys(self):
        config = load_config(N5)
        keys = dict(config["keys"], key_ids=list(range(6)))
        with self.assertRaisesRegex(ValueError, "20 SynthID keys"):
            validate_config(dict(config, keys=keys))


class PromptPanelTests(unittest.TestCase):
    def test_frozen_prompt_panel_matches_the_contract(self):
        rows = read_prompts("data/task1/prompts.jsonl", limit=3)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(len(row["prompt_ids"]) == 50 for row in rows))

    def test_short_prompts_and_duplicates_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            short = folder / "short.jsonl"
            short.write_text(json.dumps({"id": "a", "prompt_ids": [1, 2]}) + "\n")
            with self.assertRaisesRegex(ValueError, "exactly 50"):
                read_prompts(short)
            duplicate = folder / "dup.jsonl"
            row = json.dumps({"id": "a", "prompt_ids": list(range(50))})
            duplicate.write_text(row + "\n" + row + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate prompt ids"):
                read_prompts(duplicate)


class BlockedRunTests(unittest.TestCase):
    def test_generation_exits_cleanly_instead_of_writing_data(self):
        target = Path("data/wm_synthid_n5.jsonl")
        existed = target.exists()
        stderr = io.StringIO()
        with patch.object(sys, "argv", ["generate_synthid.py", "--config", str(N5)]), \
             contextlib.redirect_stderr(stderr):
            code = generate_synthid.main()
        self.assertEqual(code, 2)
        self.assertIn("blocked:", stderr.getvalue())
        self.assertEqual(target.exists(), existed)


class DryRunTests(unittest.TestCase):
    def test_dry_run_reports_the_protocol_and_writes_nothing(self):
        config = load_config(N5)
        prompts = read_prompts("data/task1/prompts.jsonl", limit=2)
        target = Path("data/wm_synthid_n5.jsonl")
        existed = target.exists()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            dry_run(config, prompts, target)
        text = out.getvalue()
        self.assertIn("tournament layers : 30", text)
        self.assertIn("ngram_len         : 5", text)
        self.assertIn("no files written", text)
        self.assertEqual(target.exists(), existed)


if __name__ == "__main__":
    unittest.main()
