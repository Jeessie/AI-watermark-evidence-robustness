import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_contract import fingerprint, kgw_signature, read_jsonl, sha256_file, write_json, write_jsonl
from c_eprocess.run_calibration import cached_statistics, document_statistics, evaluate, validate_split
from c_eprocess import eprocess


class RunnerTests(unittest.TestCase):
    def test_cache_tracks_document_order_after_source_reordering(self):
        rows = read_jsonl("tests/fixtures/calibration_cache_order.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flags.jsonl"
            write_jsonl(path, rows)
            original = cached_statistics(path, rows, ["betmix"], 600, True)
            self.assertNotEqual(original["betmix"][0], original["betmix"][1])
            # load_panel can reorder the same cached file to match a new source order.
            reordered = cached_statistics(path, rows[::-1], ["betmix"], 600, True)
            np.testing.assert_array_equal(reordered["betmix"], original["betmix"][::-1])

    def test_raw_prefix_is_selected_before_deduplication(self):
        row = {"id": "c4_1", "flags": [1, 0, 1, 1, 0, 1],
               "first_occurrence": [True, False, True, True, True, True]}
        result = document_statistics([row], ["betmix"], horizon=3, dedup=True)
        expected = eprocess.eprocess_bet_mix([1, 1]).max()
        self.assertAlmostEqual(result["betmix"][0], expected)
        self.assertEqual(result["kept_positions"].tolist(), [2])
        with self.assertRaisesRegex(ValueError, "c4_1.*requires 7"):
            document_statistics([row], ["betmix"], horizon=7, dedup=True)

    def test_seen_human_cannot_enter_test_split(self):
        manifest = {"human_split": {"c4_1": "test", "c4_2": "calibration"},
                    "baseline_human_ids": ["c4_1"], "prompt_doc_ids": []}
        with self.assertRaisesRegex(ValueError, "previously examined human c4_1"):
            validate_split(manifest, [{"id": "c4_1"}, {"id": "c4_2"}])

    def test_complete_two_key_workflow_outputs_heldout_and_cluster_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            human = [{"id": f"c4_{i}", "source": "human", "prompt_ids": [1], "token_ids": [2] * 20}
                     for i in range(4)]
            human_path = root / "human.jsonl"
            write_jsonl(human_path, human)
            keys = [{"key_id": 0, "hash_key": 15485863}, {"key_id": 1, "hash_key": 15485867}]
            config = json.loads(Path("configs/KGW_g025.json").read_text())
            write_json(root / "keys.json", {"keys": keys})
            manifest = {"human_split": {f"c4_{i}": "calibration" if i < 2 else "test" for i in range(4)},
                        "baseline_human_ids": ["c4_0", "c4_1"], "prompt_doc_ids": [],
                        "output_sha256": {"human.jsonl": sha256_file(human_path)}}
            write_json(root / "manifest.json", manifest)
            for key in keys:
                directory = root / "flags" / f"k{key['hash_key']}"
                directory.mkdir(parents=True)
                rows = []
                for i, original in enumerate(human):
                    flags = [i % 2] * 20
                    mask = [True] * 20
                    rows.append(dict(original, doc_id=original["id"], watermark_family="kgw",
                        key_id=key["key_id"], hash_key=key["hash_key"], null_mean=0.25, raw_len=20,
                        flags=flags, scores=flags, first_occurrence=mask, dedup_mask=mask,
                        input_signature=fingerprint([1] + [2] * 20),
                        config_signature=kgw_signature(dict(config, hash_key=key["hash_key"]), 151936, key["key_id"])))
                # Resumed/exported key files can have different row orders. Cluster by ID.
                write_jsonl(directory / "human.jsonl", rows if key["key_id"] == 0 else rows[::-1])
            args = argparse.Namespace(keys=str(root / "keys.json"), manifest=str(root / "manifest.json"),
                human=str(human_path), nowm=None, wm=None, wm_config="configs/KGW_g025.json",
                methods="betmix", out=str(root / "results"), flags_dir=str(root / "flags"),
                extract=False, vocab_size=151936, horizon=20, n_boot=100, seed=123, workers=1)
            evaluate(args)
            with open(root / "results/alpha_match_oos.csv") as handle:
                matches = list(csv.DictReader(handle))
            self.assertEqual(len(matches), 4)
            self.assertTrue(all(r["n_calibration"] == r["n_test"] == "2" for r in matches))
            self.assertTrue(all(float(r["test_e_fpr"]) == 0.5 for r in matches))
            with open(root / "results/fpr_20key_bootstrap.csv") as handle:
                fprs = list(csv.DictReader(handle))
            aggregate = [r for r in fprs if r["scope"] == "mean_fixed_keys"]
            self.assertTrue(aggregate)
            self.assertTrue(all(r["n_documents"] == "4" and r["evaluations"] == "8" for r in aggregate))
            primary = next(r for r in aggregate if r["detector"] == "betmix"
                           and r["alpha"] == "0.01" and r["dedup"] == "True")
            self.assertLess(float(primary["ci_lo"]), float(primary["ci_hi"]))
            with open(root / "results/baseline_ci_comparison.csv") as handle:
                comparison = list(csv.DictReader(handle))
            self.assertEqual(len(comparison), 2)
            self.assertEqual(comparison[0]["baseline_n"], "2")
            self.assertEqual(comparison[0]["expanded_n"], "4")


if __name__ == "__main__":
    unittest.main()
