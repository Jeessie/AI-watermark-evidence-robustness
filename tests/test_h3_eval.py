"""Budget alignment and stopping/censoring are observable evaluation contracts."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


class H3EvaluationTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec("detection.run_h3"), "H3 evaluator is missing")
        from detection import run_h3
        return run_h3

    def test_raw_offset_and_dedup_gaps_do_not_advance_evidence(self):
        h3 = self.module()
        row = {"doc_id": "test", "watermark_family": "synthid", "key_id": 0,
               "null_mean": 0.5, "scores": [1, 0, 1], "dedup_mask": [True, False, True],
               "layer_counts": [2, 0, 2], "tournament_layers": 2, "raw_offset": 4, "raw_len": 7}
        curves, kept = h3.record_curves(row, methods=["betmix"], horizon=6, n_grid=3)
        np.testing.assert_allclose(curves["betmix"], [1, 1, 1, 1, 1.5, 1.5])
        np.testing.assert_array_equal(kept, [0, 0, 0, 0, 1, 1])
        # The beyond-budget final success must not enter the one-shot binomial test.
        self.assertEqual(curves["fixed_binomial"][-1], 0.25)

    def test_empty_evidence_cannot_reject(self):
        h3 = self.module()
        row = {"doc_id": "empty", "watermark_family": "kgw", "null_mean": 0.25,
               "scores": [1, 1], "dedup_mask": [False, False], "raw_len": 2}
        curves, kept = h3.record_curves(row, methods=["avg", "betmix"], horizon=4)
        np.testing.assert_array_equal(curves["betmix"], [1, 1, 1, 1])
        np.testing.assert_array_equal(curves["fixed_z"], [1, 1, 1, 1])
        self.assertFalse(kept.any())

    def test_missing_detections_remain_in_denominator(self):
        h3 = self.module()
        stats = h3.stopping_summary(np.array([5, -1, 20, -1]))
        self.assertEqual(stats["n_docs"], 4)
        self.assertEqual(stats["detected"], 2)
        self.assertEqual(stats["p_no_stop"], 0.5)
        self.assertEqual(stats["p50_raw_detected"], 12.5)

    def test_peeking_uses_prefix_minimum_but_fixed_test_uses_endpoint(self):
        h3 = self.module()
        p = np.array([[0.005, 0.5]])
        np.testing.assert_array_equal(h3.first_stops(p, "fixed_binomial", 0.01), [-1])
        np.testing.assert_array_equal(h3.first_stops(p, "peeking_binomial", 0.01), [1])

    def test_deployment_reader_keeps_distinct_key_curves_separate(self):
        h3 = self.module()
        from detection.deployment_table import read_curve
        protocol = {"methods": ["betmix"], "raw_horizon": 4, "n_grid": 201,
                    "synthid_layer_decay": 0.9, "alphas": [0.01], "lengths": [2, 4]}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "input.jsonl"
            rows = [{"doc_id": "same", "watermark_family": "kgw", "key_id": key,
                     "cohort": "human_test", "null_mean": 0.25, "scores": [0, 1, 0, 1],
                     "dedup_mask": [True] * 4, "raw_len": 4} for key in (0, 1)]
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            h3.evaluate_files([("null", path)], folder / "out", protocol)
            curves = read_curve(folder / "out/power_curve.csv")
            self.assertEqual(len({r["condition"] for r in curves}), 2)
            # Streaming stops still includes every group, with one header.
            import csv
            with (folder / "out/stops.csv").open(encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 6)


if __name__ == "__main__":
    unittest.main()
