import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

from detection.deployment_table import build_rows, first_budget_at, read_curve, write_table
from detection.extract_synthid_scores import (build_record, dedup_mask_from_contexts,
                                               mean_layer_scores, validate_score_record,
                                               weighted_layer_scores)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_synthid import g_values_md5  # noqa: E402


class ScoreTests(unittest.TestCase):
    def test_mean_and_weighted_scores_stay_bounded(self):
        g_values = [[1, 0, 1], [0, 0, 0]]
        self.assertEqual(mean_layer_scores(g_values), [2 / 3, 0.0])
        self.assertEqual(weighted_layer_scores(g_values, [0.5, 0.25, 0.25]), [0.75, 0.0])

    def test_bad_layer_vectors_and_weights_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "binary"):
            mean_layer_scores([[1, 0], [2, 0]])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            mean_layer_scores([[1, 0], [1]])
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            weighted_layer_scores([[1, 0, 1]], [0.5, 0.6, 0.0])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            weighted_layer_scores([[1, 0, 1]], [1.5, -0.5, 0.0])

    def test_dedup_mask_uses_continuation_contexts_only(self):
        token_ids = [8, 9, 10, 8, 9, 11]
        # ngram_len 3: scored tokens start at index 2; contexts (8,9) (9,10) (10,8) (8,9)
        self.assertEqual(dedup_mask_from_contexts(token_ids, 3), [True, True, True, False])
        # a repeated context is excluded even when the next token differs (11 vs 10)
        self.assertEqual(dedup_mask_from_contexts([1, 2, 3, 1, 2, 4], 3), [True, True, True, False])

    def test_build_record_and_validation(self):
        record = build_record("c4_1", "synthid", 3, "clean", 0.5, [0.5, 0.5], [True, False], 2)
        self.assertEqual(record["doc_id"], "c4_1")
        self.assertEqual(record["null_mean"], 0.5)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            build_record("c4_1", "synthid", 0, "clean", 0.5, [0.5], [True, False], 2)
        with self.assertRaisesRegex(ValueError, "attack_type"):
            build_record("c4_1", "synthid", 0, "nested_75", 0.5, [0.5], [True], 1)
        with self.assertRaisesRegex(ValueError, "null_mean"):
            build_record("c4_1", "synthid", 0, "clean", 0.25, [0.5], [True], 1)
        with self.assertRaisesRegex(ValueError, "\\[0, 1\\]"):
            build_record("c4_1", "synthid", 0, "clean", 0.5, [1.5], [True], 1)
        with self.assertRaisesRegex(ValueError, "raw_len"):
            validate_score_record(dict(record, raw_len=1))
        shifted = build_record("c4_1", "synthid", 0, "clean", 0.5, [0.5, 0.5], [True, True], 6, raw_offset=4)
        self.assertEqual(shifted["raw_offset"], 4)
        with self.assertRaisesRegex(ValueError, "raw_offset"):
            validate_score_record(dict(shifted, raw_len=7))

    def test_fingerprint_is_order_independent_and_rejects_duplicates(self):
        a = build_record("c4_1", "synthid", 0, "clean", 0.5, [0.5, 1.0], [True, True], 2)
        b = build_record("c4_2", "synthid", 0, "clean", 0.5, [0.0, 0.5], [True, True], 2)
        self.assertEqual(g_values_md5([a, b]), g_values_md5([b, a]))
        self.assertNotEqual(g_values_md5([a]), g_values_md5([b]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            g_values_md5([a, dict(a, scores=[0.0, 0.0])])


class DeploymentTableTests(unittest.TestCase):
    def make_curve(self, folder, rows):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "power.csv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["condition", "detector", "alpha", "raw_token_budget", "detected", "total"])
            writer.writerows(rows)
        return path

    def test_l_star_is_the_first_budget_reaching_the_target(self):
        rows = [{"budget": 25, "detected": 90, "total": 100},
                {"budget": 50, "detected": 95, "total": 100},
                {"budget": 100, "detected": 99, "total": 100}]
        self.assertEqual(first_budget_at(rows, 0.9)["budget"], 25)
        self.assertEqual(first_budget_at(rows, 0.96)["budget"], 100)
        self.assertIsNone(first_budget_at(rows, 1.0))

    def test_curve_validation_and_table_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_curve(tmp, [["clean", "betmix", 0.01, 25, 90, 100],
                                         ["clean", "betmix", 0.01, 50, 95, 100]])
            curves = [(path, read_curve(path, "clean"))]
            rows = build_rows(curves, "kgw")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["L_star_raw"], "25")
            out = write_table(rows, Path(tmp) / "deployment_table.csv")
            with out.open() as handle:
                written = list(csv.DictReader(handle))
            self.assertEqual(written[0]["watermark_family"], "kgw")
            self.assertEqual(written[0]["n_docs"], "100")

            blocked = self.make_curve(Path(tmp) / "blocked", [["clean", "betmix", 0.01, 25, 80, 100]])
            rows = build_rows([(blocked, read_curve(blocked, "clean"))], "kgw")
            self.assertEqual(rows[0]["L_star_raw"], ">25")
            self.assertIn("not reached", rows[0]["note"])
            self.assertEqual(rows[0]["threshold_policy"], "nominal_unfitted")

            # An unstamped split file has no attack type on any row: that is an error, not
            # a reason to guess from a sentinel argument.
            with self.assertRaisesRegex(ValueError, "attack_type is required"):
                build_rows([(path, read_curve(path))], "kgw")

            combined = Path(tmp) / "combined.csv"
            combined.write_text(
                "condition,experiment_id,attack_type,detector,alpha,raw_token_budget,detected,total\n"
                "kgw/e/key0/wm/clean,kgw,clean,betmix,0.01,25,95,100\n"
                "kgw/e/key0/controlled/nested_100,kgw,nested_100,betmix,0.01,300,90,100\n",
                encoding="utf-8")
            rows = build_rows([(combined, read_curve(combined))], "kgw")
            self.assertEqual({row["attack_type"] for row in rows}, {"clean", "nested_100"})
            self.assertEqual({row["experiment_id"] for row in rows}, {"kgw"})

            bad = Path(tmp) / "bad.csv"
            bad.write_text("detector,alpha,raw_token_budget,detected\nbetmix,0.01,25,90\n")
            with self.assertRaisesRegex(ValueError, "missing columns"):
                read_curve(bad)


if __name__ == "__main__":
    unittest.main()
