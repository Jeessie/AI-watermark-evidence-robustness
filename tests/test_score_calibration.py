"""Held-out calibration must fit inside one key and must count rejected rows."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from detection.run_eval import CurveCache
from detection.run_score_calibration import check_unique_documents, main, read_score_records


def record(doc_id, scores, *, key=0, valid=True, attack=None, frac=None):
    row = {
        "doc_id": doc_id, "watermark_family": "kgw", "experiment_id": "kgw_g025",
        "key_id": key, "null_mean": 0.25, "scores": scores, "flags": scores,
        "dedup_mask": [True] * len(scores), "raw_len": len(scores), "raw_offset": 0,
        "valid": valid,
    }
    if attack is not None:
        row["attack_type"], row["attack_frac"] = attack, frac
    return row


def write(path, rows):
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ScoreCalibrationTests(unittest.TestCase):
    def test_invalid_rows_are_skipped_but_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.jsonl"
            write(path, [record("d1", [1, 1]), record("d2", [1, 0], valid=False)])
            rows, skipped = read_score_records(path)
            self.assertEqual([row["doc_id"] for row in rows], ["d1"])
            self.assertEqual(skipped, 1)

    def test_duplicate_documents_inside_one_group_are_rejected(self):
        rows = [record("d1", [1, 1]), record("d1", [1, 0])]
        with self.assertRaisesRegex(ValueError, "duplicate document"):
            check_unique_documents(rows, "calibration")
        # One document may legitimately appear once per attack strength.
        self.assertEqual(len(check_unique_documents(
            [record("d1", [1, 1], attack="nested_25", frac=0.25)], "attacked")), 1)

    def test_thresholds_are_fitted_per_key_not_over_pooled_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # Sixteen green tokens is enough evidence to reject at alpha = 1 % whatever the
            # per-document random draw; sixteen red tokens never reject. A pooled fit would
            # hand both keys the same threshold.
            write(folder / "cal.jsonl",
                  [record("c0", [1] * 16, key=0), record("c1", [0] * 16, key=1)])
            write(folder / "test.jsonl",
                  [record("t0", [1] * 15 + [0], key=0), record("t1", [0] * 15 + [1], key=1)])
            out = folder / "alpha_match.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--calibration", str(folder / "cal.jsonl"),
                      "--test", str(folder / "test.jsonl"),
                      "--methods", "avg", "--horizon", "16", "--workers", "1",
                      "--out", str(out)])
            with (folder / "alpha_match.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            by_key = {int(row["key_id"]): row for row in rows}
            # Key 0 rejects everything on calibration, key 1 rejects nothing: a pooled fit
            # would hand both keys the same threshold.
            self.assertNotEqual(by_key[0]["threshold"], by_key[1]["threshold"])
            self.assertEqual(float(by_key[0]["target_calibration_fpr"]), 1.0)
            self.assertEqual(float(by_key[1]["target_calibration_fpr"]), 0.0)

    def test_positive_and_attacked_panels_report_their_skipped_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write(folder / "cal.jsonl", [record("c0", [1] * 16)])
            write(folder / "test.jsonl", [record("t0", [1] * 15 + [0])])
            write(folder / "wm.jsonl", [record("w0", [1] * 16),
                                        record("w1", [1] * 16, valid=False)])
            write(folder / "att.jsonl", [record("w0", [1] * 15 + [0], attack="nested_100", frac=1.0),
                                         record("w1", [0] + [1] * 15, attack="nested_100",
                                                frac=1.0, valid=False)])
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                main(["--calibration", str(folder / "cal.jsonl"),
                      "--test", str(folder / "test.jsonl"),
                      "--positive", str(folder / "wm.jsonl"),
                      "--attacked", str(folder / "att.jsonl"),
                      "--methods", "avg", "--horizon", "16", "--workers", "1",
                      "--out", str(folder / "out.csv")])
            text = stdout.getvalue()
            summary = json.loads(text[text.index("{"):text.rindex("}") + 1])
            self.assertEqual(summary["positive_skipped_invalid"], 1)
            self.assertEqual(summary["attacked_skipped_invalid"], 1)
            self.assertEqual(summary["calibration_skipped_invalid"], 0)

    def test_curve_cache_survives_the_import(self):
        rows = [record("d1", [1, 0, 1, 1])]
        cache = CurveCache(["avg"])
        self.assertEqual(cache.get("f", rows, True)["avg"].shape, (1, 600))
        np.testing.assert_array_equal(cache.cumulative("f", rows, True)[0, :5], [1, 2, 3, 4, 4])


if __name__ == "__main__":
    unittest.main()
