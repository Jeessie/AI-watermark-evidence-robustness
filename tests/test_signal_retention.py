"""Signal retention is a paired descriptive ratio, not a detection guarantee."""
import json
from pathlib import Path
import tempfile
import unittest

from detection.signal_retention import bootstrap_summary, build_pairs, score_mean


def record(doc_id, scores, mask=None, **extra):
    row = {
        "doc_id": doc_id,
        "watermark_family": extra.pop("watermark_family", "kgw"),
        "experiment_id": extra.pop("experiment_id", "kgw_g025"),
        "key_id": extra.pop("key_id", 0),
        "null_mean": extra.pop("null_mean", 0.25),
        "scores": scores,
        "dedup_mask": mask if mask is not None else [True] * len(scores),
        "raw_len": len(scores),
    }
    row.update(extra)
    return row


class SignalRetentionTests(unittest.TestCase):
    def write(self, path, rows):
        Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_score_mean_respects_the_deduplication_mask(self):
        row = record("d", [1, 0, 0], [True, False, True])
        self.assertEqual(score_mean(row, dedup=True), (0.5, 2))
        self.assertEqual(score_mean(row, dedup=False), (1 / 3, 3))

    def test_retention_is_the_fraction_of_the_clean_score_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "clean.jsonl"
            attacked = Path(tmp) / "attacked.jsonl"
            self.write(clean, [record("d1", [0.5, 0.5]), record("d2", [0.5, 0.25])])
            self.write(attacked, [
                record("d1", [0.375, 0.375], attack_type="nested_100", attack_frac=1.0),
                record("d2", [0.3125, 0.25], attack_type="nested_100", attack_frac=1.0),
            ])
            detailed, summaries, diagnostics = build_pairs([clean], [attacked])
            self.assertEqual(diagnostics["unpaired_attack_records"], 0)
            self.assertEqual([row["doc_id"] for row in detailed], ["d1", "d2"])
            self.assertAlmostEqual(detailed[0]["signal_retention"], 0.5)
            self.assertAlmostEqual(detailed[1]["signal_retention"], 0.25)
            self.assertAlmostEqual(summaries[0]["mean_signal_retention"], 0.375)
            self.assertEqual(summaries[0]["n_paired_documents"], 2)
            self.assertIn("not a detection guarantee", summaries[0]["note"])

    def test_missing_clean_record_is_reported_not_imputed(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "clean.jsonl"
            attacked = Path(tmp) / "attacked.jsonl"
            self.write(clean, [record("d1", [0.5, 0.5])])
            self.write(attacked, [record("d2", [0.25, 0.25], attack_type="adaptive_proxy")])
            detailed, summaries, diagnostics = build_pairs([clean], [attacked])
            self.assertEqual(detailed[0]["status"], "missing_clean")
            self.assertEqual(detailed[0]["signal_retention"], "")
            self.assertEqual(summaries, [])
            self.assertEqual(diagnostics["unpaired_attack_records"], 1)

    def test_degenerate_clean_offset_is_not_divided_by_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "clean.jsonl"
            attacked = Path(tmp) / "attacked.jsonl"
            self.write(clean, [record("d1", [0.25, 0.25])])
            self.write(attacked, [record("d1", [0.25, 0.25], attack_type="adaptive_proxy")])
            detailed, summaries, _ = build_pairs([clean], [attacked])
            self.assertEqual(detailed[0]["status"], "degenerate_clean")
            self.assertEqual(summaries, [])

    def test_bootstrap_interval_is_reported_only_for_paired_groups(self):
        summaries = [{"watermark_family": "kgw", "experiment_id": "e", "key_id": 0,
                      "attack_type": "nested_100", "attack_frac": 1.0,
                      "n_paired_documents": 3}]
        detailed = [{"watermark_family": "kgw", "experiment_id": "e", "key_id": 0,
                     "attack_type": "nested_100", "attack_frac": 1.0,
                     "status": "ok", "signal_retention": value}
                    for value in (0.2, 0.4, 0.6)]
        rows = bootstrap_summary(summaries, detailed, n_boot=200, seed=7)
        self.assertLessEqual(rows[0]["ci_lo"], rows[0]["ci_hi"])
        self.assertTrue(0 <= rows[0]["ci_lo"] <= rows[0]["ci_hi"] <= 1)


if __name__ == "__main__":
    unittest.main()
