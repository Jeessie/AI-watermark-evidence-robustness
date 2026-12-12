"""The raw-token clock must map evidence to the prefix a reader actually saw."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from detection.run_eval import (CurveCache, kept_counts, raw_prefix, raw_stops,
                                table_attack_raw, table_power_raw)


class RawClockTests(unittest.TestCase):
    def test_dedup_gaps_burn_budget_without_adding_evidence(self):
        rows = [{"flags": [1, 0, 1], "first_occurrence": [True, False, True]}]
        cumulative = kept_counts(rows, dedup=True, T=5)
        np.testing.assert_array_equal(cumulative, [[1, 1, 2, 2, 2]])

    def test_raw_prefix_returns_the_initial_e_value_before_any_scored_position(self):
        curve = np.array([[1.0, 2.0, 3.0]])
        cumulative = np.array([[1, 1, 2, 2, 2]])
        np.testing.assert_allclose(raw_prefix(curve, cumulative, 1), [1.0])
        np.testing.assert_allclose(raw_prefix(curve, cumulative, 2), [1.0])
        np.testing.assert_allclose(raw_prefix(curve, cumulative, 3), [2.0])
        np.testing.assert_allclose(raw_prefix(curve, cumulative, 5), [2.0])

    def test_raw_stop_is_the_first_read_position_reaching_the_threshold(self):
        curve = np.array([[1.0, 10.0]])
        cumulative = np.array([[1, 1, 2, 2]])
        np.testing.assert_array_equal(raw_stops(curve, cumulative, 0.1), [3])
        np.testing.assert_array_equal(raw_stops(curve, cumulative, 0.01), [-1])

    def test_dedup_off_counts_every_token(self):
        rows = [{"flags": [1, 0, 1], "first_occurrence": [True, False, True]}]
        cumulative = kept_counts(rows, dedup=False, T=3)
        np.testing.assert_array_equal(cumulative, [[1, 2, 3]])

    def test_raw_offset_tokens_are_read_before_the_first_scored_position(self):
        # SynthID-Text spends ``ngram_len - 1`` context tokens before any position scores,
        # so the raw index of scored position j is raw_offset + j, not j.
        rows = [{"scores": [1, 1, 0, 1], "dedup_mask": [True] * 4, "raw_offset": 2, "raw_len": 6}]
        np.testing.assert_array_equal(kept_counts(rows, dedup=True, T=8), [[0, 0, 1, 2, 3, 4, 4, 4]])
        np.testing.assert_array_equal(kept_counts(rows, dedup=False, T=4), [[0, 0, 1, 2]])

    def test_negative_raw_offset_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "raw_offset"):
            kept_counts([{"scores": [1], "dedup_mask": [True], "raw_offset": -1}], T=4)

    def test_raw_tables_state_both_clocks(self):
        rows = [{"id": "d1", "doc_id": "d1", "flags": [1, 1, 0, 1],
                 "first_occurrence": [True] * 4, "raw_offset": 2, "raw_len": 6,
                 "attack_frac": 1.0}]
        with tempfile.TemporaryDirectory() as tmp:
            cache = CurveCache(["avg", "betmix"])
            table_power_raw([("flags.jsonl", rows)], cache, tmp)
            table_attack_raw([("flags.jsonl", rows)], cache, tmp)
            with (Path(tmp) / "power_curve_raw.csv").open(encoding="utf-8") as handle:
                power = list(csv.DictReader(handle))
            with (Path(tmp) / "attack_raw.csv").open(encoding="utf-8") as handle:
                attack = list(csv.DictReader(handle))
            with (Path(tmp) / "stops_raw.csv").open(encoding="utf-8") as handle:
                stops = list(csv.DictReader(handle))
            self.assertEqual(list(power[0]), ["file", "dedup", "detector", "raw_token_budget",
                                              "mean_scored_positions", "tpr"])
            self.assertEqual(power[0]["dedup"], "dedup")
            # By raw token 25 all four scored positions (raw 2..5) have been read; the
            # offset means budget 4 would only have reached two of them.
            at_25 = [row for row in power if row["detector"] == "eprocess_avg"
                     and row["raw_token_budget"] == "25"][0]
            self.assertEqual(at_25["mean_scored_positions"], "4.0")
            self.assertEqual(list(attack[0]), ["file", "dedup", "attack_frac", "detector",
                                               "raw_token_budget", "mean_scored_positions", "tpr"])
            # L* and green_ratio share the budget column with the numbers, so their value
            # must land in the tpr column like attack.csv, not in the position count.
            l_star_row = [row for row in attack if row["raw_token_budget"] == "L*"][0]
            self.assertEqual(l_star_row["mean_scored_positions"], "")
            self.assertIn(l_star_row["tpr"], {"unreliable", "25", "50", "75", "100", "150",
                                             "200", "300", "400", "500", "600"})
            self.assertEqual(stops[0]["doc_id"], "d1")
            self.assertEqual(stops[0]["scored_positions"], "4")


if __name__ == "__main__":
    unittest.main()
