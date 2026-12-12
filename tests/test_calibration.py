import unittest

import numpy as np

from detection.calibration import (bootstrap_mean_ci, cluster_bootstrap, heldout_match,
                                  heldout_match_values, match_lower_threshold,
                                  match_z_threshold)


class CalibrationTests(unittest.TestCase):
    def test_bootstrap_preserves_identical_key_clusters(self):
        # Perfectly dependent keys must have exactly the same interval as one key.
        one = np.array([[0], [0], [0], [1]])
        single = cluster_bootstrap(one, n_boot=1000)
        repeated = cluster_bootstrap(np.repeat(one, 20, axis=1), n_boot=1000)
        np.testing.assert_array_equal(single["mean_ci"], repeated["mean_ci"])
        self.assertEqual(repeated["mean"], 0.25)

    def test_one_value_per_document_uses_the_same_resampler(self):
        # A one-column cluster panel and a plain per-document vector must agree exactly,
        # or a Signal Retention interval would not mean the same thing as an FPR interval.
        values = np.array([0.0, 0.0, 1.0, 1.0])
        low, high = bootstrap_mean_ci(values, n_boot=500, seed=7)
        panel = cluster_bootstrap(values.reshape(-1, 1), n_boot=500, seed=7)
        np.testing.assert_allclose([low, high], panel["mean_ci"])
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([0.5], n_boot=500)

    def test_zero_events_and_bad_panels(self):
        result = cluster_bootstrap(np.zeros((10, 2)), n_boot=100)
        np.testing.assert_array_equal(result["mean_ci"], [0, 0])
        for panel in ([], [[0, np.nan]], [[0, 2]]):
            with self.assertRaises(ValueError):
                cluster_bootstrap(panel, n_boot=100)

    def test_test_values_cannot_change_fitted_threshold(self):
        fit = heldout_match([1, 1, 100, 1], [0, 1, 2, 3], [1, 200], [0, 5])
        changed = heldout_match([1, 1, 100, 1], [0, 1, 2, 3], [900, 900], [99, 99])
        self.assertEqual(fit["z_threshold"], changed["z_threshold"])
        self.assertEqual(fit["z_threshold"], 2)
        self.assertEqual(fit["test_e_rejections"].tolist(), [False, True])

    def test_zero_target_and_ties_are_conservative(self):
        self.assertEqual(match_z_threshold([0, 1, 2], 0), 2)
        self.assertEqual(match_z_threshold([0, 2, 2, 2], 0.25), 2)
        self.assertEqual(match_z_threshold([0, 1, 2, 3], 0.25), 2)
        with self.assertRaisesRegex(ValueError, "finite"):
            match_z_threshold([np.nan], 0.01)

    def test_lower_tail_matching_uses_only_calibration(self):
        values = [0.10, 0.20, 0.30, 0.40]
        self.assertEqual(match_lower_threshold(values, 0.25), 0.10)
        self.assertLess(match_lower_threshold(values, 0), min(values))
        fit = heldout_match_values([1, 1, 100, 1], values, [1, 200], [0.05, 0.5])
        changed = heldout_match_values([1, 1, 100, 1], values, [900, 900], [0.001, 0.001])
        self.assertEqual(fit["threshold"], changed["threshold"])
        self.assertEqual(fit["threshold"], 0.10)
        self.assertEqual(fit["test_e_rejections"].tolist(), [False, True])
        self.assertEqual(fit["test_baseline_rejections"].tolist(), [True, False])
        with self.assertRaisesRegex(ValueError, "tail"):
            heldout_match_values([1], [0.1], [1], [0.1], tail="both")


if __name__ == "__main__":
    unittest.main()
