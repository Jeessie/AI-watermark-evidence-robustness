import unittest

import numpy as np

from c_eprocess.calibration import cluster_bootstrap, heldout_match, match_z_threshold


class CalibrationTests(unittest.TestCase):
    def test_bootstrap_preserves_identical_key_clusters(self):
        # Perfectly dependent keys must have exactly the same interval as one key.
        one = np.array([[0], [0], [0], [1]])
        single = cluster_bootstrap(one, n_boot=1000)
        repeated = cluster_bootstrap(np.repeat(one, 20, axis=1), n_boot=1000)
        np.testing.assert_array_equal(single["mean_ci"], repeated["mean_ci"])
        self.assertEqual(repeated["mean"], 0.25)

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


if __name__ == "__main__":
    unittest.main()
