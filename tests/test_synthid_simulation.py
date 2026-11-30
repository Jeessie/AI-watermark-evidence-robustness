import unittest

import numpy as np

from detection import selftest_sim


class SynthIDSimulationTests(unittest.TestCase):
    def test_simulation_emits_ideal_layer_null_and_prespecified_decay(self):
        self.assertTrue(hasattr(selftest_sim, "simulate_synthid"), "SynthID null simulator is missing")
        rows = selftest_sim.simulate_synthid(3, 8, layers=2, seed=544, decay=0.5)
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row["null_mean"], 0.5)
            self.assertEqual(row["raw_len"], 8)
            self.assertTrue(set(row["layer_counts"]) <= {0, 1, 2})
            self.assertTrue(set(row["scores"]) <= {0, 0.5, 1})
            np.testing.assert_allclose(row["layer_weights"], [2 / 3, 1 / 3])
        self.assertEqual(rows, selftest_sim.simulate_synthid(3, 8, layers=2, seed=544, decay=0.5))


if __name__ == "__main__":
    unittest.main()
