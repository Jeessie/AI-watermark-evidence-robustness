"""Regression boundaries: centering, binary-null conversion, and prefix testing."""
import unittest
import math

import numpy as np

from detection import eprocess as ep


class BoundedBettingTests(unittest.TestCase):
    def test_score_mixture_uses_declared_null_mean(self):
        # Two experts lambda=2/3,4/3: wealth after the second score is 67/72.
        self.assertTrue(hasattr(ep, "synthid_pvalues"), "SynthID p-value adapter is missing")
        actual = ep.eprocess_bet_mix([0.75, 0.25], null_mean=0.5, n_grid=3)
        np.testing.assert_allclose(actual, [1.25, 67 / 72], rtol=1e-14)
        np.testing.assert_array_equal(ep.eprocess_bet_mix([0.5] * 4, null_mean=0.5), [1] * 4)

    def test_kgw_default_remains_identical(self):
        flags = [1, 0, 1, 1, 0]
        for function in (ep.eprocess_bet, ep.eprocess_bet_mix):
            np.testing.assert_array_equal(function(flags), function(flags, null_mean=0.25))
            np.testing.assert_array_equal(function(flags, gamma=0.25), function(flags))

    def test_invalid_score_domain_is_rejected(self):
        for function in (ep.eprocess_bet, ep.eprocess_bet_mix):
            for scores in ([float("nan")], [-0.01], [1.01]):
                with self.subTest(function=function.__name__, scores=scores):
                    with self.assertRaisesRegex(ValueError, "scores"):
                        function(scores, null_mean=0.5)
            with self.assertRaisesRegex(ValueError, "null_mean"):
                function([0.5], null_mean=0)


class SynthIDNullTests(unittest.TestCase):
    def test_discrete_pvalues_use_binomial_counts(self):
        self.assertTrue(hasattr(ep, "synthid_pvalues"), "SynthID p-value adapter is missing")
        # Binomial(2,.5): masses 1/4,1/2,1/4, inclusive upper tails 1,3/4,1/4.
        np.testing.assert_array_equal(ep.synthid_pvalues([0, 1, 2], layers=2, mode="disc"),
                                      [1, 0.75, 0.25])

    def test_randomized_pvalues_partition_the_null_mass(self):
        self.assertTrue(hasattr(ep, "synthid_pvalues"), "SynthID p-value adapter is missing")
        actual = ep.synthid_pvalues([0, 1, 2], layers=2, seed=544)
        self.assertTrue(0.75 <= actual[0] <= 1)
        self.assertTrue(0.25 <= actual[1] <= 0.75)
        self.assertTrue(0 <= actual[2] <= 0.25)
        np.testing.assert_array_equal(actual, ep.synthid_pvalues([0, 1, 2], layers=2, seed=544))

    def test_frequentist_uses_all_layers_at_each_prefix(self):
        self.assertTrue(hasattr(ep, "synthid_frequentist_curve"), "Frequentist baseline is missing")
        # First token: 2/2 successes => 1/4. Two tokens: 2/4 => 11/16.
        np.testing.assert_allclose(ep.synthid_frequentist_curve([2, 0], layers=2), [0.25, 11 / 16])
        self.assertEqual(len(ep.synthid_frequentist_curve([], layers=2)), 0)


class StrongEvidenceTests(unittest.TestCase):
    def test_strong_synthid_evidence_keeps_finite_output_and_early_stop(self):
        p = np.random.default_rng(544).uniform(1e-8, 1e-6, 600)
        for function in (ep.eprocess_nonadaptive, ep.eprocess_weight_adaptive,
                         ep.eprocess_wadapt_mix, ep.eprocess_og, ep.eprocess_average):
            with self.subTest(detector=function.__name__):
                curve = function(p)
                self.assertTrue(np.isfinite(curve).all())
                self.assertLess(ep.first_cross(curve, 0.01), 30)

    def test_saturating_output_does_not_discard_log_wealth(self):
        # Wealth exceeds float64, then falls back into its range. Clipping the internal
        # accumulated log (rather than just output) would give the wrong final wealth.
        p = np.r_[np.full(200, 1e-300), np.ones(10000)]
        actual = ep.eprocess_nonadaptive(p)
        expected = math.exp(200 * math.log(0.9 + 0.1 * -math.log(1e-300)) + 10000 * math.log(0.9))
        self.assertTrue(np.isfinite(actual).all())
        self.assertAlmostEqual(actual[-1] / expected, 1, places=8)


if __name__ == "__main__":
    unittest.main()
