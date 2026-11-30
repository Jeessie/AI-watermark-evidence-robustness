"""Pure Task 1 statistics: document clusters and held-out threshold calibration.

The key collection is fixed. Resampling documents estimates text-sampling uncertainty,
not uncertainty over a population of secret keys, and does not prove anytime validity.
"""
import math

import numpy as np


def cluster_bootstrap(rejections, *, n_boot=5000, seed=123):
    """Resample rows (documents), keeping all key evaluations of a document together.

    Returns point estimates and percentile 95% intervals for every fixed key and their
    equal-weight mean. A complete doc x key panel is required at the input boundary.
    """
    panel = np.asarray(rejections)
    if panel.ndim != 2 or min(panel.shape) < 1:
        raise ValueError("bootstrap: expected a nonempty document x key matrix")
    if not np.isin(panel, [0, 1]).all():
        raise ValueError("bootstrap: rejection matrix must contain only 0/1")
    if type(n_boot) is not int or n_boot < 100:
        raise ValueError("bootstrap: n_boot must be an integer >= 100")
    panel = panel.astype(float)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, panel.shape[1]))
    for start in range(0, n_boot, 64):
        count = min(64, n_boot - start)
        indices = rng.integers(0, panel.shape[0], size=(count, panel.shape[0]))
        draws[start:start + count] = panel[indices].mean(axis=1)
    return {
        "per_key": panel.mean(axis=0),
        "per_key_ci": np.quantile(draws, [0.025, 0.975], axis=0),
        "mean": float(panel.mean()),
        "mean_ci": np.quantile(draws.mean(axis=1), [0.025, 0.975]),
    }


def match_z_threshold(calibration_z, target_fpr):
    """Empirical upper-tail threshold, rejecting strictly above it (ties conservative).

    If calibration has zero e-process rejections, choose its maximum z: zero observed
    rejections is not silently replaced by an invented 0.1% target.
    """
    values = np.asarray(calibration_z, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("calibration z: expected a nonempty finite vector")
    if not math.isfinite(target_fpr) or not 0 <= target_fpr <= 1:
        raise ValueError("calibration target FPR must be in [0, 1]")
    if target_fpr == 1:
        return float(np.nextafter(values.min(), -np.inf))
    ordered = np.sort(values)
    allowed = min(len(values), int(math.floor(target_fpr * len(values) + 1e-10)))
    return float(ordered[len(values) - allowed - 1])


def heldout_match(calibration_peak, calibration_z, test_peak, test_z,
                  *, alpha=0.01):
    """Fit using calibration only; report both held-out decisions with the frozen fit."""
    vectors = [np.asarray(x, dtype=float) for x in
               (calibration_peak, calibration_z, test_peak, test_z)]
    for name, vector in zip(("calibration peak", "calibration z", "test peak", "test z"), vectors):
        if vector.ndim != 1 or not len(vector) or not np.isfinite(vector).all():
            raise ValueError(f"{name}: expected a nonempty finite vector")
    cp, cz, tp, tz = vectors
    if len(cp) != len(cz) or len(tp) != len(tz):
        raise ValueError("held-out match: peak and z vectors must align within each split")
    if not 0 < alpha < 1:
        raise ValueError("held-out match: alpha must be in (0, 1)")
    target = float(np.mean(cp >= 1 / alpha))
    threshold = match_z_threshold(cz, target)
    return {
        "target_fpr": target, "z_threshold": threshold,
        "calibration_z_fpr": float(np.mean(cz > threshold)),
        "test_e_rejections": tp >= 1 / alpha,
        "test_z_rejections": tz > threshold,
    }
