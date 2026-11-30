"""Label-free plug-in expected-F1 threshold (isoproteus.metrics.cds.expected_f1_threshold)."""
import numpy as np

from isoproteus.metrics.cds import expected_f1_threshold


def test_expected_f1_threshold_brute_force():
    rng = np.random.default_rng(0)
    p = np.round(rng.beta(0.3, 3, 5000), 2)          # step-like levels, as from an isotonic map
    best = max((2 * p[p >= t].sum() / ((p >= t).sum() + p.sum()), t) for t in np.unique(p))
    t, ef = expected_f1_threshold(p)
    assert t == best[1] and abs(ef - best[0]) < 1e-12
