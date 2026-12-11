import numpy as np
import pytest

from digital_twin.calibration import conformal_quantile, conformal_rank, experiment_score, max_level


def test_ninety_percent_needs_more_than_seven_experiments():
    assert conformal_rank(7, 0.90) is None  # ceil(8 * 0.9) = 8 > 7
    assert conformal_rank(7, 0.875) == 7
    assert conformal_rank(7, 0.75) == 6
    assert conformal_rank(9, 0.90) == 9
    assert max_level(7) == pytest.approx(0.875)
    assert conformal_quantile(np.arange(7.0), 0.90) is None
    assert conformal_quantile([5.0, 1.0, 3.0, 2.0, 4.0, 7.0, 6.0], 0.875) == 7.0


def test_experiment_scores():
    y = np.arange(10.0)
    s = experiment_score(y, np.zeros(10), np.ones(10), "fraction", 0.9)
    assert np.mean(y <= s) >= 0.9
    assert experiment_score(y, np.zeros(10), np.ones(10), "max") == 9.0


def test_experiment_level_coverage_on_exchangeable_groups():
    # Groups with a random per-group error scale (correlated pixels within a group): the
    # experiment-level quantile at level n/(n+1) holds for about that fraction of new groups.
    rng = np.random.default_rng(1)
    n, trials, hits = 7, 4000, 0
    for _ in range(trials):
        scales = rng.lognormal(0, 0.5, n + 1)
        scores = [experiment_score(rng.normal(0, c, 200), 0, 1) for c in scales]
        q = conformal_quantile(scores[:n], max_level(n))
        hits += scores[n] <= q
    assert hits / trials == pytest.approx(0.875, abs=0.02)
