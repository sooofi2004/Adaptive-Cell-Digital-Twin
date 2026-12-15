import numpy as np

from digital_twin import metrics


def _disc(radius, n=101):
    yy, xx = np.mgrid[:n, :n]
    return (np.hypot(xx - 50, yy - 50) < radius).astype(float) * 2000.0


def test_front_distance_of_concentric_discs():
    d = metrics.front_distance(_disc(30), _disc(20), threshold=1000.0, dx=10.0)
    assert abs(d - 100.0) < 15.0  # 10 px apart at 10 um per px
    assert metrics.front_distance(_disc(25), _disc(25), 1000.0, 10.0) == 0.0


def test_interval_coverage_of_calibrated_ensemble():
    rng = np.random.default_rng(0)
    ens = rng.normal(0, 1, (2000, 5000))
    truth = rng.normal(0, 1, 5000)
    cov, width = metrics.interval_coverage(ens, truth, 0.9)
    assert abs(cov - 0.9) < 0.02
    assert abs(width - 2 * 1.645) < 0.05


def test_noise_estimate_recovers_white_noise_on_linear_trend():
    rng = np.random.default_rng(1)
    t = np.arange(50)[:, None, None]
    frames = 1000.0 + 5.0 * t + rng.normal(0, 30.0, (50, 20, 20))
    assert abs(metrics.noise_sd_estimate(frames) - 30.0) < 1.5


def test_error_metrics():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])
    assert np.isclose(metrics.rmse(a, b), np.sqrt(4 / 3))
    assert np.isclose(metrics.mae(a, b), 2 / 3)
    assert np.isclose(metrics.rel_l2(a, b), 2 / np.sqrt(30))



def test_relative_l2_is_defined_for_zero_truth():
    assert metrics.rel_l2(np.zeros(4), np.zeros(4)) == 0.0
    assert np.isinf(metrics.rel_l2(np.ones(4), np.zeros(4)))


def test_metrics_reject_invalid_shapes_and_nonfinite_values():
    import pytest

    with pytest.raises(ValueError):
        metrics.rmse(np.ones(2), np.ones(3))
    with pytest.raises(ValueError):
        metrics.interval_coverage(np.ones((5, 3)), np.ones(4))
    with pytest.raises(ValueError):
        metrics.interval_coverage(np.ones((5, 3)), np.ones(3), level=1.0)
    with pytest.raises(ValueError):
        metrics.interval_coverage(np.ones((5, 3)), np.ones(3), obs_sd=-1.0)
    with pytest.raises(ValueError):
        metrics.noise_sd_estimate(np.zeros((2, 4, 4)))
