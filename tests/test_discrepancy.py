import numpy as np
import pytest

from digital_twin.discrepancy import features, fit_ridge, select_lambda


def test_features_shape_and_curvature_sign():
    yy, xx = np.mgrid[:20, :20]
    u = 1000.0 * np.exp(-((xx - 10) ** 2 + (yy - 10) ** 2) / 20.0)
    f = features(u, 2.0, 50.0, 2000.0)
    assert f.shape == (400, 7)
    assert f[10 * 20 + 10, 2] < 0  # negative curvature at the peak
    np.testing.assert_allclose(f[:, 3], 2.0)


def test_ridge_recovers_linear_relation_and_cv_prefers_weak_penalty():
    rng = np.random.default_rng(0)
    blocks = []
    for _ in range(4):
        x = rng.normal(size=(500, 3))
        blocks.append((x, 100.0 * (x @ np.array([1.0, -2.0, 0.5])) + rng.normal(0, 1, 500)))
    lam, _ = select_lambda(blocks, [1e-4, 1.0, 100.0], scale=100.0)
    assert lam == 1e-4
    m = fit_ridge(np.concatenate([b[0] for b in blocks]), np.concatenate([b[1] for b in blocks]),
                  lam, 100.0)
    x = rng.normal(size=(10, 3))
    np.testing.assert_allclose(m.predict(x), 100.0 * (x @ np.array([1.0, -2.0, 0.5])), atol=1.0)


def test_crossfit_plan_excludes_block_experiment_and_all_held_out():
    from digital_twin.discrepancy import crossfit_plan

    outer = crossfit_plan([1, 3, 4, 5, 6, 7, 8], {2})
    assert set(outer) == {1, 3, 4, 5, 6, 7, 8}
    assert all(ex == {2, j} for j, ex in outer.items())
    inner = crossfit_plan([1, 3, 4, 5, 6, 7, 8], {2, 5})  # outer test 2, inner validation 5
    assert set(inner) == {1, 3, 4, 6, 7, 8}
    assert all(ex == {2, 5, j} for j, ex in inner.items())


def test_mean_prior_reveals_no_excluded_fit():
    from digital_twin.discrepancy import crossfit_plan, mean_prior

    fits = {k: np.eye(8)[k - 1] for k in range(1, 9)}  # one-hot: the mean shows who contributed
    for j, ex in crossfit_plan(range(1, 9), {2, 5}).items():
        used = set(np.flatnonzero(mean_prior(fits, ex)) + 1)
        assert used == set(range(1, 9)) - ex and not {2, 5, j} & used
    with pytest.raises(ValueError):
        mean_prior({1: np.zeros(3)}, {1})


def test_ridge_predictions_do_not_depend_on_density_scale():
    rng = np.random.default_rng(0)
    u = rng.random((20, 20)) * 4000.0
    y = rng.normal(size=400) * 50.0
    preds = [fit_ridge(features(u, 2.0, 87.6, s), y, 0.1, s).predict(features(u, 2.0, 87.6, s))
             for s in (1.0, 1.0e4)]
    np.testing.assert_allclose(preds[0], preds[1], rtol=1e-6, atol=1e-6)
