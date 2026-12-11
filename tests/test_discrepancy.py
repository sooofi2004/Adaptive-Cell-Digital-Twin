import numpy as np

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
