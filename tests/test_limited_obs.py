"""Phase 7: limited-observation benchmark and reduced-rank Kalman twin."""

from __future__ import annotations

import numpy as np
import pytest

from digital_twin.limited_obs import (
    Climatology,
    KalmanTwin,
    KFConfig,
    ObservationStream,
    ObsSetting,
    ProcessModel,
    climatology,
    parameter_gate,
    process_model,
    static_reconstruction,
)
from digital_twin.parameter_subspace import estimate_parameter_subspace
from digital_twin.twin import FutureAccessError

SHAPE = (6, 5)
N = SHAPE[0] * SHAPE[1]


def logistic_sim(u, phi, n):
    """Toy one-frame model: logistic growth, differentiable in log r and log K."""
    out, x = [], np.asarray(u, dtype=float)
    for _ in range(n):
        x = x + 0.2 * np.exp(phi[1]) * x * (1 - x / np.exp(phi[2]))
        out.append(x)
    return np.stack(out)


def frames(seed=0, T=12):
    rng = np.random.default_rng(seed)
    base = rng.uniform(100, 900, SHAPE)
    return np.stack([base * (1 + 0.05 * t) + rng.normal(0, 10, SHAPE) for t in range(T)])


def toy_clim(r=3):
    return climatology([frames(s) for s in range(4)], rank=r)


def toy_pm(clim, n_disc=0, dynamics="fkpp"):
    phi = np.log([1.0, 0.3, 2000.0])
    res = [(f[1:] - np.stack([logistic_sim(f[k], phi, 1)[0] for k in range(f.shape[0] - 1)]))
           .reshape(f.shape[0] - 1, -1) for f in (frames(s) for s in range(4))]
    return process_model(res, clim.basis, dynamics, n_disc=n_disc), phi


# ------------------------------------------------------------------ observations

def test_random_mask_is_seeded_sized_and_redrawn_per_frame():
    s = ObsSetting("r", "random", fraction=0.2)
    a = s.pixels(SHAPE, 0, 3, 5)
    assert a.size == s.n_obs(SHAPE) == 6 and len(set(a)) == 6
    np.testing.assert_array_equal(a, s.pixels(SHAPE, 0, 3, 5))
    assert not np.array_equal(a, s.pixels(SHAPE, 1, 3, 5))
    assert not np.array_equal(a, s.pixels(SHAPE, 0, 3, 6))


def test_rows_mask_and_cadence():
    s = ObsSetting("rows", "rows", row_step=2, every=3)
    idx = s.pixels(SHAPE, 0, 1, 0)
    np.testing.assert_array_equal(np.unique(idx // SHAPE[1]), [1, 3, 5])
    assert idx.size == s.n_obs(SHAPE) == 15
    assert s.observed(0) and not s.observed(1) and s.observed(6)


def test_observations_do_not_depend_on_hidden_values_and_noise_is_seeded():
    s = ObsSetting("n", "random", fraction=0.5, sigma_add=50.0)
    f1, f2 = frames(0), frames(1)
    a, b = ObservationStream(f1, s, 0, 2), ObservationStream(f2, s, 0, 2)
    for st in (a, b):
        st.reveal(4)
    (ia, ya), (ib, yb) = a.observe(4), b.observe(4)
    np.testing.assert_array_equal(ia, ib)                      # mask independent of data
    np.testing.assert_allclose(ya - f1[4].ravel()[ia], yb - f2[4].ravel()[ib])  # same noise
    f = frames(0, 60)
    st = ObservationStream(f, ObsSetting("n", "all", sigma_add=50.0), 0, 1)
    noise = []
    for k in range(60):
        st.reveal(k)
        idx, y = st.observe(k)
        noise.append(y - f[k].ravel()[idx])
    assert 45 < np.concatenate(noise).std() < 55


def test_stream_refuses_future_and_unobserved_frames_give_none():
    st = ObservationStream(frames(), ObsSetting("h", "all", every=2), 0, 1)
    st.reveal(3)
    assert st.observe(3) is None
    with pytest.raises(FutureAccessError):
        st.observe(4)
    with pytest.raises(ValueError):
        st.reveal(2)


@pytest.mark.parametrize("index", [-1, -12, 12])
def test_observation_stream_rejects_invalid_frame_indices(index):
    st = ObservationStream(frames(), ObsSetting("all", "all"), 0, 1)
    st.reveal(0)
    with pytest.raises(IndexError):
        st.observe(index)
    with pytest.raises(IndexError):
        st.reveal(index)


@pytest.mark.parametrize("index", [1.5, "2", True])
def test_observation_stream_requires_integer_frame_indices(index):
    st = ObservationStream(frames(), ObsSetting("all", "all"), 0, 1)
    with pytest.raises(TypeError):
        st.reveal(index)
    st.reveal(0)
    with pytest.raises(TypeError):
        st.observe(index)


def test_observation_stream_owns_snapshot_and_returns_independent_values():
    source = frames()
    original = source[4].copy()
    st = ObservationStream(source, ObsSetting("all", "all"), 0, 1)
    source[4] = -999.0
    st.reveal(4)
    idx, values = st.observe(4)
    values[:] = 0.0
    _, again = st.observe(4)
    np.testing.assert_array_equal(again, original.ravel())
    np.testing.assert_array_equal(idx, np.arange(N))


@pytest.mark.parametrize("kwargs", [
    {"pattern": "invalid"},
    {"pattern": "random", "fraction": 0.0},
    {"pattern": "random", "fraction": 1.1},
    {"every": 0},
    {"every": 1.5},
    {"row_step": 0},
    {"sigma_add": -1.0},
])
def test_observation_settings_reject_invalid_configuration(kwargs):
    args = {"name": "test", "pattern": "all"}
    args.update(kwargs)
    with pytest.raises((TypeError, ValueError)):
        ObsSetting(**args)


# ------------------------------------------------------------------ reconstruction

def dense_posterior(clim, t, idx, y, r_var):
    P = clim.basis @ np.diag(clim.lam) @ clim.basis.T + np.diag(clim.s_out)
    H = np.eye(N)[idx]
    S = H @ P @ H.T + r_var * np.eye(idx.size)
    K = P @ H.T @ np.linalg.inv(S)
    return clim.means[t] + K @ (y - clim.means[t][idx]), np.diag(P - K @ H @ P)


def test_static_reconstruction_matches_dense_bayes_and_reduces_variance():
    clim = toy_clim()
    f = frames(9)
    idx = np.array([0, 4, 7, 11, 20, 29])
    mean, var = static_reconstruction(clim, 5, idx, f[5].ravel()[idx], 100.0)
    dm, dv = dense_posterior(clim, 5, idx, f[5].ravel()[idx], 100.0)
    np.testing.assert_allclose(mean, dm, rtol=1e-8, atol=1e-6)
    # the variance keeps the low-rank and diagonal parts separately (cross terms dropped),
    # which can only over-state the posterior variance
    assert np.all(var >= dv - 1e-6) and np.all(var <= clim.prior_var() + 1e-9)


def test_full_low_noise_observation_returns_the_observation():
    clim = toy_clim()
    f = frames(9)
    mean, _ = static_reconstruction(clim, 2, np.arange(N), f[2].ravel(), 1e-6)
    np.testing.assert_allclose(mean, f[2].ravel(), atol=1e-3)


# ------------------------------------------------------------------ Kalman twin

def make_twin(n_disc=0, open_=(False, False, False), noise=True):
    clim = toy_clim()
    pm, phi = toy_pm(clim, n_disc)
    cfg = KFConfig(open_params=open_, use_process_noise=noise,
                   param_prior_sd=np.array([0.2, 0.2, 0.1]),
                   param_bounds=(np.log([0.1, 0.01, 500]), np.log([10, 2, 1e4])))
    return KalmanTwin(logistic_sim, clim, pm, phi, 100.0, SHAPE, cfg)


def test_analysis_mean_is_exact_kalman_update_for_low_rank_plus_diagonal_prior():
    tw = make_twin(n_disc=2, open_=(False, True, True))
    tw.initialize(0)
    tw.forecast_step()
    r, m, p = tw.r, tw.m, tw.p
    L = np.zeros((N + m + p, r + m + p))
    L[:N, :r] = tw.clim.basis
    L[N:, r:] = np.eye(m + p)
    P = L @ tw.Om @ L.T
    P[:N, :N] += np.diag(tw.d)
    x0 = np.concatenate([tw.u, tw.c, tw.phi[tw.open]])
    idx = np.array([1, 5, 9, 14, 22])
    y = frames(3)[1].ravel()[idx]
    H = np.zeros((idx.size, N + m + p))
    H[np.arange(idx.size), idx] = 1
    S = H @ P @ H.T + 100.0 * np.eye(idx.size)
    xa = x0 + P @ H.T @ np.linalg.solve(S, y - H @ x0)
    tw.assimilate(idx, y)
    got = np.concatenate([tw.u, tw.c, tw.phi[tw.open]])
    assert np.all(xa[:N] >= 0)
    np.testing.assert_allclose(got, xa, rtol=1e-7, atol=1e-6)


def test_covariances_stay_symmetric_psd_and_forecasts_finite():
    tw = make_twin(n_disc=2, open_=(False, True, True))
    st = ObservationStream(frames(5), ObsSetting("r", "random", fraction=0.3), 0, 1)
    out = tw.run(st, [4, 8])
    assert np.allclose(tw.Om, tw.Om.T)
    assert np.linalg.eigvalsh(tw.Om).min() > -1e-9
    assert np.all(tw.d > 0)
    for mean, var, ua, va in out.values():
        assert np.all(np.isfinite(mean)) and np.all(var >= 0) and np.all(mean >= 0)
        assert np.all(np.isfinite(ua)) and np.all(va > 0)
    assert all(d["omega_min_eig"] > -1e-9 for d in tw.diagnostics)


def test_twin_reads_observations_in_order_up_to_the_origin_only():
    tw = make_twin()
    st = ObservationStream(frames(5), ObsSetting("a", "all"), 0, 1)
    tw.run(st, [3, 6])
    assert st.requests == list(range(7))


def test_forecast_at_origin_is_unchanged_by_future_frames():
    f = frames(5)
    g = f.copy()
    g[7:] *= 3.0                                           # change only the future
    outs = []
    for fr in (f, g):
        tw = make_twin(n_disc=2, open_=(False, True, False))
        outs.append(tw.run(ObservationStream(fr, ObsSetting("r", "random", fraction=0.4), 0, 1),
                           [6]))
    np.testing.assert_array_equal(outs[0][6][0], outs[1][6][0])
    np.testing.assert_array_equal(outs[0][6][1], outs[1][6][1])


def test_discrepancy_state_reverts_to_its_training_mean():
    tw = make_twin(n_disc=2)
    tw.initialize(0)
    tw.c = tw.pm.mu_c + np.array([5.0, -3.0])
    c0 = tw.c.copy()
    for _ in range(4):
        tw.forecast_step()
    np.testing.assert_allclose(tw.c, tw.pm.mu_c + tw.pm.rho**4 * (c0 - tw.pm.mu_c))


def test_process_model_recovers_ar1_coefficient():
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.normal(size=(N, 3)))[0]
    direction = np.linalg.qr(rng.normal(size=(N, 1)))[0][:, 0]
    series = []
    for _ in range(6):
        c, cs = 0.0, []
        for _ in range(400):
            c = 2.0 + 0.8 * (c - 2.0) + rng.normal(0, 1.0)
            cs.append(c)
        series.append(np.outer(cs, direction) + rng.normal(0, 0.01, (400, N)))
    pm = process_model(series, basis, "fkpp", n_disc=1)
    assert abs(pm.rho[0] - 0.8) < 0.05 and abs(abs(pm.mu_c[0]) - 2.0) < 0.2
    assert np.allclose(pm.Q_a, pm.Q_a.T) and np.linalg.eigvalsh(pm.Q_a).min() >= -1e-12


def test_process_model_zero_variance_discrepancy_has_finite_ar_coefficient():
    clim = toy_clim()
    constant = np.ones((5, N), dtype=float) * np.linspace(1.0, 2.0, N)
    pm = process_model([constant, constant.copy()], clim.basis, "fkpp", n_disc=1)
    assert np.all(np.isfinite(pm.rho))
    np.testing.assert_array_equal(pm.rho, np.zeros(1))
    assert np.all(np.isfinite(pm.Q_a)) and np.all(np.isfinite(pm.q_u))


def test_identity_dynamics_has_zero_parameter_sensitivity():
    clim = toy_clim()
    _, phi = toy_pm(clim)
    pm = ProcessModel("identity", np.eye(clim.basis.shape[1]), np.ones(N))
    cfg = KFConfig(open_params=(True, True, True),
                   param_prior_sd=np.array([0.2, 0.2, 0.1]))
    twin = KalmanTwin(logistic_sim, clim, pm, phi, 100.0, SHAPE, cfg)
    twin.initialize(0)
    np.testing.assert_array_equal(twin._sensitivity(twin.u, twin.phi),
                                  np.zeros((clim.basis.shape[1], 3)))


def test_kalman_twin_zero_horizon_and_origin_validation():
    twin = make_twin()
    twin.initialize(0)
    mean, var = twin.forecast(0)
    assert mean.shape == var.shape == (0, N)
    stream = ObservationStream(frames(T=12), ObsSetting("all", "all"), 0, 1)
    out = make_twin().run(stream, [11])
    assert out[11][0].shape == out[11][1].shape == (0, N)
    with pytest.raises(IndexError):
        make_twin().run(ObservationStream(frames(), ObsSetting("all", "all"), 0, 1), [-1])
    with pytest.raises(IndexError):
        make_twin().run(ObservationStream(frames(), ObsSetting("all", "all"), 0, 1), [12])


def test_parameters_without_gate_stay_fixed_and_open_ones_respect_bounds():
    tw = make_twin(open_=(False, False, False))
    tw.run(ObservationStream(frames(5), ObsSetting("a", "all"), 0, 1), [6])
    np.testing.assert_array_equal(tw.phi, tw.phi0)
    tw = make_twin(open_=(False, True, True))
    tw.run(ObservationStream(frames(5) * 50, ObsSetting("a", "all"), 0, 1), [6])
    lo, hi = tw.cfg.param_bounds
    assert np.all(tw.phi[1:] >= lo[1:] - 1e-12) and np.all(tw.phi[1:] <= hi[1:] + 1e-12)
    assert tw.phi[0] == tw.phi0[0]


def test_gate_uses_training_experiments_only_and_closes_drifting_parameters():
    def entry(long, short, crlb):
        return {"windows": {"76": {"phi": long}, "24": {"phi": short, "crlb_sd_log": crlb}}}
    rng = np.random.default_rng(1)
    ex = {}
    for j in range(1, 8):
        long = [7 + 0.2 * rng.normal(), -1.2 + 0.2 * rng.normal(), 7.8 + 0.2 * rng.normal()]
        short = [long[0] + 0.01, long[1] + 0.5, long[2] + 0.01]   # r drifts with the window
        ex[str(j)] = entry(long, short, [0.001, 0.001, 0.001])
    ex["8"] = entry([0.0, 0.0, 0.0], [50.0, 50.0, 50.0], [9.0, 9.0, 9.0])   # held out
    g = parameter_gate({"experiments": ex}, range(1, 8), ObsSetting("a", "all"), SHAPE, 141.0)
    assert g["open"] == [True, False, True]
    sparse = ObsSetting("s", "random", fraction=1 / N, every=3, sigma_add=1000.0)
    g2 = parameter_gate({"experiments": ex}, range(1, 8), sparse, SHAPE, 141.0)
    assert g2["crlb_scaled"][0] > g["crlb_scaled"][0]


def test_climatology_uses_only_given_experiments():
    a = climatology([frames(0), frames(1)], rank=2)
    b = climatology([frames(0), frames(1)], rank=2)
    c = climatology([frames(0), frames(2)], rank=2)
    np.testing.assert_array_equal(a.means, b.means)
    assert not np.allclose(a.means, c.means)
    assert isinstance(a, Climatology) and a.basis.shape == (N, 2)
    np.testing.assert_allclose(a.basis.T @ a.basis, np.eye(2), atol=1e-10)


def test_identity_dynamics_and_no_process_noise_options():
    clim = toy_clim()
    pm = ProcessModel("identity", np.eye(clim.basis.shape[1]), np.ones(N))
    tw = KalmanTwin(logistic_sim, clim, pm, np.log([1.0, 0.3, 2000.0]), 100.0, SHAPE,
                    KFConfig(use_process_noise=False))
    tw.initialize(0)
    u0, om0, d0 = tw.u.copy(), tw.Om.copy(), tw.d.copy()
    tw.forecast_step()
    np.testing.assert_array_equal(tw.u, u0)
    np.testing.assert_allclose(tw.Om, om0)
    np.testing.assert_array_equal(tw.d, d0)


def _synthetic_identifiability_records(include_heldout=True):
    rng = np.random.default_rng(42)
    ex = {}
    long_values = np.array([
        [0.00, 0.00, 0.00],
        [0.10, 0.20, 0.20],
        [-0.10, -0.20, -0.20],
        [0.20, 0.10, 0.10],
        [-0.20, -0.10, -0.10],
    ])
    for j, long_phi in enumerate(long_values, 1):
        short_phi = long_phi + np.array([0.002, -0.002, 0.30])
        ex[str(j)] = {"windows": {
            "24": {
                "phi": short_phi.tolist(),
                "crlb_sd_log": [0.001, 0.0015, 0.002],
                "corr": np.eye(3).tolist(),
                "fim": np.diag(1.0 / np.square([0.001, 0.0015, 0.002])).tolist(),
            },
            "76": {"phi": long_phi.tolist()},
        }}
    if include_heldout:
        ex["99"] = {"windows": {
            "24": {"phi": (rng.normal(size=3) * 100).tolist(),
                   "crlb_sd_log": [100.0, 100.0, 100.0],
                   "corr": np.eye(3).tolist()},
            "76": {"phi": (rng.normal(size=3) * 100).tolist()},
        }}
    return {"experiments": ex}


def test_identifiable_parameter_subspace_selects_stable_combinations_without_heldout_leakage():
    setting = ObsSetting("full", "all")
    ident = _synthetic_identifiability_records()
    result = estimate_parameter_subspace(ident, [1, 2, 3, 4, 5], setting, SHAPE, 100.0)
    without_heldout = estimate_parameter_subspace(
        {"experiments": {k: v for k, v in ident["experiments"].items() if k != "99"}},
        [1, 2, 3, 4, 5], setting, SHAPE, 100.0)
    assert result["rank"] == 2
    assert result["training_ids"] == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(
        result["basis"] @ result["basis"].T,
        without_heldout["basis"] @ without_heldout["basis"].T,
        atol=1e-10)
    assert all(result["directions"][i]["selected"] for i in (0, 1))
    assert not result["directions"][2]["selected"]
    np.testing.assert_allclose(result["basis"].T @ result["basis"], np.eye(2), atol=1e-10)


def test_identifiable_subspace_filter_updates_only_allowed_parameter_combinations():
    clim = toy_clim()
    pm, phi0 = toy_pm(clim)
    sd = np.array([0.2, 0.2, 0.1])
    basis = np.array([[0.0], [1.0], [0.0]])
    cfg = KFConfig(param_prior_sd=sd,
                   param_bounds=(np.log([0.1, 0.01, 500]), np.log([10, 2, 1e4])),
                   parameter_basis=basis)
    twin = KalmanTwin(logistic_sim, clim, pm, phi0, 100.0, SHAPE, cfg)
    twin.run(ObservationStream(frames(5) * 1.3, ObsSetting("all", "all"), 0, 3), [6, 9])
    np.testing.assert_allclose(twin.phi[[0, 2]], phi0[[0, 2]], atol=1e-12)
    assert np.isfinite(twin.phi).all()
    assert np.linalg.eigvalsh(twin.Om).min() >= -1e-9
    assert twin.Om.shape == (clim.basis.shape[1] + 3, clim.basis.shape[1] + 3)


def test_identifiable_subspace_rejects_nonorthonormal_or_wrong_shape_basis():
    clim = toy_clim()
    pm, phi0 = toy_pm(clim)
    with pytest.raises(ValueError, match="orthonormal"):
        KalmanTwin(logistic_sim, clim, pm, phi0, 100.0, SHAPE,
                   KFConfig(param_prior_sd=np.ones(3),
                            parameter_basis=np.ones((3, 2))))
    with pytest.raises(ValueError, match="shape"):
        KalmanTwin(logistic_sim, clim, pm, phi0, 100.0, SHAPE,
                   KFConfig(param_prior_sd=np.ones(3),
                            parameter_basis=np.ones((2, 1))))


def test_identifiable_subspace_can_select_a_correlated_parameter_combination():
    amplitude = 0.1 / np.sqrt(2.0 / 5.0)
    long_values = amplitude * np.array([
        [1, 0, 0], [-1, 0, 0], [0, 1, 0],
        [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ], dtype=float)
    stable = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    drifting = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    ex = {}
    for j, long_phi in enumerate(long_values, 1):
        short_phi = long_phi + 0.3 * drifting
        ex[str(j)] = {"windows": {
            "24": {
                "phi": short_phi.tolist(),
                "crlb_sd_log": [0.001, 0.001, 0.08],
                "corr": [[1.0, -0.9, 0.0], [-0.9, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "fim": (
                    1e6 * np.outer(stable, stable)
                    + (1.0 / 0.08**2) * np.diag([0.0, 0.0, 1.0])
                ).tolist(),
            },
            "76": {"phi": long_phi.tolist()},
        }}
    result = estimate_parameter_subspace(
        {"experiments": ex}, range(1, 7), ObsSetting("full", "all"), SHAPE, 100.0)
    assert result["rank"] == 1
    projector = result["basis"] @ result["basis"].T
    np.testing.assert_allclose(projector, np.outer(stable, stable), atol=1e-8)
    np.testing.assert_allclose(result["directions"][0]["median_window_drift_sd"], 0.0,
                               atol=1e-8)
    assert result["directions"][0]["selected"]
    assert not result["directions"][1]["selected"]
    assert not result["directions"][2]["selected"]



def test_directional_crlb_is_infinite_for_a_fisher_null_direction():
    from digital_twin.parameter_subspace import _directional_sd

    fisher = np.diag([100.0, 0.0, 25.0])
    assert np.isclose(_directional_sd(fisher, np.array([1.0, 0.0, 0.0])), 0.1)
    assert np.isinf(_directional_sd(fisher, np.array([0.0, 1.0, 0.0])))
