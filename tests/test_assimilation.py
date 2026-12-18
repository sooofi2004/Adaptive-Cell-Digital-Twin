import numpy as np
import pytest

from digital_twin.assimilation import analysis, information_gain, predicted_covariance_reduction
from digital_twin.pod import fit_pod
from digital_twin.twin import DigitalTwin, FutureAccessError, ReplayStream, TwinConfig


def _linear_gaussian(n_mem, seed=0):
    rng = np.random.default_rng(seed)
    n, m = 4, 6
    mean = np.array([1.0, -0.5, 0.3, 2.0])
    a = rng.normal(size=(n, n))
    cov = a @ a.T / n + 0.1 * np.eye(n)
    h = rng.normal(size=(m, n))
    sd = 0.4
    y = h @ (mean + 0.5) + rng.normal(0, sd, m)
    z = rng.multivariate_normal(mean, cov, n_mem)
    return rng, mean, cov, h, sd, y, z


def test_enkf_matches_exact_kalman_update_for_large_ensemble():
    rng, mean, cov, h, sd, y, z = _linear_gaussian(20000)
    za = analysis(z, z @ h.T, y, sd, rng)
    r = sd**2 * np.eye(len(y))
    k = cov @ h.T @ np.linalg.inv(h @ cov @ h.T + r)
    mean_a = mean + k @ (y - h @ mean)
    cov_a = (np.eye(4) - k @ h) @ cov
    np.testing.assert_allclose(za.mean(0), mean_a, atol=0.03)
    np.testing.assert_allclose(np.cov(za.T), cov_a, atol=0.03)


def test_covariance_reduction_matches_closed_form():
    rng, mean, cov, h, sd, y, z = _linear_gaussian(20000, seed=1)
    gain = predicted_covariance_reduction(z, z @ h.T, sd, slice(0, 4))
    r = sd**2 * np.eye(len(y))
    cov_a = cov - cov @ h.T @ np.linalg.inv(h @ cov @ h.T + r) @ h @ cov
    exact = np.linalg.slogdet(cov)[1] - np.linalg.slogdet(cov_a)[1]
    assert abs(gain - exact) < 0.05 * exact
    # full-state information gain agrees when the ensemble spans the state
    assert abs(information_gain(z @ h.T, sd) - exact) < 0.05 * exact


def test_replay_stream_blocks_future_frames():
    s = ReplayStream(np.arange(10.0)[:, None, None] * np.ones((1, 3, 3)))
    s.reveal(3)
    assert s.get(2)[0, 0] == 2.0
    with pytest.raises(FutureAccessError):
        s.get(4)
    with pytest.raises(ValueError):
        s.reveal(1)


@pytest.mark.parametrize("index", [-1, -10, 10])
def test_replay_stream_rejects_out_of_range_indices(index):
    s = ReplayStream(np.arange(10.0)[:, None, None] * np.ones((1, 2, 2)))
    with pytest.raises(IndexError):
        s.get(index)
    with pytest.raises(IndexError):
        s.reveal(index)


@pytest.mark.parametrize("index", [1.5, "2", True])
def test_replay_stream_requires_integer_indices(index):
    s = ReplayStream(np.arange(4.0)[:, None, None] * np.ones((1, 2, 2)))
    with pytest.raises(TypeError):
        s.reveal(index)
    s.reveal(0)
    with pytest.raises(TypeError):
        s.get(index)


def test_replay_stream_is_isolated_from_caller_mutations():
    frames = np.arange(5.0)[:, None, None] * np.ones((1, 2, 2))
    s = ReplayStream(frames)
    frames[4] = -999.0
    s.reveal(0)
    with pytest.raises(FutureAccessError):
        s.get(4)
    np.testing.assert_array_equal(s.reveal(4), np.full((2, 2), 4.0))


def test_replay_stream_returns_copies_not_internal_frame_views():
    s = ReplayStream(np.arange(3.0)[:, None, None] * np.ones((1, 2, 2)))
    first = s.reveal(0)
    first[:] = -1.0
    np.testing.assert_array_equal(s.get(0), np.zeros((2, 2)))


@pytest.mark.parametrize("mode", ["hybrid", "insert"])
def test_twin_recovers_growth_rate_on_linear_toy_model(mode):
    # Fields grow exponentially at rate exp(phi_r); the twin must learn r from data.
    shape = (6, 6)
    rng = np.random.default_rng(3)
    base = rng.random(shape) + 0.5
    true_r = 0.05

    def propagate(fields, phis, n):
        rates = np.exp(phis[:, 1])[:, None, None, None]
        steps = np.arange(1, n + 1)[None, :, None, None]
        return fields[:, None] * np.exp(rates * steps)

    frames = base[None] * np.exp(true_r * np.arange(30))[:, None, None]
    pod = fit_pod(frames, rank=2)
    cfg = TwinConfig(n_members=60, obs_sd=0.01, inflation=1.0, param_jitter=0.0, seed=0,
                     state_update=mode)
    twin = DigitalTwin(propagate, pod, np.log([1.0, 0.02, 1.0]), np.array([0.1, 0.8, 0.1]),
                       cfg)
    stream = ReplayStream(frames)
    twin.initialize(stream.reveal(0), 0)
    for k in range(1, 30):
        twin.advance_to(k)
        twin.assimilate(stream.reveal(k))
    r_est = np.exp(twin.phis()[:, 1])
    assert abs(r_est.mean() - true_r) < 0.1 * true_r
    assert r_est.std() < 0.2 * true_r


def test_woodbury_and_observation_space_branches_agree():
    from digital_twin.assimilation import _apply_inverse

    rng = np.random.default_rng(5)
    s = rng.normal(size=(8, 30))  # more observations than members -> Woodbury branch
    x = rng.normal(size=(3, 30))
    direct = np.linalg.solve(np.eye(30) + s.T @ s, x.T).T
    np.testing.assert_allclose(_apply_inverse(s, x), direct, rtol=1e-10)


def test_replay_parameters_do_not_depend_on_future_frames():
    from digital_twin.experiments import run_replay

    shape = (5, 5)
    base = np.random.default_rng(4).random(shape) + 0.5
    frames = base[None] * np.exp(0.03 * np.arange(20))[:, None, None]

    def propagate(fields, phis, n):
        rates = np.exp(phis[:, 1])[:, None, None, None]
        return fields[:, None] * np.exp(rates * np.arange(1, n + 1)[None, :, None, None])

    pod = fit_pod(frames, rank=2)
    corrupted = frames.copy()
    corrupted[11:] = 1e6  # future frames after the origin
    outs = []
    for f in (frames, corrupted):
        twin = DigitalTwin(propagate, pod, np.log([1.0, 0.02, 1.0]), np.array([0.1, 0.5, 0.1]),
                           TwinConfig(n_members=20, obs_sd=0.01, seed=0))
        outs.append(run_replay(f, [10], twin=twin, obs_sd=0.01, dx=1.0, front_threshold=0.5))
    assert outs[0]["params"] == outs[1]["params"]


@pytest.mark.parametrize("strategy", ["uniform", "random", "uncertainty", "identifiability"])
def test_schedules_spend_budget_and_end_at_origin(strategy):
    from digital_twin.experiments import run_schedule

    base = np.random.default_rng(6).random((5, 5)) + 0.5
    frames = base[None] * np.exp(0.03 * np.arange(30))[:, None, None]

    def propagate(fields, phis, n):
        rates = np.exp(phis[:, 1])[:, None, None, None]
        return fields[:, None] * np.exp(rates * np.arange(1, n + 1)[None, :, None, None])

    twin = DigitalTwin(propagate, fit_pod(frames, rank=2), np.log([1.0, 0.02, 1.0]),
                       np.array([0.1, 0.5, 0.1]),
                       TwinConfig(n_members=20, obs_sd=0.01, seed=0, state_update="insert"))
    out = run_schedule(frames, twin, strategy, budget=5, obs_until=20, obs_sd=0.01, dx=1.0,
                       front_threshold=0.5)
    s = out["schedule"]
    assert len(s) == 5 and s[-1] == 20 and s == sorted(set(s)) and s[0] >= 1
    assert len(out["scores"]["rmse"]) == 9  # frames 21..29


def test_update_mask_freezes_selected_parameters():
    from digital_twin.pod import fit_pod
    from digital_twin.twin import DigitalTwin, TwinConfig

    rng = np.random.default_rng(0)
    snaps = rng.random((30, 6, 6)) * 100
    pod = fit_pod(snaps, rank=4)

    def prop(fields, phis, n):  # growth rate exp(phi_r) drives the fields
        g = np.exp(phis[:, 1])[:, None, None]
        return np.stack([fields * (1 + 0.1 * g) ** (i + 1) for i in range(n)], 1)

    cfg = TwinConfig(n_members=30, obs_sd=1.0, inflation=1.0, param_jitter=0.01,
                     state_update="insert", update_mask=(False, True, True), seed=1)
    twin = DigitalTwin(prop, pod, np.zeros(3), np.full(3, 0.5), cfg)
    twin.initialize(snaps[0], 0)
    d0 = twin.phis()[:, 0].copy()
    for k in range(1, 4):
        twin.advance_to(k)
        twin.assimilate(snaps[0] * 1.3**k)
    np.testing.assert_array_equal(twin.phis()[:, 0], d0)  # D never changes
    assert not np.allclose(twin.phis()[:, 1], twin.phis()[:, 1].mean())  # r ensemble alive



def test_twin_initial_parameter_ensemble_respects_bounds_by_truncated_sampling():
    rng = np.random.default_rng(10)
    snapshots = rng.normal(size=(20, 6, 6))
    pod = fit_pod(snapshots, rank=3)

    def propagate(fields, phis, n):
        return np.broadcast_to(fields[:, None], (fields.shape[0], n, *fields.shape[1:]))

    lo, hi = np.full(3, -0.5), np.full(3, 0.5)
    twin = DigitalTwin(
        propagate, pod, np.zeros(3), np.ones(3),
        TwinConfig(n_members=200, obs_sd=1.0, param_bounds=(lo, hi), seed=12),
        update_params=False,
    )
    twin.initialize(snapshots[0], 0)
    assert np.all(twin.phis() >= lo) and np.all(twin.phis() <= hi)
    assert np.all(twin.phis() < hi) and np.all(twin.phis() > lo)


def test_twin_forecast_fields_zero_horizon_has_stable_empty_shape():
    snapshots = np.random.default_rng(2).normal(size=(10, 5, 5))
    pod = fit_pod(snapshots, rank=3)

    def propagate(fields, phis, n):
        return np.broadcast_to(fields[:, None], (fields.shape[0], n, *fields.shape[1:]))

    twin = DigitalTwin(propagate, pod, np.zeros(3), np.ones(3),
                       TwinConfig(n_members=5, obs_sd=1.0))
    twin.initialize(snapshots[0], 0)
    assert twin.forecast_fields(0).shape == (5, 0, 5, 5)


@pytest.mark.parametrize("kwargs", [
    {"n_members": 1},
    {"obs_sd": 0.0},
    {"inflation": 0.5},
    {"param_jitter": -0.1},
    {"state_noise": -0.1},
    {"state_update": "unknown"},
    {"update_mask": (True, False)},
])
def test_twin_config_rejects_invalid_values(kwargs):
    with pytest.raises((TypeError, ValueError)):
        TwinConfig(**kwargs)
