"""Phase 10: windowed parameter estimation, robust information, gating, replay guards."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from digital_twin.limited_obs import ObservationStream, ObsSetting
from digital_twin.param_estimation import (
    WindowObs,
    bivariate_predictive,
    cov_phi_to_psi,
    fit_window,
    gated_update,
    hac_meat,
    info_phi_to_psi,
    phi_to_psi,
    psi_to_phi,
)
from digital_twin.physics import fisher_kpp as fk
from digital_twin.twin import FutureAccessError, ReplayStream

jax.config.update("jax_enable_x64", True)

DX, DT = 87.6, 1.0 / 3.0
TRUE = np.log([1200.0, 0.35, 3000.0])
SIM = fk.make_simulator(DX, DT, fk.stable_substeps(DT, DX, 2e4, 2.0), 0)
BOUNDS = (np.log([10.0, 1e-4, 500.0]), np.log([2e4, 2.0, 1e5]))


def blob(n=24, peak=2500.0, radius=5.0):
    y, x = np.mgrid[:n, :n]
    return peak / (1 + np.exp((np.hypot(x - n / 2, y - n / 2) - radius) / 1.2))


def window(u0, phi, steps, noise, seed, frac=1.0):
    rng = np.random.default_rng(seed)
    traj = np.asarray(SIM(u0, phi, max(steps)))
    n = u0.size
    idx, ys = [], []
    for s in steps:
        i = np.arange(n) if frac >= 1 else np.sort(rng.choice(n, int(frac * n), replace=False))
        idx.append(i)
        ys.append(traj[s - 1].ravel()[i] + rng.normal(0, noise, i.size))
    return WindowObs(u0, list(steps), idx, ys)


def test_front_coordinates_round_trip_and_consistent_transforms():
    phi = np.log([1200.0, 0.35, 3000.0])
    psi = phi_to_psi(phi)
    np.testing.assert_allclose(np.exp(psi[0]), 2 * np.sqrt(1200 * 0.35))
    np.testing.assert_allclose(np.exp(psi[1]), np.sqrt(1200 / 0.35))
    np.testing.assert_allclose(psi_to_phi(psi), phi)
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 3))
    cov = a @ a.T + np.eye(3)
    np.testing.assert_allclose(info_phi_to_psi(np.linalg.inv(cov)),
                               np.linalg.inv(cov_phi_to_psi(cov)), rtol=1e-10)


def test_hac_meat_reduces_to_outer_products_without_lags_and_counts_correlation():
    rng = np.random.default_rng(1)
    g = rng.normal(size=(50, 3))
    np.testing.assert_allclose(hac_meat(g, 0), g.T @ g)
    corr = np.repeat(rng.normal(size=(10, 3)), 5, axis=0)       # blocks of identical scores
    assert np.trace(hac_meat(corr, 4)) > 2 * np.trace(hac_meat(corr, 0))


def test_recovers_known_parameters_with_calibrated_uncertainty_under_iid_noise():
    u0 = blob()
    fit = fit_window(SIM, window(u0, TRUE, range(1, 13), 50.0, 0), 50.0,
                     np.log([1000.0, 0.3, 2500.0]), np.array([0.5, 0.5, 0.5]),
                     bounds=BOUNDS, starts=(0.0, 1.0, 2.0), tile=6)
    sd = np.sqrt(np.diag(fit.cov_robust_phi))
    z = (fit.phi - TRUE) / sd
    assert fit.jacobian_rank == 3
    assert np.all(np.abs(z) < 4), z
    ratio = sd / np.sqrt(np.diag(fit.cov_naive_phi))
    assert np.all((ratio > 0.5) & (ratio < 2.0)), ratio           # iid: robust ≈ naive
    assert np.ptp(fit.multistart_phi, axis=0).max() < 1e-3          # same optimum from 3 starts


def test_robust_uncertainty_grows_when_errors_are_correlated():
    u0 = blob()
    traj = np.asarray(SIM(u0, TRUE, 12))
    rng = np.random.default_rng(3)
    common = rng.normal(0, 60, u0.shape)                          # persistent error field
    win = WindowObs(u0, list(range(1, 13)), [np.arange(u0.size)] * 12,
                    [traj[k].ravel() + common.ravel() + rng.normal(0, 10, u0.size)
                     for k in range(12)])
    fit = fit_window(SIM, win, 60.0, TRUE, np.full(3, 0.5), bounds=BOUNDS, tile=6)
    ratio = np.sqrt(np.diag(fit.cov_robust_phi) / np.diag(fit.cov_naive_phi))
    assert ratio.max() > 2.0, ratio


def test_capacity_is_flagged_uninformed_when_density_stays_far_below_k():
    u0 = blob(peak=150.0)                    # 5 % of K and a 1-hour window
    phi = np.log([1200.0, 0.35, 3000.0])
    prior_m, prior_sd = phi + np.array([0.1, -0.1, 0.2]), np.array([0.3, 0.3, 0.3])
    fit = fit_window(SIM, window(u0, phi, range(1, 4), 30.0, 0), 30.0, prior_m, prior_sd,
                     bounds=BOUNDS, tile=6)
    post = gated_update(fit.phi, fit.info_robust_phi, prior_m, np.diag(prior_sd**2))
    k_dir = np.abs(post.directions[2])       # prior-whitened direction loadings
    weakest = int(np.argmin(post.lam))
    assert not post.informed[weakest]
    assert np.argmax(np.abs(post.directions[:, weakest])) == 2 or k_dir.max() > 0.9
    assert np.sqrt(post.cov[2, 2]) > 0.8 * prior_sd[2]       # no false precision about K


def test_gated_update_freezes_uninformed_directions_exactly():
    m, S = np.zeros(3), np.diag([0.25, 0.09, 0.04])
    info = np.diag([100.0, 0.5, 0.0])
    post = gated_update(np.array([1.0, 1.0, 1.0]), info, m, S)
    assert post.rank == 1
    assert post.mean[1] == 0.0 and post.mean[2] == 0.0
    np.testing.assert_allclose(post.cov[1:, 1:], S[1:, 1:])
    np.testing.assert_allclose(post.mean[0], 100 * 0.25 / (1 + 100 * 0.25))
    none = gated_update(np.ones(3), np.zeros((3, 3)), m, S)
    np.testing.assert_array_equal(none.mean, m)
    np.testing.assert_allclose(none.cov, S)


def test_bivariate_predictive_falls_back_to_population_when_unrelated():
    rng = np.random.default_rng(0)
    past = rng.normal(size=(200, 3))
    fut = rng.normal(size=(200, 3)) + 5.0
    mean, var, info = bivariate_predictive(past, fut, np.array([3.0, 3.0, 3.0]), np.zeros(3))
    np.testing.assert_allclose(mean, fut.mean(0), atol=0.4)
    exact = np.column_stack([np.arange(7.0)] * 3)
    mean2, var2, _ = bivariate_predictive(exact, 2 * exact + 1, np.full(3, 10.0), np.zeros(3),
                                          shrink=0.0)
    np.testing.assert_allclose(mean2, 21.0)


@pytest.mark.parametrize("bad", [-1, -76, 1.0, True])
def test_streams_reject_negative_and_non_integer_indices(bad):
    frames = np.arange(4 * 3 * 3, dtype=float).reshape(4, 3, 3)
    st = ObservationStream(frames, ObsSetting("a", "all"), 0, 1)
    st.reveal(1)
    with pytest.raises((FutureAccessError, IndexError, TypeError)):
        st.observe(bad)
    rs = ReplayStream(frames)
    rs.reveal(1)
    with pytest.raises((FutureAccessError, IndexError, TypeError)):
        rs.get(bad)


def test_initial_state_error_is_propagated_into_parameter_uncertainty():
    from digital_twin.param_estimation import combined_information, initial_state_covariance

    u0 = blob()
    win = window(u0, TRUE, range(1, 7), 30.0, 0)
    rng = np.random.default_rng(4)
    samples = [np.maximum(u0 + rng.normal(0, 150, u0.shape), 0) for _ in range(5)]
    fit = fit_window(SIM, win, 30.0, TRUE, np.full(3, 0.5), bounds=BOUNDS, tile=6)
    cov_ic, ests = initial_state_covariance(SIM, win, 30.0, fit.phi, samples, TRUE,
                                            np.full(3, 0.5), bounds=BOUNDS)
    assert ests.shape == (5, 3) and np.all(np.isfinite(ests))
    assert np.trace(cov_ic) > 0
    info = combined_information(fit.cov_robust_phi, cov_ic)
    # adding a PSD covariance can only remove information
    assert np.all(np.linalg.eigvalsh(fit.info_robust_phi - info) > -1e-6 * np.abs(
        np.linalg.eigvalsh(fit.info_robust_phi)).max())
    exact = initial_state_covariance(SIM, win, 30.0, fit.phi, [u0, u0], TRUE, np.full(3, 0.5),
                                     bounds=BOUNDS)[0]
    np.testing.assert_allclose(exact, 0.0, atol=1e-10)      # no state uncertainty, no addition


def test_bivariate_predictive_with_uninformed_coordinate_is_finite():
    rng = np.random.default_rng(2)
    past = rng.normal(size=(7, 3))
    fut = past + rng.normal(0, 0.1, size=(7, 3))
    mean, var, info = bivariate_predictive(past, fut, np.zeros(3), np.array([0.01, np.inf, 0.0]))
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(var))
    assert info["beta"][1] == 0.0
    np.testing.assert_allclose(mean[1], fut[:, 1].mean())
    sf = fut[:, 1].std(ddof=1)
    np.testing.assert_allclose(var[1], sf**2 + sf**2 / 7)
