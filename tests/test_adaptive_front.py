"""Tests for the data-adaptive decelerating Track B digital twin."""

from __future__ import annotations

import numpy as np
import pytest

from digital_twin.adaptive_front import (
    AdaptiveDeceleratingTwin,
    decelerating_radius,
    fit_adaptive_decelerating_parameters,
    interval_front_velocity,
)


def _series(speed_px_h=3.2, tau_h=9.5, noise_sd=0.0, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(26, dtype=float)
    r0 = 85.0
    rho = decelerating_radius(t, np.log(speed_px_h / r0), np.log(tau_h))
    radius = r0 * rho
    if noise_sd:
        radius = radius + rng.normal(0.0, noise_sd, size=t.size)
    return t, radius, np.full(t.size, max(noise_sd, 0.5))


def test_decelerating_law_is_anchored_and_monotone():
    t = np.array([0.0, 1.0, 2.0, 10.0])
    rho = decelerating_radius(t, np.log(0.04), np.log(8.0))
    assert rho[0] == pytest.approx(1.0)
    assert np.all(np.diff(rho) > 0)
    assert np.all(rho <= 1.0 + 0.04 * 8.0)


def test_parameter_recovery_with_weak_training_prior():
    t, radius, sigma = _series()
    fit = fit_adaptive_decelerating_parameters(
        t,
        radius,
        sigma,
        np.array([np.log(3.0), np.log(11.0)]),
        np.array([1.0, 0.9]),
    )
    assert fit.converged
    assert np.exp(fit.parameters[0]) * radius[0] == pytest.approx(3.2, rel=0.04)
    assert np.exp(fit.parameters[1]) == pytest.approx(9.5, rel=0.08)
    assert fit.data_rank == 2
    assert fit.data_identifiable == (True, True)


def test_correlated_population_prior_is_supported():
    t, radius, sigma = _series()
    covariance = np.array([[0.16, 0.08], [0.08, 0.25]])
    fit = fit_adaptive_decelerating_parameters(
        t,
        radius,
        sigma,
        np.array([np.log(3.0), np.log(11.0)]),
        np.sqrt(np.diag(covariance)),
        prior_cov_log=covariance,
    )
    assert fit.converged
    assert np.all(np.isfinite(fit.covariance_log))
    assert np.allclose(fit.covariance_log, fit.covariance_log.T)


def test_short_window_does_not_claim_weak_tau_as_data_identified():
    t, radius, sigma = _series(noise_sd=1.0)
    fit = fit_adaptive_decelerating_parameters(
        t[:5],
        radius[:5],
        sigma[:5],
        np.array([np.log(3.2), np.log(9.5)]),
        np.array([0.7, 0.8]),
    )
    assert not fit.data_identifiable[1]
    assert fit.parameter_status[1] == "PRIOR_SUPPORTED"


def test_sequential_twin_uses_only_revealed_frames():
    t, radius_a, sigma = _series(noise_sd=0.6, seed=21)
    radius_b = radius_a.copy()
    radius_b[9:] = radius_b[9:] * 1.4 + 30.0
    kwargs = dict(
        sigma_core_px=sigma,
        prior_log_parameters_px=np.array([np.log(3.1), np.log(10.0)]),
        prior_sd_log=np.array([0.8, 0.8]),
        n_posterior_draws=200,
        seed=10,
    )
    twin_a = AdaptiveDeceleratingTwin(t, radius_a, **kwargs)
    twin_b = AdaptiveDeceleratingTwin(t, radius_b, **kwargs)
    record_a = twin_a.step(8)
    record_b = twin_b.step(8)
    assert record_a["speed_norm_per_h"] == pytest.approx(
        record_b["speed_norm_per_h"], abs=1e-12
    )
    assert record_a["tau_dec_h"] == pytest.approx(record_b["tau_dec_h"], abs=1e-12)
    assert record_a["rho_core_mean"] == pytest.approx(record_b["rho_core_mean"])


def test_sequential_updates_reveal_each_intermediate_frame_once():
    t, radius, sigma = _series(noise_sd=0.5)
    twin = AdaptiveDeceleratingTwin(
        t,
        radius,
        sigma_core_px=sigma,
        prior_log_parameters_px=np.array([np.log(3.2), np.log(9.5)]),
        prior_sd_log=np.array([0.8, 0.8]),
        seed=12,
    )
    early = twin.step(4)
    later = twin.step(8)
    assert early["n_revealed_frames"] == 5
    assert later["n_revealed_frames"] == 9
    assert later["origin_index"] == 8
    assert len(twin.history) == 2
    with pytest.raises(ValueError):
        twin.step(8)
    with pytest.raises(ValueError):
        twin.step(26)


def test_uncertain_initial_radius_creates_correlated_observation_model():
    t, radius, sigma = _series(noise_sd=0.0)
    fit = fit_adaptive_decelerating_parameters(
        t,
        radius,
        np.full_like(radius, 3.0),
        np.array([np.log(3.2), np.log(9.5)]),
        np.array([0.8, 0.8]),
    )
    assert fit.converged
    assert np.all(np.isfinite(fit.data_sd_log))
    assert fit.data_rank == 2


def test_prior_temperature_controls_how_far_observations_move_population_prior():
    t = np.arange(26, dtype=float)
    r0 = 85.0
    true_r = r0 * decelerating_radius(t, np.log(3.2 / r0), np.log(9.5))
    sigma = np.full(t.size, 0.6)
    prior = np.array([np.log(6.0), np.log(16.0)])
    prior_sd = np.array([0.30, 0.40])
    strong = fit_adaptive_decelerating_parameters(
        t,
        true_r,
        sigma,
        prior,
        prior_sd,
        prior_temperature=0.25,
    )
    weak = fit_adaptive_decelerating_parameters(
        t,
        true_r,
        sigma,
        prior,
        prior_sd,
        prior_temperature=2.0,
    )
    prior_norm = np.array([prior[0] - np.log(r0), prior[1]])
    strong_distance = np.linalg.norm(strong.parameters - prior_norm)
    weak_distance = np.linalg.norm(weak.parameters - prior_norm)
    assert strong_distance < weak_distance
    assert np.all(np.isfinite(strong.parameters))
    assert np.all(np.isfinite(weak.parameters))


def test_prior_temperature_must_be_positive():
    t, radius, sigma = _series()
    with pytest.raises(ValueError, match="prior_temperature"):
        fit_adaptive_decelerating_parameters(
            t,
            radius,
            sigma,
            np.array([np.log(3.2), np.log(9.5)]),
            np.array([0.8, 0.8]),
            prior_temperature=0.0,
        )


def test_nested_selector_uses_training_only_spheroids_and_returns_registered_grid():
    from digital_twin.adaptive_front_selection import select_adaptive_front_hyperparameters

    t = np.arange(12, dtype=float)
    items = []
    for index, speed in enumerate([2.8, 3.0, 3.2, 3.4]):
        r0 = 80.0 + 2.0 * index
        radius = r0 * decelerating_radius(
            t, np.log(speed / r0), np.log(8.0 + 0.5 * index)
        )
        items.append(
            {
                "condition": "control",
                "spheroid": f"S{index}",
                "t_h": t,
                "r_core_px": radius,
                "sigma_core_px": np.full(t.size, 0.5),
            }
        )
    selected = select_adaptive_front_hyperparameters(
        items,
        [3, 6],
        prior_temperatures=[0.5, 1.0],
        adaptive_weights=[0.0, 1.0],
        n_posterior_draws=80,
        seed=17,
    )
    assert selected["selection_scope"] == "inner_leave_one_spheroid_out_training_only"
    assert selected["n_inner_validation_spheroids"] == 4
    assert len(selected["candidates"]) == 4
    assert selected["selected_prior_temperature"] in {0.5, 1.0}
    assert selected["selected_adaptive_weight"] in {0.0, 1.0}
    assert np.isfinite(selected["selected_inner_cv_spheroid_mean_rmse"])



def test_interval_front_velocity_derives_signed_pixel_and_normalized_rates():
    times = np.array([4.0, 5.0, 7.0])
    rho = np.array([1.2, 1.25, 1.21])
    result = interval_front_velocity(times, rho, initial_radius_px=80.0)
    assert result["interval_midpoint_h"] == pytest.approx([4.5, 6.0])
    assert result["speed_norm_per_h"] == pytest.approx([0.05, -0.02])
    assert result["speed_px_per_h"] == pytest.approx([4.0, -1.6])


@pytest.mark.parametrize(
    ("times", "rho", "radius_px"),
    [
        ([0.0], [1.0], 80.0),
        ([0.0, 0.0], [1.0, 1.1], 80.0),
        ([0.0, 1.0], [1.0], 80.0),
        ([0.0, 1.0], [1.0, 1.1], 0.0),
        ([0.0, 1.0], [1.0, 0.0], 80.0),
    ],
)
def test_interval_front_velocity_rejects_invalid_inputs(times, rho, radius_px):
    with pytest.raises(ValueError):
        interval_front_velocity(
            np.asarray(times), np.asarray(rho), initial_radius_px=radius_px
        )
