"""Tests for the condition-aware functional front predictor."""

from __future__ import annotations

import numpy as np
import pytest

from digital_twin.functional_front import (
    functional_population_delta_forecast,
    functional_support_diagnostics,
    select_functional_front_blend_weight,
)


def _collapse_series(scale: float, shift: float = 0.0) -> dict:
    t = np.arange(12, dtype=float)
    rho = np.array(
        [1.00, 1.04, 1.09, 1.14, 1.19, 1.24, 1.28, 1.30, 1.22, 1.08, 0.91, 0.78]
    )
    rho = rho + shift * np.sin(t * 0.7)
    return {
        "condition": "tgf_beta",
        "spheroid": f"S{scale:.1f}_{shift:.3f}",
        "t_h": t,
        "r_core_px": 80.0 * scale * rho,
    }


def test_functional_forecast_transfers_future_increments_and_anchors_at_prefix():
    training = [_collapse_series(0.9), _collapse_series(1.0), _collapse_series(1.1)]
    target = _collapse_series(1.3)
    origin = 5
    future = target["t_h"][origin + 1 :]
    prediction = functional_population_delta_forecast(
        training,
        target["t_h"][: origin + 1],
        target["r_core_px"][: origin + 1],
        future,
    )
    expected = target["r_core_px"][origin + 1 :] / target["r_core_px"][0]
    assert prediction.shape == future.shape
    assert np.allclose(prediction, expected, atol=1e-12)


def test_functional_forecast_uses_only_the_revealed_target_prefix():
    training = [_collapse_series(0.9), _collapse_series(1.0), _collapse_series(1.1)]
    target_a = _collapse_series(1.0)
    target_b = _collapse_series(1.0)
    target_b["r_core_px"] = target_b["r_core_px"].copy()
    target_b["r_core_px"][6:] *= 5.0
    origin = 4
    observed_t = target_a["t_h"][: origin + 1]
    observed_r = target_a["r_core_px"][: origin + 1]
    future_t = target_a["t_h"][origin + 1 :]
    pred_a = functional_population_delta_forecast(
        training, observed_t, observed_r, future_t
    )
    # The altered target future is not an argument to the predictor; keeping
    # its revealed prefix fixed must therefore leave the prediction unchanged.
    pred_b = functional_population_delta_forecast(
        training,
        target_b["t_h"][: origin + 1],
        target_b["r_core_px"][: origin + 1],
        future_t,
    )
    assert np.array_equal(pred_a, pred_b)


def test_functional_forecast_validates_training_and_future_time_coverage():
    training = [_collapse_series(1.0)]
    with pytest.raises(ValueError, match="at least two"):
        functional_population_delta_forecast(
            training, np.array([0.0]), np.array([80.0]), np.array([1.0])
        )

    training = [_collapse_series(1.0), _collapse_series(1.1)]
    with pytest.raises(ValueError, match="cover"):
        functional_population_delta_forecast(
            training,
            np.array([0.0, 1.0]),
            np.array([80.0, 83.2]),
            np.array([12.0]),
        )


def test_nested_functional_selection_uses_inner_leave_one_out_and_registered_grid():
    training = [
        _collapse_series(0.92, 0.001),
        _collapse_series(0.97, -0.001),
        _collapse_series(1.03, 0.0015),
        _collapse_series(1.08, -0.0015),
    ]
    result = select_functional_front_blend_weight(
        training,
        origins=[3, 6],
        functional_weights=[0.0, 0.5, 1.0],
    )
    assert result["selection_scope"] == "inner_leave_one_spheroid_out_training_only"
    assert result["n_inner_validation_spheroids"] == len(training)
    assert result["selected_functional_weight"] in {0.0, 0.5, 1.0}
    assert len(result["candidates"]) == 3
    assert all(
        np.isfinite(candidate["inner_cv_spheroid_mean_rmse"])
        for candidate in result["candidates"]
    )


def test_nested_functional_selection_requires_enough_independent_spheroids():
    with pytest.raises(ValueError, match="at least three"):
        select_functional_front_blend_weight(
            [_collapse_series(1.0), _collapse_series(1.1)],
            origins=[3],
        )



def test_support_diagnostics_keep_in_distribution_target_fully_functional():
    training = [
        _collapse_series(0.9, 0.001),
        _collapse_series(1.0, -0.001),
        _collapse_series(1.1, 0.0015),
    ]
    target = training[0]
    support = functional_support_diagnostics(
        training,
        target["t_h"][:8],
        target["r_core_px"][:8],
    )
    assert support["functional_reliability"] == pytest.approx(1.0)
    assert support["functional_support_ratio"] <= 1.0


def test_support_diagnostics_downweight_out_of_distribution_prefix():
    training = [
        _collapse_series(0.9, 0.001),
        _collapse_series(1.0, -0.001),
        _collapse_series(1.1, 0.0015),
    ]
    t = np.arange(12, dtype=float)
    no_collapse = {
        "t_h": t,
        "r_core_px": 80.0 * (1.0 + 0.055 * t),
    }
    support = functional_support_diagnostics(
        training,
        no_collapse["t_h"][:10],
        no_collapse["r_core_px"][:10],
    )
    assert support["nearest_prefix_distance"] > support["training_loo_distance_threshold"]
    assert 0.0 < support["functional_reliability"] < 1.0


def test_support_diagnostics_use_only_revealed_prefix():
    training = [
        _collapse_series(0.9),
        _collapse_series(1.0),
        _collapse_series(1.1),
    ]
    target_a = _collapse_series(1.0)
    target_b = _collapse_series(1.0)
    target_b["r_core_px"] = target_b["r_core_px"].copy()
    target_b["r_core_px"][8:] = np.linspace(300.0, 900.0, 4)
    origin = 6
    support_a = functional_support_diagnostics(
        training,
        target_a["t_h"][: origin + 1],
        target_a["r_core_px"][: origin + 1],
    )
    support_b = functional_support_diagnostics(
        training,
        target_b["t_h"][: origin + 1],
        target_b["r_core_px"][: origin + 1],
    )
    assert support_a == support_b



def test_scenario_envelope_contains_training_members_and_competing_baseline():
    from digital_twin.functional_front import functional_scenario_envelope

    training = [
        _collapse_series(0.9, 0.001),
        _collapse_series(1.0, -0.001),
        _collapse_series(1.1, 0.0015),
    ]
    target = _collapse_series(1.0)
    origin = 5
    future_t = target["t_h"][origin + 1 :]
    baseline = np.linspace(1.2, 1.05, future_t.size)
    envelope = functional_scenario_envelope(
        training,
        target["t_h"][: origin + 1],
        target["r_core_px"][: origin + 1],
        future_t,
        baseline,
    )

    assert envelope["scenario_lower"].shape == future_t.shape
    assert envelope["scenario_upper"].shape == future_t.shape
    assert np.all(envelope["scenario_lower"] <= baseline)
    assert np.all(envelope["scenario_upper"] >= baseline)
    assert np.all(envelope["scenario_lower"] <= envelope["member_predictions"])
    assert np.all(envelope["scenario_upper"] >= envelope["member_predictions"])
    assert envelope["n_training_spheroids"] == 3
    assert envelope["interpretation"].endswith("_not_calibrated")


def test_scenario_envelope_is_invariant_to_unrevealed_target_future():
    from digital_twin.functional_front import functional_scenario_envelope

    training = [
        _collapse_series(0.9),
        _collapse_series(1.0),
        _collapse_series(1.1),
    ]
    target_a = _collapse_series(1.0)
    target_b = _collapse_series(1.0)
    target_b["r_core_px"] = target_b["r_core_px"].copy()
    target_b["r_core_px"][7:] *= 4.0
    origin = 5
    future_t = target_a["t_h"][origin + 1 :]
    baseline = np.linspace(1.2, 1.1, future_t.size)
    first = functional_scenario_envelope(
        training, target_a["t_h"][: origin + 1],
        target_a["r_core_px"][: origin + 1], future_t, baseline
    )
    second = functional_scenario_envelope(
        training, target_b["t_h"][: origin + 1],
        target_b["r_core_px"][: origin + 1], future_t, baseline
    )
    assert np.array_equal(first["scenario_lower"], second["scenario_lower"])
    assert np.array_equal(first["scenario_upper"], second["scenario_upper"])


def test_scenario_envelope_rejects_mismatched_baseline_shape():
    from digital_twin.functional_front import functional_scenario_envelope

    training = [_collapse_series(0.9), _collapse_series(1.0)]
    target = _collapse_series(1.0)
    with pytest.raises(ValueError, match="match future_t_h"):
        functional_scenario_envelope(
            training,
            target["t_h"][:5],
            target["r_core_px"][:5],
            target["t_h"][5:],
            np.array([1.0]),
        )
