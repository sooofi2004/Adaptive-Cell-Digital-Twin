"""Tests for the image-derived texture-occupancy proxy and its forecast."""

from __future__ import annotations

import numpy as np
import pytest

from digital_twin.texture_occupancy import (
    TEXTURE_FORECAST_METHODS,
    forecast_texture_occupancy,
    measure_texture_occupancy,
    select_texture_forecast_method,
)


def _item(scale: float = 1.0, shift: float = 0.0) -> dict:
    t = np.arange(10, dtype=float)
    latent = -3.2 + scale * 0.12 * t + shift * np.sin(0.6 * t)
    p = 1.0 / (1.0 + np.exp(-latent))
    return {
        "condition": "control",
        "spheroid": f"S{scale:.2f}_{shift:.3f}",
        "t_h": t,
        "texture_occupancy": p,
    }


def test_texture_occupancy_measurement_is_bounded_and_reports_sensitivity():
    rng = np.random.default_rng(42)
    frames = np.full((3, 64, 64), 180, dtype=np.uint8)
    yy, xx = np.mgrid[:64, :64]
    patch = np.hypot(yy - 32, xx - 32) < 18
    for index in range(frames.shape[0]):
        noisy = rng.normal(175.0, 18.0, size=(64, 64))
        frames[index, patch] = np.clip(noisy[patch], 0, 255).astype(np.uint8)
    result = measure_texture_occupancy(frames, margin=4)
    assert result["fraction"].shape == (3,)
    assert result["threshold_sensitivity_sd"].shape == (3,)
    assert np.all((result["fraction"] >= 0.0) & (result["fraction"] <= 1.0))
    assert np.all(result["threshold_sensitivity_sd"] >= 0.0)
    assert result["interpretation"] == "2d_texture_positive_pixel_fraction_not_cell_density"


def test_texture_occupancy_measurement_rejects_bad_inputs():
    with pytest.raises(ValueError, match="frames must be finite"):
        measure_texture_occupancy(np.zeros((8, 8)))
    with pytest.raises(ValueError, match="margin"):
        measure_texture_occupancy(np.zeros((2, 32, 32)), margin=16)
    with pytest.raises(ValueError, match="threshold multipliers"):
        measure_texture_occupancy(np.zeros((2, 32, 32)), k=0.1, k_offsets=(-0.5,))


@pytest.mark.parametrize("method", TEXTURE_FORECAST_METHODS)
def test_forecast_methods_return_bounded_future_trajectory(method: str):
    training = [_item(0.9), _item(1.0, 0.01), _item(1.1, -0.01)]
    target = _item(1.05)
    prediction = forecast_texture_occupancy(
        training,
        target["t_h"][:6],
        target["texture_occupancy"][:6],
        target["t_h"][6:],
        method=method,
    )
    assert prediction.shape == target["t_h"][6:].shape
    assert np.all(np.isfinite(prediction))
    assert np.all((prediction >= 0.0) & (prediction <= 1.0))


def test_functional_forecast_is_invariant_to_unrevealed_target_future():
    training = [_item(0.9), _item(1.0), _item(1.1)]
    target_a = _item(1.0)
    target_b = _item(1.0)
    target_b["texture_occupancy"] = target_b["texture_occupancy"].copy()
    target_b["texture_occupancy"][6:] = np.linspace(0.8, 0.95, 4)
    origin = 4
    first = forecast_texture_occupancy(
        training, target_a["t_h"][: origin + 1],
        target_a["texture_occupancy"][: origin + 1],
        target_a["t_h"][origin + 1 :], method="functional_delta"
    )
    second = forecast_texture_occupancy(
        training, target_b["t_h"][: origin + 1],
        target_b["texture_occupancy"][: origin + 1],
        target_b["t_h"][origin + 1 :], method="functional_delta"
    )
    assert np.array_equal(first, second)


def test_nested_selector_uses_inner_leave_one_spheroid_out():
    training = [_item(0.85), _item(0.95, 0.01), _item(1.05, -0.01), _item(1.15, 0.02)]
    result = select_texture_forecast_method(training, origins=[2, 4, 6])
    assert result["selection_scope"] == "inner_leave_one_spheroid_out_training_only"
    assert result["selected_method"] in TEXTURE_FORECAST_METHODS
    assert result["n_inner_validation_spheroids"] == len(training)
    assert len(result["candidates"]) == len(TEXTURE_FORECAST_METHODS)


def test_nested_selector_rejects_small_or_mixed_condition_cohorts():
    with pytest.raises(ValueError, match="at least three"):
        select_texture_forecast_method([_item(1.0), _item(1.1)], origins=[2])
    mixed = [_item(0.9), _item(1.0), _item(1.1)]
    mixed[1]["condition"] = "tgf_beta"
    with pytest.raises(ValueError, match="one experimental condition"):
        select_texture_forecast_method(mixed, origins=[2])


def test_forecast_validates_inputs_and_training_coverage():
    training = [_item(0.9)]
    target = _item(1.0)
    with pytest.raises(ValueError, match="at least two"):
        forecast_texture_occupancy(
            training, target["t_h"][:5], target["texture_occupancy"][:5],
            target["t_h"][5:], method="functional_delta"
        )
    with pytest.raises(ValueError, match="unknown texture"):
        forecast_texture_occupancy(
            training, target["t_h"][:5], target["texture_occupancy"][:5],
            target["t_h"][5:], method="invented"
        )
