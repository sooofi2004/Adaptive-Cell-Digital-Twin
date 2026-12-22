"""Data preparation behind the research figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from digital_twin.figure_data import (
    bootstrap_mean_ci,
    check_against_registered_errors,
    default_front_forecasts,
    median_error_spheroids,
    prefix_parameters,
    radius_series,
    spheroid_rmse,
    training_keys,
)

EXPERIMENTS = Path(__file__).resolve().parents[1] / "reports/experiments"
HOURS = np.arange(16, dtype=float)


def _radii(speeds=(3.0, 3.0, 3.0), tau=8.0):
    return {
        ("control", f"S{i + 1}"): 80.0 + speed * tau * (1.0 - np.exp(-HOURS / tau))
        for i, speed in enumerate(speeds)
    }


def test_committed_radii_reproduce_the_registered_default_forecast_errors():
    registered = pd.read_csv(EXPERIMENTS / "phase12/real_evaluation_rows.csv")
    radii = radius_series(pd.read_csv(EXPERIMENTS / "spheroid_radius_px.csv"))
    keys = sorted(set(zip(registered["condition"], registered["spheroid"], strict=True)))
    assert len(keys) == 15
    forecasts = default_front_forecasts(radii, keys, (4, 8, 12, 16))
    assert check_against_registered_errors(forecasts, registered) < 5e-4
    forecasts.loc[0, "forecast_px"] += 1.0
    with pytest.raises(ValueError, match="differ from the registered run"):
        check_against_registered_errors(forecasts, registered)


def test_default_forecast_is_exact_for_a_shared_law_and_ignores_the_target_future():
    radii = _radii()
    keys = list(radii)
    exact = default_front_forecasts(radii, keys, (4,))
    assert np.allclose(exact["forecast_px"], exact["observed_px"], atol=1e-3)
    altered = {**radii, keys[0]: np.where(HOURS > 4, 500.0, radii[keys[0]])}
    changed = default_front_forecasts(altered, keys, (4,))
    target = exact["spheroid"] == "S1"
    assert np.allclose(exact.loc[target, "forecast_px"], changed.loc[target, "forecast_px"])


def test_training_keys_exclude_the_target_and_other_conditions():
    keys = [("a", "S1"), ("a", "S2"), ("a", "S3"), ("b", "S1")]
    assert training_keys(keys, ("a", "S1")) == [("a", "S2"), ("a", "S3")]
    with pytest.raises(ValueError, match="training spheroids"):
        training_keys(keys, ("b", "S1"))


def test_spheroid_rmse_weights_spheroids_not_forecasts():
    rows = pd.DataFrame({
        "method": "m", "condition": "c", "spheroid": ["S1"] * 3 + ["S2"],
        "sq_err_rho": [1.0, 1.0, 1.0, 9.0],
    })
    table = spheroid_rmse(rows)
    assert table["rmse"].tolist() == [1.0, 3.0]
    assert table["n_forecasts"].tolist() == [3, 1]
    mean, lower, upper = bootstrap_mean_ci(table["rmse"])
    assert (mean, lower, upper) == (2.0, 1.0, 3.0)
    assert median_error_spheroids(table, "m") == [("c", "S1")]


def test_prefix_parameters_recover_the_law_and_do_not_use_later_frames():
    radii = _radii((2.9, 3.0, 3.1))
    keys = list(radii)
    table = prefix_parameters(radii, keys)
    last = table[(table["spheroid"] == "S2") & (table["frame"] == 15)].set_index("parameter")
    assert last.loc["speed_px_per_h", "estimate"] == pytest.approx(3.0, rel=0.05)
    assert last.loc["tau_h", "estimate"] == pytest.approx(8.0, rel=0.05)
    altered = {**radii, keys[0]: np.where(HOURS > 6, 300.0, radii[keys[0]])}
    early = (table["spheroid"] == "S1") & (table["frame"] <= 6)
    changed = prefix_parameters(altered, keys)
    pd.testing.assert_frame_equal(table[early], changed[early])
