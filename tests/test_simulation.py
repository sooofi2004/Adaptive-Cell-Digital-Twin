from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from digital_twin.physics import fisher_kpp as fk
from digital_twin.simulation import (
    Intervention,
    make_initial_condition,
    make_initial_condition_like,
    score_scenario_forecast,
    simulate_scenario,
    summarise_trajectory,
)

jax.config.update("jax_enable_x64", True)

DX = 87.6
DT = 1.0 / 3.0
PHI = np.log([1300.0, 0.28, 2600.0])


@pytest.mark.parametrize("geometry", ["circular", "elliptical", "triangular", "gaussian", "ring"])
def test_initial_conditions_are_finite_nonnegative_and_well_shaped(geometry):
    field = make_initial_condition((32, 40), dx_um=DX, geometry=geometry)
    assert field.shape == (32, 40)
    assert np.isfinite(field).all()
    assert field.min() >= 0
    assert field.max() <= 2200.0 + 1e-8
    assert field.max() > 100.0


def test_scenario_solver_matches_reference_fisher_kpp_without_intervention():
    initial = make_initial_condition((20, 22), dx_um=DX)
    result = simulate_scenario(initial, PHI, 5, dx_um=DX, dt_h=DT, pad_cells=8)
    n_sub = fk.stable_substeps(DT, DX, 1300.0, 0.28)
    reference = fk.make_simulator(DX, DT, n_sub, pad=8)(
        jnp.asarray(initial), jnp.asarray(PHI), 5)
    np.testing.assert_allclose(result.frames[1:], np.asarray(reference), rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(result.phi_by_step, np.tile(PHI, (5, 1)))
    assert result.frames.shape == (6, 20, 22)
    assert result.intervention_frames == ()


def test_intervention_changes_parameters_only_after_its_start_frame():
    initial = make_initial_condition((24, 24), dx_um=DX)
    base = simulate_scenario(initial, PHI, 8, dx_um=DX, dt_h=DT)
    treated = simulate_scenario(
        initial, PHI, 8, dx_um=DX, dt_h=DT,
        interventions=[Intervention(4, r_multiplier=0.25, label="growth suppression")],
    )
    np.testing.assert_allclose(treated.frames[:5], base.frames[:5], rtol=1e-10, atol=1e-8)
    assert not np.allclose(treated.frames[5:], base.frames[5:])
    np.testing.assert_allclose(treated.phi_by_step[:4], base.phi_by_step[:4])
    np.testing.assert_allclose(
        treated.phi_by_step[4, 1], PHI[1] + np.log(0.25), rtol=0, atol=1e-12)
    assert treated.intervention_frames == (4,)


def test_scenario_can_apply_multiple_distinct_interventions():
    initial = make_initial_condition((20, 20), dx_um=DX)
    result = simulate_scenario(
        initial, PHI, 9, dx_um=DX,
        interventions=[
            Intervention(3, d_multiplier=0.5),
            Intervention(6, r_multiplier=0.4, k_multiplier=0.8),
        ],
    )
    expected = PHI.copy()
    expected[0] += np.log(0.5)
    np.testing.assert_allclose(result.phi_by_step[3], expected)
    expected[1] += np.log(0.4)
    expected[2] += np.log(0.8)
    np.testing.assert_allclose(result.phi_by_step[6], expected)
    assert result.intervention_frames == (3, 6)


def test_summary_metrics_have_expected_units_and_shapes():
    field = np.zeros((3, 10, 10))
    field[:, 2:8, 2:8] = 100.0
    out = summarise_trajectory(field, dx_um=100.0, front_threshold=50.0)
    assert out["occupied_area_mm2"].shape == (3,)
    np.testing.assert_allclose(out["occupied_area_mm2"], 0.36)
    np.testing.assert_allclose(out["equivalent_radius_um"], np.sqrt(0.36e6 / np.pi))
    np.testing.assert_allclose(out["integrated_density_cells"], 36.0)
    np.testing.assert_allclose(out["mean_density_cells_mm2"], 36.0)


def test_forecast_scores_are_finite_and_coverage_is_bounded():
    truth = np.ones((4, 5, 6)) * 100.0
    mean = truth + 5.0
    var = np.ones_like(truth) * 100.0
    score = score_scenario_forecast(mean, var, truth, observation_variance=25.0)
    np.testing.assert_allclose(score["rmse"], 5.0)
    np.testing.assert_allclose(score["mae"], 5.0)
    assert np.all((score["coverage90"] >= 0) & (score["coverage90"] <= 1))
    assert np.all(score["width90"] > 0)


@pytest.mark.parametrize("kwargs", [
    {"dx_um": 0.0},
    {"dt_h": 0.0},
    {"pad_cells": 0},
])
def test_scenario_rejects_invalid_grid_settings(kwargs):
    initial = make_initial_condition((12, 12), dx_um=DX)
    settings = {"dx_um": DX, "dt_h": DT, "pad_cells": 8}
    settings.update(kwargs)
    with pytest.raises(ValueError):
        simulate_scenario(initial, PHI, 4, **settings)


def test_scenario_rejects_invalid_intervention():
    initial = make_initial_condition((12, 12), dx_um=DX)
    with pytest.raises(ValueError, match="start_frame"):
        simulate_scenario(
            initial, PHI, 4, dx_um=DX,
            interventions=[Intervention(4, r_multiplier=0.5)],
        )


def test_scatter_observations_maps_flat_indices_to_correct_two_dimensional_pixels():
    from digital_twin.simulation import scatter_observations

    image = scatter_observations((3, 4), np.array([0, 5, 11]), np.array([10.0, 20.0, 30.0]))
    assert image.shape == (3, 4)
    assert image[0, 0] == 10.0
    assert image[1, 1] == 20.0
    assert image[2, 3] == 30.0
    assert np.isnan(image).sum() == 9


def test_initial_condition_like_preserves_reference_grid_and_physical_extent():
    reference = np.zeros((77, 150, 150), dtype=np.float32)
    dx_um = 29.2
    field = make_initial_condition_like(reference, dx_um=dx_um, geometry="circular")
    assert field.shape == reference.shape[-2:]
    assert field.shape[0] * dx_um == pytest.approx(4380.0)
    assert field.shape[1] * dx_um == pytest.approx(4380.0)
    assert np.isfinite(field).all()
    assert field.min() >= 0


def test_initial_condition_like_rejects_non_image_references():
    with pytest.raises(ValueError, match="reference"):
        make_initial_condition_like(np.zeros((10,)), dx_um=29.2)
