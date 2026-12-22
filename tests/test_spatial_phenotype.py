"""Synthetic tests for spatial phenotype extraction and prefix-only dynamics."""

from __future__ import annotations

import numpy as np
import pytest

from digital_twin.spatial_phenotype import (
    _directionality,
    detect_single_change_point,
    measure_spatial_phenotypes,
    summarize_spatial_dynamics,
)


def _synthetic_series(
    n_frames: int = 12, *, elongated: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2026)
    height = width = 128
    yy, xx = np.mgrid[:height, :width]
    frames = np.full((n_frames, height, width), 180.0, dtype=float)
    for index in range(n_frames):
        radius = 20.0 + 0.45 * index
        if elongated:
            region = ((yy - 64.0) / (radius * 1.65)) ** 2 + (
                (xx - 64.0) / (radius * 0.68)
            ) ** 2 <= 1.0
        else:
            region = np.hypot(yy - 64.0, xx - 64.0) <= radius
        noisy = rng.normal(175.0, 18.0, size=(height, width))
        background = rng.normal(180.0, 1.0, size=(height, width))
        frames[index] = np.where(region, noisy, background)
    return np.clip(frames, 0, 255).astype(np.uint8), np.arange(n_frames, dtype=float)


def test_spatial_features_have_expected_shapes_and_bounded_descriptors():
    frames, times = _synthetic_series()
    result = measure_spatial_phenotypes(frames, times, margin=8)
    features = result["features"]
    assert result["version"] == "mv3_spatial_phenotype_v3"
    assert result["coordinate_system"] == "fixed_frame0_core_centroid_and_radius"
    assert features["core_area_px2"].shape == (len(times),)
    assert features["invasion_burden_ratio"].shape == (len(times),)
    assert features["radial_profile_fraction"].shape == (len(times), 8)
    assert features["angular_occupancy_fraction"].shape == (len(times), 12)
    assert features["sector_radius_q90_px"].shape == (len(times), 12)
    assert np.all((features["core_circularity"] >= 0.0) & (features["core_circularity"] <= 1.0))
    assert np.all((features["core_solidity"] >= 0.0) & (features["core_solidity"] <= 1.0))
    assert np.all((features["texture_positive_fraction"] >= 0.0) & (
        features["texture_positive_fraction"] <= 1.0
    ))
    assert np.all(result["threshold_sensitivity_sd"]["core_area_px2"] >= 0.0)
    assert result["initial_core_radius_px"] > 0.0


def test_shape_descriptors_distinguish_elongated_core_from_approximately_round_core():
    round_frames, times = _synthetic_series()
    elongated_frames, _ = _synthetic_series(elongated=True)
    round_result = measure_spatial_phenotypes(round_frames, times, margin=8)
    elongated_result = measure_spatial_phenotypes(elongated_frames, times, margin=8)
    round_aspect = float(round_result["features"]["core_aspect_ratio"][0])
    elongated_aspect = float(elongated_result["features"]["core_aspect_ratio"][0])
    assert elongated_aspect > round_aspect + 0.35
    assert float(round_result["features"]["core_solidity"][0]) > 0.75


def test_spatial_measurement_prefix_is_invariant_to_unrevealed_future_frames():
    frames, times = _synthetic_series()
    changed = frames.copy()
    changed[7:] = np.flip(changed[7:], axis=2)
    assert not np.array_equal(frames[7:], changed[7:])
    prefix = measure_spatial_phenotypes(frames[:7], times[:7], margin=8)
    # The first seven frames must not depend on later frames being absent, present or altered.
    for series in (frames, changed):
        full = measure_spatial_phenotypes(series, times, margin=8)
        assert full["initial_core_radius_px"] == prefix["initial_core_radius_px"]
        for group in ("features", "threshold_sensitivity_sd"):
            for key, values in prefix[group].items():
                assert np.array_equal(values, full[group][key][:7], equal_nan=True), key
        for key in ("frame_edge_clipped", "core_touches_border", "invasion_burden_denominator_ok"):
            assert np.array_equal(prefix[key], full[key][:7]), key


def test_dynamics_uses_only_requested_prefix_and_derivatives_have_correct_units():
    times = np.arange(12, dtype=float)
    core_radius = 20.0 + 0.5 * times
    altered_future = core_radius.copy()
    altered_future[9:] = [80.0, 95.0, 120.0]
    features_a = {"core_radius_px": core_radius, "extent_radius90_px": 30 + times}
    features_b = {"core_radius_px": altered_future, "extent_radius90_px": 30 + times}
    result_a = summarize_spatial_dynamics(times, features_a, origin_index=8)
    result_b = summarize_spatial_dynamics(times, features_b, origin_index=8)
    a = result_a["series"]["core_radius_px"]
    b = result_b["series"]["core_radius_px"]
    assert result_a["temporal_scope"] == "revealed_prefix_only"
    assert result_a["n_revealed_frames"] == 9
    assert np.allclose(a["velocity_per_h"], 0.5)
    assert np.allclose(a["velocity_per_h"], b["velocity_per_h"])
    assert np.allclose(a["acceleration_per_h2"], b["acceleration_per_h2"])
    assert a["change_point"]["detected"] is False


def test_change_point_detects_a_large_continuous_slope_change():
    times = np.arange(16, dtype=float)
    values = 2.0 + 0.1 * times + 0.7 * np.maximum(0.0, times - 8.0)
    result = detect_single_change_point(times, values, min_segment=4, bic_margin=6.0)
    assert result["detected"] is True
    assert result["change_time_h"] == pytest.approx(8.0)
    assert result["slope_after"] > result["slope_before"]


def test_change_point_does_not_flag_a_simple_linear_series():
    times = np.arange(16, dtype=float)
    result = detect_single_change_point(times, 4.0 + 0.35 * times, min_segment=4)
    assert result["detected"] is False
    assert result["change_time_h"] is None


def test_spatial_and_temporal_functions_reject_invalid_inputs():
    with pytest.raises(ValueError, match="frames must be finite"):
        measure_spatial_phenotypes(np.zeros((1, 32, 32)))
    frames, times = _synthetic_series()
    with pytest.raises(ValueError, match="strictly increasing"):
        measure_spatial_phenotypes(frames, times[::-1])
    features = {"core_radius_px": np.arange(12, dtype=float)}
    with pytest.raises(ValueError, match="origin_index"):
        summarize_spatial_dynamics(times, features, origin_index=12)



def test_front_roughness_radius_ignores_texture_inside_the_outer_annulus():
    from digital_twin.spatial_phenotype import _sector_front_radii

    shape = (100, 100)
    yy, xx = np.indices(shape)
    distance = np.hypot(yy - 50.0, xx - 50.0)
    angle = np.mod(np.arctan2(yy - 50.0, xx - 50.0), 2.0 * np.pi)
    n_sectors = 12
    sectors = np.minimum(
        np.floor(angle * n_sectors / (2.0 * np.pi)).astype(int), n_sectors - 1
    )
    valid = np.ones(shape, dtype=bool)
    outer = (distance >= 15.0) & (distance <= 45.0)
    baseline = outer & (distance >= 22.0) & (distance <= 26.0)
    perturbed = baseline | ((distance >= 2.0) & (distance <= 12.0))
    r0 = _sector_front_radii(
        baseline, distance, sectors, valid, outer, n_sectors=n_sectors, minimum_pixels=5
    )
    r1 = _sector_front_radii(
        perturbed, distance, sectors, valid, outer, n_sectors=n_sectors, minimum_pixels=5
    )
    assert np.allclose(r0, r1, equal_nan=True)


def test_specific_area_growth_rate_and_projected_area_doubling_time():
    times = np.arange(8, dtype=float)
    areas = 100.0 * np.exp(0.12 * times)
    result = summarize_spatial_dynamics(
        times,
        {"core_radius_px": np.sqrt(areas / np.pi), "core_area_px2": areas},
        origin_index=5,
    )
    growth = result["area_growth"]
    assert np.allclose(growth["specific_area_growth_rate_per_h"], 0.12)
    assert np.allclose(growth["area_doubling_time_h"], np.log(2.0) / 0.12)
    assert len(growth["time_midpoint_h"]) == 5


def test_directional_front_metrics_detect_a_persistent_single_sector_front():
    times = np.arange(8, dtype=float)
    radii = np.full((8, 12), 20.0)
    radii[:, 0] += 0.8 * times
    result = summarize_spatial_dynamics(
        times,
        {"core_radius_px": 20.0 + 0.1 * times, "sector_radius_q90_px": radii},
        origin_index=5,
    )
    directional = result["directional_front"]
    assert np.allclose(np.asarray(directional["sector_front_velocity_px_per_h"])[:, 0], 0.8)
    assert np.allclose(np.asarray(directional["directionality_index"]), 1.0)
    assert np.allclose(np.asarray(directional["directional_persistence_cosine"]), 1.0)
    assert directional["n_persistence_pairs"] == 4


def test_directional_and_area_outputs_are_prefix_only():
    times = np.arange(8, dtype=float)
    areas = 100.0 * np.exp(0.05 * times)
    radii = np.full((8, 12), 20.0)
    radii[:, 2] += 0.25 * times
    altered_areas = areas.copy()
    altered_areas[6:] *= 10.0
    altered_radii = radii.copy()
    altered_radii[6:] += 30.0
    first = summarize_spatial_dynamics(
        times, {"core_area_px2": areas, "sector_radius_q90_px": radii}, origin_index=5
    )
    second = summarize_spatial_dynamics(
        times,
        {"core_area_px2": altered_areas, "sector_radius_q90_px": altered_radii},
        origin_index=5,
    )
    assert first["area_growth"] == second["area_growth"]
    assert first["directional_front"] == second["directional_front"]


def _speckle(region: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    noisy = rng.normal(175.0, 18.0, size=region.shape)
    background = rng.normal(180.0, 1.0, size=region.shape)
    return np.clip(np.where(region, noisy, background), 0, 255).astype(np.uint8)


def test_burden_ratio_has_its_absolute_area_and_flags_a_collapsed_core():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[:128, :128]
    distance = np.hypot(yy - 64.0, xx - 64.0)
    # Separate fragments, each smaller than the collapsed core.
    halo = np.zeros_like(distance, dtype=bool)
    for angle in 2.0 * np.pi * np.arange(10) / 10:
        halo |= np.hypot(yy - 64 - 44 * np.sin(angle), xx - 64 - 44 * np.cos(angle)) <= 3.0
    frames = np.stack([
        _speckle(distance <= 20.0, rng),
        _speckle((distance <= 20.0) | halo, rng),
        _speckle((distance <= 6.0) | halo, rng),
    ])
    result = measure_spatial_phenotypes(frames, margin=8, k_offsets=(0.0,))
    features = result["features"]
    assert np.allclose(
        features["invasion_burden_ratio"],
        features["dispersed_texture_area_px2"] / features["core_area_px2"],
    )
    assert features["dispersed_texture_area_px2"][1] > 100.0
    ok = result["invasion_burden_denominator_ok"]
    assert ok.tolist() == [True, True, False]
    # The flag reports the ratio of the collapsed frame; it does not remove it.
    assert np.isfinite(features["invasion_burden_ratio"][2])


def test_sector_without_valid_pixels_is_missing_not_empty():
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:128, :128]
    # The core sits against the left margin: leftward sectors have no valid outer pixel.
    region = np.hypot(yy - 64.0, xx - 24.0) <= 14.0
    frames = np.stack([_speckle(region, rng) for _ in range(2)])
    occupancy = measure_spatial_phenotypes(frames, margin=10, n_angular_sectors=36)["features"][
        "angular_occupancy_fraction"
    ]
    assert np.isnan(occupancy).any()
    assert np.isfinite(occupancy).any()


def test_directionality_is_missing_when_too_few_sectors_are_measurable():
    times = np.arange(4, dtype=float)
    radii = np.full((4, 12), np.nan)
    radii[:, 0] = 20.0 + 2.0 * times  # one measurable sector, moving outwards
    front = summarize_spatial_dynamics(times, {"sector_radius_q90_px": radii})[
        "directional_front"
    ]
    assert front["directionality_status"] == ["insufficient_valid_sectors"] * 3
    assert front["n_valid_sectors"] == [1, 1, 1]
    assert np.all(np.isnan(front["directionality_index"]))
    assert np.all(np.isnan(front["preferred_direction_deg"]))
    assert front["mean_directionality_index"] is None
    assert front["subpixel_motion"] == [None] * 3


def test_static_and_subpixel_fronts_are_flagged():
    times = np.arange(3, dtype=float)
    static = summarize_spatial_dynamics(
        times, {"sector_radius_q90_px": np.full((3, 12), 20.0)}
    )["directional_front"]
    assert static["directionality_status"] == ["no_outward_motion"] * 2
    assert static["subpixel_motion"] == [True, True]
    radii = np.full((3, 12), 20.0)
    radii[1, 0] += 0.1
    radii[2, 0] += 5.0
    moving = summarize_spatial_dynamics(times, {"sector_radius_q90_px": radii})[
        "directional_front"
    ]
    assert moving["subpixel_motion"] == [True, False]


def test_permutation_p_separates_a_cosine_front_from_isotropic_noise():
    from digital_twin.spatial_phenotype import directionality_permutation_p

    angles = 2.0 * np.pi * (np.arange(12) + 0.5) / 12
    assert directionality_permutation_p(np.cos(angles), angles) < 0.01
    # Equal velocities and a single outward sector carry no angular order.
    assert directionality_permutation_p(np.ones(12), angles) == 1.0
    single = np.zeros(12)
    single[4] = 3.0
    assert directionality_permutation_p(single, angles) == 1.0
    # Under the null the test rejects at about its nominal rate (binomial SD 0.011) ...
    rng = np.random.default_rng(11)
    noise = rng.normal(size=(400, 12))
    p = np.array([directionality_permutation_p(v, angles, n_permutations=199) for v in noise])
    assert np.mean(p <= 0.05) < 0.09
    # ... whereas most noise draws exceed the 0.15 index used to report a heading.
    weights = np.maximum(noise, 0.0)
    index = np.abs((weights * np.exp(1j * angles)).sum(1)) / weights.sum(1)
    assert np.mean(index >= 0.15) > 0.8


def test_edge_censored_intervals_are_flagged_and_left_out_of_the_uncensored_mean():
    times = np.arange(5, dtype=float)
    angles = 2.0 * np.pi * (np.arange(12) + 0.5) / 12
    radii = 30.0 + times[:, None] * (1.0 + 0.5 * np.cos(angles))[None, :]
    radii[4, 0] += 40.0  # field-of-view artefact in the censored frame
    features = {
        "core_area_px2": 100.0 * np.exp(0.1 * times),
        "sector_radius_q90_px": radii,
    }
    censored = np.array([False, False, False, False, True])
    plain = summarize_spatial_dynamics(times, features)
    flagged = summarize_spatial_dynamics(times, features, edge_censored=censored)
    front = flagged["directional_front"]
    assert front["interval_edge_censored"] == [False, False, False, True]
    assert flagged["area_growth"]["interval_edge_censored"] == [False, False, False, True]
    assert front["directionality_index"] == plain["directional_front"]["directionality_index"]
    assert front["mean_directionality_index_uncensored"] == pytest.approx(0.25)
    assert front["mean_directionality_index"] > 0.26
    assert plain["directional_front"]["interval_edge_censored"] is None
    # Flags beyond the origin must not leak into the prefix summary.
    prefix = summarize_spatial_dynamics(times, features, origin_index=3, edge_censored=censored)
    assert prefix["directional_front"]["interval_edge_censored"] == [False] * 3
    with pytest.raises(ValueError, match="edge_censored"):
        summarize_spatial_dynamics(times, features, edge_censored=censored[:3])


def test_directionality_index_is_biased_without_any_direction():
    rng = np.random.default_rng(0)
    velocity = rng.normal(size=(200_000, 12))
    angles = 2.0 * np.pi * (np.arange(12) + 0.5) / 12
    velocity = velocity[(velocity > 0).any(axis=1)]
    index = _directionality(np.clip(velocity, 0.0, None), angles)
    # Reported in reports/PHASE16_BIOLOGICAL_PHENOTYPES.md.
    assert np.median(index) == pytest.approx(0.38, abs=0.01)
    assert np.quantile(index, 0.95) == pytest.approx(0.78, abs=0.01)
    assert np.mean(index >= 0.15) == pytest.approx(0.90, abs=0.01)
