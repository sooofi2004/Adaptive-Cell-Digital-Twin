"""Spatial phenotype extraction and prefix-only temporal dynamics for MV3 images.

All spatial measurements are 2-D bright-field image descriptors. They are not
cell counts, single-cell tracks, physical density, or 3-D tissue measurements.
The spheroid centre and radial scale are anchored to frame zero; no later frame
is used to redefine the coordinate system.

Version 3 relative to version 2 (additive unless stated):

- ``dispersed_texture_area_px2`` is the numerator of ``invasion_burden_ratio``;
  ``invasion_burden_denominator_ok`` flags frames whose connected core is too small
  for the ratio to be interpretable. The ratio itself is never clipped or blanked.
- ``core_touches_border`` and ``n_thresholds_finite`` are reported.
- Definition change: a sector with no valid pixel has a missing (NaN) angular
  occupancy instead of 0, and is left out of ``angular_occupancy_cv``.
- Definition change: the directionality index and heading are missing (NaN) in
  intervals with too few measurable sectors, instead of treating them as motionless.
- Directional intervals carry a status, sub-pixel and edge-censor flags, and a
  sector-permutation p-value.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError

from .data.spheroids import occupied_mask, textured

SPATIAL_FEATURE_VERSION = "mv3_spatial_phenotype_v3"
# Assumed interpretability limit, not a biological threshold: below a quarter of the
# frame-0 core area (half its radius) the burden ratio mainly reflects core loss.
MIN_CORE_AREA_FRACTION_FRAME0 = 0.25
# A heading needs at least half of the sectors; fewer cannot exclude one-sided coverage.
MIN_VALID_SECTOR_FRACTION = 0.5
DIRECTIONALITY_PERMUTATIONS = 999
RADIAL_EDGES_R0 = (0.0, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
FEATURE_KEYS = (
    "core_area_px2",
    "core_radius_px",
    "core_perimeter_px",
    "core_circularity",
    "core_solidity",
    "core_aspect_ratio",
    "core_eccentricity",
    "texture_positive_fraction",
    "invasion_burden_ratio",
    "dispersed_texture_area_px2",
    "dispersed_texture_fraction",
    "detached_components_count",
    "max_detached_distance_px",
    "extent_radius90_px",
    "texture_outside_4r0_fraction",
    "angular_occupancy_cv",
    "front_roughness_cv",
)


def _validate_frames(frames: np.ndarray, t_h: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    images = np.asarray(frames)
    if (
        images.ndim != 3
        or images.shape[0] < 2
        or min(images.shape[1:]) < 16
        or not np.issubdtype(images.dtype, np.number)
        or not np.all(np.isfinite(images))
    ):
        raise ValueError(
            "frames must be finite grayscale images shaped "
            "(time>=2, height>=16, width>=16)"
        )
    times = np.arange(images.shape[0], dtype=float) if t_h is None else np.asarray(t_h, dtype=float)
    if (
        times.shape != (images.shape[0],)
        or not np.all(np.isfinite(times))
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("t_h must be finite, strictly increasing, and match the frame count")
    return images, times


def _largest_core_from_texture(texture_mask: np.ndarray) -> np.ndarray:
    """Match the existing occupied_mask component rule for an already-built texture mask."""
    mask = ndi.binary_fill_holes(ndi.binary_closing(texture_mask, iterations=3))
    labels, count = ndi.label(mask)
    if count == 0:
        return np.zeros(mask.shape, dtype=bool)
    sizes = np.asarray(ndi.sum(mask, labels, range(1, count + 1)), dtype=float)
    border_labels = np.unique(
        np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    )
    interior = sizes.copy()
    interior[[value - 1 for value in border_labels if value > 0]] = 0.0
    selected = interior if interior.max() > 0 else sizes
    return labels == (int(np.argmax(selected)) + 1)


def _shape_descriptors(mask: np.ndarray) -> dict[str, float]:
    area = int(np.count_nonzero(mask))
    if area == 0:
        return {
            "core_area_px2": 0.0,
            "core_radius_px": 0.0,
            "core_perimeter_px": 0.0,
            "core_circularity": float("nan"),
            "core_solidity": float("nan"),
            "core_aspect_ratio": float("nan"),
            "core_eccentricity": float("nan"),
        }

    # Perimeter of the union of occupied unit pixel squares (grid-edge estimate).
    horizontal_pairs = int(np.count_nonzero(mask[:, 1:] & mask[:, :-1]))
    vertical_pairs = int(np.count_nonzero(mask[1:, :] & mask[:-1, :]))
    perimeter = float(4 * area - 2 * (horizontal_pairs + vertical_pairs))
    circularity = min(1.0, float(4.0 * np.pi * area / max(perimeter * perimeter, 1.0)))

    rows, cols = np.nonzero(mask)
    coords = np.column_stack((rows, cols)).astype(float)
    if coords.shape[0] >= 3:
        covariance = np.cov(coords, rowvar=False, bias=True)
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
        largest = float(eigenvalues[-1])
        smallest = float(eigenvalues[0])
        aspect = float(np.sqrt(largest / max(smallest, 1e-12)))
        eccentricity = float(np.sqrt(max(0.0, 1.0 - smallest / max(largest, 1e-12))))
    else:
        aspect = 1.0
        eccentricity = 0.0

    # Hull the boundary pixel corners so hull area approximates the pixel-cell area.
    boundary = mask & ~ndi.binary_erosion(mask, structure=np.ones((3, 3)), border_value=0)
    by, bx = np.nonzero(boundary)
    corners = np.concatenate(
        [
            np.column_stack((by - 0.5, bx - 0.5)),
            np.column_stack((by - 0.5, bx + 0.5)),
            np.column_stack((by + 0.5, bx - 0.5)),
            np.column_stack((by + 0.5, bx + 0.5)),
        ],
        axis=0,
    )
    try:
        hull_area = float(ConvexHull(corners).volume) if corners.shape[0] >= 3 else float(area)
    except QhullError:
        hull_area = float(area)
    solidity = float(np.clip(area / max(hull_area, float(area)), 0.0, 1.0))

    return {
        "core_area_px2": float(area),
        "core_radius_px": float(np.sqrt(area / np.pi)),
        "core_perimeter_px": perimeter,
        "core_circularity": circularity,
        "core_solidity": solidity,
        "core_aspect_ratio": aspect,
        "core_eccentricity": eccentricity,
    }


def _sector_front_radii(
    texture_mask: np.ndarray,
    distance: np.ndarray,
    angle_sector: np.ndarray,
    valid: np.ndarray,
    outer_annulus: np.ndarray,
    *,
    n_sectors: int,
    minimum_pixels: int,
) -> np.ndarray:
    """Compute q90 radii using only valid outer-annulus texture pixels."""
    radii = np.full(n_sectors, np.nan, dtype=float)
    texture = np.asarray(texture_mask, dtype=bool)
    valid_mask = np.asarray(valid, dtype=bool)
    outer_mask = np.asarray(outer_annulus, dtype=bool)
    angles = np.asarray(angle_sector)
    distances = np.asarray(distance, dtype=float)
    for sector in range(n_sectors):
        mask = texture & valid_mask & outer_mask & (angles == sector)
        pixels = distances[mask]
        if pixels.size >= minimum_pixels:
            radii[sector] = float(np.quantile(pixels, 0.90))
    return radii


def _one_threshold(
    images: np.ndarray,
    *,
    center_yx: tuple[float, float],
    initial_radius_px: float,
    valid: np.ndarray,
    distance: np.ndarray,
    angle_sector: np.ndarray,
    radial_bin: np.ndarray,
    radial_denominator: np.ndarray,
    sector_denominator: np.ndarray,
    radial_edges: np.ndarray,
    margin: int,
    window: int,
    k: float,
    minimum_component_area: int,
    minimum_sector_pixels: int,
) -> dict[str, np.ndarray]:
    n_frames = images.shape[0]
    n_radial = radial_edges.size - 1
    n_sectors = int(np.max(angle_sector)) + 1
    scalar = {key: np.full(n_frames, np.nan, dtype=float) for key in FEATURE_KEYS}
    radial_profile = np.full((n_frames, n_radial), np.nan, dtype=float)
    angular_occupancy = np.full((n_frames, n_sectors), np.nan, dtype=float)
    sector_radius = np.full((n_frames, n_sectors), np.nan, dtype=float)
    edge_clipped = np.zeros(n_frames, dtype=bool)
    core_touches_border = np.zeros(n_frames, dtype=bool)
    yy, xx = np.indices(images.shape[1:])
    border_width = max(margin + 2, 2)
    edge_distances = (
        center_yx[0],
        images.shape[1] - 1 - center_yx[0],
        center_yx[1],
        images.shape[2] - 1 - center_yx[1],
    )
    max_in_radius = max(min(edge_distances) - margin, 1.0)
    border = (
        (yy < border_width)
        | (yy >= images.shape[1] - border_width)
        | (xx < border_width)
        | (xx >= images.shape[2] - border_width)
    )
    outer_annulus = (distance >= initial_radius_px) & (
        distance <= radial_edges[-1] * initial_radius_px
    )

    for frame_index, frame in enumerate(images):
        raw_texture = textured(frame, window=window, k=k)
        tex = raw_texture & valid
        core = _largest_core_from_texture(raw_texture)
        scalar_values = _shape_descriptors(core)
        for key, value in scalar_values.items():
            scalar[key][frame_index] = value

        texture_count = int(np.count_nonzero(tex))
        scalar["texture_positive_fraction"][frame_index] = texture_count / int(valid.sum())
        if texture_count:
            scalar["extent_radius90_px"][frame_index] = float(
                np.quantile(distance[tex], 0.90)
            )
            scalar["texture_outside_4r0_fraction"][frame_index] = float(
                np.mean(distance[tex] > radial_edges[-1] * initial_radius_px)
            )
        else:
            scalar["extent_radius90_px"][frame_index] = 0.0
            scalar["texture_outside_4r0_fraction"][frame_index] = 0.0

        core_neighbourhood = ndi.binary_dilation(core, iterations=2)
        dispersed = tex & ~core_neighbourhood
        scalar["dispersed_texture_fraction"][frame_index] = (
            float(np.count_nonzero(dispersed) / texture_count) if texture_count else 0.0
        )
        scalar["dispersed_texture_area_px2"][frame_index] = float(np.count_nonzero(dispersed))
        core_area = int(np.count_nonzero(core))
        scalar["invasion_burden_ratio"][frame_index] = (
            float(np.count_nonzero(dispersed) / core_area) if core_area else np.nan
        )
        scalar["max_detached_distance_px"][frame_index] = (
            float(np.max(distance[dispersed])) if np.any(dispersed) else 0.0
        )

        detached_mask = ndi.binary_closing(tex, iterations=1)
        labels, count = ndi.label(detached_mask)
        if count:
            sizes = np.asarray(ndi.sum(detached_mask, labels, range(1, count + 1)), dtype=int)
            detached_labels = []
            for label_id, size in enumerate(sizes, start=1):
                component = labels == label_id
                if size >= minimum_component_area and not np.any(component & core_neighbourhood):
                    detached_labels.append(label_id)
            scalar["detached_components_count"][frame_index] = float(len(detached_labels))
        else:
            scalar["detached_components_count"][frame_index] = 0.0

        for radial_index in range(n_radial):
            region = valid & (radial_bin == radial_index)
            denominator = int(radial_denominator[radial_index])
            radial_profile[frame_index, radial_index] = (
                float(np.count_nonzero(tex & region) / denominator) if denominator else np.nan
            )

        sector_values = np.full(n_sectors, np.nan, dtype=float)
        for sector in range(n_sectors):
            sector_region = outer_annulus & (angle_sector == sector) & valid
            denominator = int(sector_denominator[sector])
            numerator = int(np.count_nonzero(tex & sector_region))
            if denominator:
                sector_values[sector] = numerator / denominator
        sector_radius[frame_index] = _sector_front_radii(
            tex,
            distance,
            angle_sector,
            valid,
            outer_annulus,
            n_sectors=n_sectors,
            minimum_pixels=minimum_sector_pixels,
        )
        sector_available = np.isfinite(sector_radius[frame_index])
        angular_occupancy[frame_index] = sector_values
        if np.count_nonzero(tex & outer_annulus) >= minimum_sector_pixels * 4:
            measurable = sector_values[np.isfinite(sector_values)]
            mean_sector = float(np.mean(measurable))
            scalar["angular_occupancy_cv"][frame_index] = (
                float(np.std(measurable) / mean_sector) if mean_sector > 1e-12 else 0.0
            )
        valid_radii = sector_radius[frame_index, sector_available]
        if valid_radii.size >= max(4, n_sectors // 3):
            mean_radius = float(np.mean(valid_radii))
            scalar["front_roughness_cv"][frame_index] = (
                float(np.std(valid_radii) / mean_radius) if mean_radius > 1e-12 else 0.0
            )

        core_touches_border[frame_index] = bool(np.any(core & border))
        edge_clipped[frame_index] = bool(
            (float(np.mean(tex[border])) > 0.05)
            or scalar["extent_radius90_px"][frame_index] >= 0.95 * max_in_radius
        )

    return {
        "scalar": scalar,
        "radial_profile_fraction": radial_profile,
        "angular_occupancy_fraction": angular_occupancy,
        "sector_radius_q90_px": sector_radius,
        "edge_clipped": edge_clipped,
        "core_touches_border": core_touches_border,
    }


def _aggregate_thresholds(values: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stack = np.stack(values, axis=0).astype(float)
    count = np.sum(np.isfinite(stack), axis=0)
    mean = np.divide(
        np.nansum(stack, axis=0),
        count,
        out=np.full(stack.shape[1:], np.nan, dtype=float),
        where=count > 0,
    )
    centered = np.where(np.isfinite(stack), stack - mean, 0.0)
    sum_sq = np.sum(centered * centered, axis=0)
    sd = np.sqrt(
        np.divide(
            sum_sq,
            count - 1,
            out=np.full(stack.shape[1:], np.nan, dtype=float),
            where=count > 1,
        )
    )
    return mean, sd


def measure_spatial_phenotypes(
    frames: np.ndarray,
    t_h: np.ndarray | None = None,
    *,
    margin: int = 10,
    window: int = 7,
    k: float = 3.0,
    k_offsets: Sequence[float] = (-0.5, 0.0, 0.5),
    n_angular_sectors: int = 12,
    minimum_component_area: int = 5,
    minimum_sector_pixels: int = 5,
) -> dict:
    """Extract interpretable shape, radial-profile, and directional descriptors.

    The centre and radius scale are estimated once from frame zero at the
    nominal threshold. Each later frame is measured independently against this
    frozen coordinate system. Threshold perturbations quantify segmentation
    sensitivity only; their spread is not a statistical confidence interval.
    """
    images, times = _validate_frames(frames, t_h)
    if (
        isinstance(margin, (bool, np.bool_))
        or not isinstance(margin, (int, np.integer))
        or margin < 0
        or 2 * margin >= min(images.shape[1:])
    ):
        raise ValueError("margin must be a non-negative integer leaving a valid image interior")
    if (
        isinstance(window, (bool, np.bool_))
        or not isinstance(window, (int, np.integer))
        or window < 1
        or window % 2 == 0
    ):
        raise ValueError("window must be a positive odd integer")
    if not np.isfinite(k) or k < 0:
        raise ValueError("k must be finite and non-negative")
    offsets = np.asarray(tuple(k_offsets), dtype=float)
    if offsets.ndim != 1 or offsets.size < 1 or not np.all(np.isfinite(offsets)):
        raise ValueError("k_offsets must be a non-empty finite sequence")
    thresholds = k + offsets
    if np.any(thresholds < 0):
        raise ValueError("all threshold multipliers must be non-negative")
    if (
        isinstance(n_angular_sectors, (bool, np.bool_))
        or not isinstance(n_angular_sectors, (int, np.integer))
        or n_angular_sectors < 4
    ):
        raise ValueError("n_angular_sectors must be an integer >= 4")
    if (
        isinstance(minimum_component_area, (bool, np.bool_))
        or not isinstance(minimum_component_area, (int, np.integer))
        or minimum_component_area < 1
        or isinstance(minimum_sector_pixels, (bool, np.bool_))
        or not isinstance(minimum_sector_pixels, (int, np.integer))
        or minimum_sector_pixels < 1
    ):
        raise ValueError("minimum pixel counts must be positive integers")

    baseline_mask = occupied_mask(images[0], window=window, k=k)
    if not np.any(baseline_mask):
        raise ValueError("frame zero has no connected core; spatial features are not identifiable")
    center_y, center_x = (float(value) for value in ndi.center_of_mass(baseline_mask))
    initial_radius = float(np.sqrt(np.count_nonzero(baseline_mask) / np.pi))
    if not np.isfinite(initial_radius) or initial_radius <= 0:
        raise ValueError("frame-zero core radius must be positive")

    ny, nx = images.shape[1:]
    yy, xx = np.indices((ny, nx))
    distance = np.hypot(yy - center_y, xx - center_x)
    angle = np.mod(np.arctan2(yy - center_y, xx - center_x), 2.0 * np.pi)
    sectors = np.floor(angle * n_angular_sectors / (2.0 * np.pi)).astype(int)
    sectors = np.minimum(sectors, n_angular_sectors - 1)
    valid = np.ones((ny, nx), dtype=bool)
    if margin:
        valid[:margin, :] = False
        valid[-margin:, :] = False
        valid[:, :margin] = False
        valid[:, -margin:] = False
    radial_edges = np.asarray(RADIAL_EDGES_R0, dtype=float)
    radial_bin = np.digitize(distance / initial_radius, radial_edges[1:-1], right=False)
    radial_bin[distance / initial_radius >= radial_edges[-1]] = radial_edges.size
    radial_counts = np.asarray(
        [np.count_nonzero(valid & (radial_bin == index)) for index in range(radial_edges.size - 1)],
        dtype=int,
    )
    outer = valid & (distance >= initial_radius) & (distance <= radial_edges[-1] * initial_radius)
    sector_counts = np.asarray(
        [np.count_nonzero(outer & (sectors == index)) for index in range(n_angular_sectors)],
        dtype=int,
    )

    threshold_results = [
        _one_threshold(
            images,
            center_yx=(center_y, center_x),
            initial_radius_px=initial_radius,
            valid=valid,
            distance=distance,
            angle_sector=sectors,
            radial_bin=radial_bin,
            radial_denominator=radial_counts,
            sector_denominator=sector_counts,
            radial_edges=radial_edges,
            margin=margin,
            window=window,
            k=float(threshold),
            minimum_component_area=int(minimum_component_area),
            minimum_sector_pixels=int(minimum_sector_pixels),
        )
        for threshold in thresholds
    ]

    features: dict[str, np.ndarray] = {}
    sensitivity: dict[str, np.ndarray] = {}
    n_finite: dict[str, np.ndarray] = {}
    for key in FEATURE_KEYS:
        features[key], sensitivity[key] = _aggregate_thresholds(
            [result["scalar"][key] for result in threshold_results]
        )
        n_finite[key] = np.sum(
            [np.isfinite(result["scalar"][key]) for result in threshold_results], axis=0
        ).astype(int)
    for key in ("radial_profile_fraction", "angular_occupancy_fraction", "sector_radius_q90_px"):
        features[key], sensitivity[key] = _aggregate_thresholds(
            [result[key] for result in threshold_results]
        )
    edge_clipped = np.any(
        np.stack([result["edge_clipped"] for result in threshold_results], axis=0), axis=0
    )
    core_touches_border = np.any(
        np.stack([result["core_touches_border"] for result in threshold_results], axis=0), axis=0
    )
    # The smallest core over the threshold perturbations must clear the limit.
    minimum_core_area = MIN_CORE_AREA_FRACTION_FRAME0 * float(np.count_nonzero(baseline_mask))
    smallest_core = np.min(
        [result["scalar"]["core_area_px2"] for result in threshold_results], axis=0
    )
    return {
        "version": SPATIAL_FEATURE_VERSION,
        "t_h": times,
        "features": features,
        "threshold_sensitivity_sd": sensitivity,
        "threshold_multipliers": thresholds.tolist(),
        "n_thresholds_finite": n_finite,
        "invasion_burden_denominator_ok": smallest_core >= minimum_core_area,
        "invasion_burden_minimum_core_area_px2": minimum_core_area,
        "frame_edge_clipped": edge_clipped,
        "core_touches_border": core_touches_border,
        "frame0_center_yx_px": [center_y, center_x],
        "initial_core_radius_px": initial_radius,
        "radial_bin_edges_r0": radial_edges.tolist(),
        "n_angular_sectors": int(n_angular_sectors),
        "coordinate_system": "fixed_frame0_core_centroid_and_radius",
        "interpretation": (
            "2-D bright-field morphology and texture distribution proxies; "
            "not cell count, cell density, single-cell migration, or 3-D geometry"
        ),
    }


def detect_single_change_point(
    t_h: np.ndarray,
    values: np.ndarray,
    *,
    min_segment: int = 4,
    bic_margin: float = 6.0,
) -> dict:
    """Find at most one supported slope change using a continuous hinge model.

    The breakpoint is selected by BIC over the observed prefix. A change is
    reported only when the BIC improvement exceeds bic_margin. It is a
    descriptive candidate, not proof of a biological state transition.
    """
    times = np.asarray(t_h, dtype=float)
    series = np.asarray(values, dtype=float)
    if (
        times.ndim != 1
        or series.shape != times.shape
        or times.size < 2
        or not np.all(np.isfinite(times))
        or not np.all(np.isfinite(series))
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("change-point inputs must be matching, finite, and strictly time-ordered")
    if (
        isinstance(min_segment, (bool, np.bool_))
        or not isinstance(min_segment, (int, np.integer))
        or min_segment < 2
    ):
        raise ValueError("min_segment must be an integer >= 2")
    if not np.isfinite(bic_margin) or bic_margin < 0:
        raise ValueError("bic_margin must be finite and non-negative")

    n = times.size
    null_design = np.column_stack([np.ones(n), times - times[0]])
    null_beta, *_ = np.linalg.lstsq(null_design, series, rcond=None)
    null_residual = series - null_design @ null_beta
    machine_eps = np.finfo(float).eps
    rss_floor = max(
        np.finfo(float).tiny,
        128.0 * machine_eps**2 * float(np.sum(series**2)),
    )
    null_rss = max(float(np.sum(null_residual**2)), rss_floor)
    if float(np.sum(null_residual**2)) <= rss_floor:
        return {
            "detected": False,
            "change_time_h": None,
            "slope_before": None,
            "slope_after": None,
            "candidate_change_time_h": None,
            "candidate_slope_before": None,
            "candidate_slope_after": None,
            "bic_improvement": 0.0,
            "bic_margin_required": float(bic_margin),
            "reason": "linear fit is numerically exact; no slope change is supported",
        }
    null_bic = n * np.log(null_rss / n) + 2 * np.log(n)

    if n < 2 * min_segment:
        return {
            "detected": False,
            "change_time_h": None,
            "slope_before": None,
            "slope_after": None,
            "bic_improvement": 0.0,
            "reason": f"at least {2 * min_segment} prefix observations are required",
        }

    best: dict | None = None
    for split in range(min_segment, n - min_segment + 1):
        hinge = np.maximum(0.0, times - times[split])
        design = np.column_stack([np.ones(n), times - times[0], hinge])
        beta, *_ = np.linalg.lstsq(design, series, rcond=None)
        residual = series - design @ beta
        rss = max(float(np.sum(residual**2)), rss_floor)
        # Three regression coefficients plus one searched breakpoint.
        bic = n * np.log(rss / n) + 4 * np.log(n)
        improvement = float(null_bic - bic)
        if best is None or improvement > best["bic_improvement"]:
            best = {
                "split_index": int(split),
                "change_time_h": float(times[split]),
                "slope_before": float(beta[1]),
                "slope_after": float(beta[1] + beta[2]),
                "bic_improvement": improvement,
            }

    assert best is not None
    detected = best["bic_improvement"] >= bic_margin
    return {
        "detected": bool(detected),
        "change_time_h": best["change_time_h"] if detected else None,
        "slope_before": best["slope_before"] if detected else None,
        "slope_after": best["slope_after"] if detected else None,
        "candidate_change_time_h": best["change_time_h"],
        "candidate_slope_before": best["slope_before"],
        "candidate_slope_after": best["slope_after"],
        "bic_improvement": best["bic_improvement"],
        "bic_margin_required": float(bic_margin),
        "reason": (
            "supported single slope-change candidate"
            if detected
            else "no supported slope change"
        ),
    }


def _directionality(weights: np.ndarray, sector_angles: np.ndarray) -> np.ndarray:
    """|sum w exp(i theta)| / sum w along the last axis, for non-negative weights."""
    vector = np.sum(weights * np.exp(1j * sector_angles), axis=-1)
    return np.clip(np.abs(vector) / np.sum(weights, axis=-1), 0.0, 1.0)


def directionality_permutation_p(
    velocity: np.ndarray,
    sector_angles: np.ndarray,
    *,
    n_permutations: int = DIRECTIONALITY_PERMUTATIONS,
    seed: int = 0,
) -> float:
    """Chance of an index at least this large if the sector velocities had no angular order.

    The measurable velocities are shuffled among the measurable sectors. Outward-only
    weighting gives pure noise a non-zero index, so the index alone is not evidence of
    a direction. Neighbouring sectors are treated as exchangeable; angular correlation
    of the texture front makes this test anti-conservative.
    """
    values = np.asarray(velocity, dtype=float)
    measurable = np.isfinite(values)
    weights = np.maximum(values[measurable], 0.0)
    if weights.size < 2 or np.sum(weights) <= 1e-12:
        return float("nan")
    angles = np.asarray(sector_angles, dtype=float)[measurable]
    observed = _directionality(weights, angles)
    rng = np.random.default_rng(seed)
    shuffled = rng.permuted(np.tile(weights, (int(n_permutations), 1)), axis=1)
    exceed = np.count_nonzero(_directionality(shuffled, angles) >= observed - 1e-12)
    return float((exceed + 1) / (int(n_permutations) + 1))


def summarize_spatial_dynamics(
    t_h: np.ndarray,
    features: Mapping[str, np.ndarray],
    *,
    origin_index: int | None = None,
    min_segment: int = 4,
    bic_margin: float = 6.0,
    edge_censored: np.ndarray | None = None,
) -> dict:
    """Compute apparent velocities, accelerations, and change points from a prefix only.

    ``edge_censored`` optionally marks frames whose field of view truncates the
    spheroid. An interval is flagged when either of its frames is marked; its values are
    kept, and the ``*_uncensored`` means leave it out.
    """
    times = np.asarray(t_h, dtype=float)
    if (
        times.ndim != 1
        or times.size < 2
        or not np.all(np.isfinite(times))
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("t_h must be a finite, strictly increasing vector of length >= 2")
    end = times.size - 1 if origin_index is None else origin_index
    if (
        isinstance(end, (bool, np.bool_))
        or not isinstance(end, (int, np.integer))
        or end < 1
        or end >= times.size
    ):
        raise ValueError("origin_index must select a prefix containing at least two observations")
    prefix_t = times[: end + 1]
    interval_censored: np.ndarray | None = None
    if edge_censored is not None:
        censored = np.asarray(edge_censored)
        if censored.shape != times.shape or censored.dtype != bool:
            raise ValueError("edge_censored must be a boolean vector matching t_h")
        interval_censored = censored[:end] | censored[1 : end + 1]
    result: dict[str, dict] = {}
    change_candidates = (
        "core_radius_px",
        "extent_radius90_px",
        "texture_positive_fraction",
        "dispersed_texture_fraction",
        "angular_occupancy_cv",
        "front_roughness_cv",
        "invasion_burden_ratio",
    )
    for name in change_candidates:
        if name not in features:
            continue
        values = np.asarray(features[name], dtype=float)
        if values.shape != times.shape:
            raise ValueError(f"feature {name!r} must match t_h")
        prefix_y = values[: end + 1]
        valid = np.isfinite(prefix_y)
        item: dict[str, object] = {
            "time_h": prefix_t.tolist(),
            "values": prefix_y.tolist(),
            "n_observations": int(valid.sum()),
            "velocity_time_h": [],
            "velocity_per_h": [],
            "acceleration_time_h": [],
            "acceleration_per_h2": [],
            "change_point": None,
        }
        if np.all(valid):
            dt = np.diff(prefix_t)
            velocity = np.diff(prefix_y) / dt
            velocity_time = 0.5 * (prefix_t[:-1] + prefix_t[1:])
            if velocity.size >= 2:
                acceleration = np.diff(velocity) / np.diff(velocity_time)
                acceleration_time = 0.5 * (velocity_time[:-1] + velocity_time[1:])
            else:
                acceleration = np.empty(0, dtype=float)
                acceleration_time = np.empty(0, dtype=float)
            item.update(
                {
                    "velocity_time_h": velocity_time.tolist(),
                    "velocity_per_h": velocity.tolist(),
                    "acceleration_time_h": acceleration_time.tolist(),
                    "acceleration_per_h2": acceleration.tolist(),
                }
            )
            if name in change_candidates:
                try:
                    item["change_point"] = detect_single_change_point(
                        prefix_t,
                        prefix_y,
                        min_segment=min_segment,
                        bic_margin=bic_margin,
                    )
                except ValueError as exc:
                    item["change_point"] = {"detected": False, "reason": str(exc)}
        else:
            item["change_point"] = {
                "detected": False,
                "reason": "feature contains unavailable sector measurements in this prefix",
            }
        result[name] = item

    area_growth: dict[str, object] = {
        "time_midpoint_h": [],
        "specific_area_growth_rate_per_h": [],
        "area_doubling_time_h": [],
        "definition": "d(log(projected connected-core area))/dt",
        "interpretation": (
            "2-D projected image-area growth; not cell-number doubling or a "
            "validated biological proliferation rate"
        ),
    }
    if "core_area_px2" in features:
        area = np.asarray(features["core_area_px2"], dtype=float)
        if area.shape != times.shape:
            raise ValueError("feature 'core_area_px2' must match t_h")
        prefix_area = area[: end + 1]
        valid_area = (
            np.isfinite(prefix_area[:-1])
            & np.isfinite(prefix_area[1:])
            & (prefix_area[:-1] > 0.0)
            & (prefix_area[1:] > 0.0)
        )
        dt_area = np.diff(prefix_t)
        area_rate = np.full(end, np.nan, dtype=float)
        area_rate[valid_area] = (
            np.log(prefix_area[1:][valid_area]) - np.log(prefix_area[:-1][valid_area])
        ) / dt_area[valid_area]
        doubling = np.full(end, np.nan, dtype=float)
        positive = np.isfinite(area_rate) & (area_rate > 0.0)
        doubling[positive] = np.log(2.0) / area_rate[positive]
        area_growth.update({
            "time_midpoint_h": (0.5 * (prefix_t[:-1] + prefix_t[1:])).tolist(),
            "specific_area_growth_rate_per_h": area_rate.tolist(),
            "area_doubling_time_h": doubling.tolist(),
            "interval_edge_censored": (
                None if interval_censored is None else interval_censored.tolist()
            ),
        })

    directional_front: dict[str, object] = {
        "time_midpoint_h": [],
        "sector_front_velocity_px_per_h": [],
        "directionality_index": [],
        "preferred_direction_deg": [],
        "directional_persistence_cosine": [],
        "mean_directionality_index": None,
        "mean_directional_persistence_cosine": None,
        "n_persistence_pairs": 0,
        "minimum_directionality_for_heading": 0.15,
        "minimum_valid_sectors": None,
        "n_valid_sectors": [],
        "n_outward_sectors": [],
        "directionality_status": [],
        "subpixel_motion": [],
        "directionality_permutation_p": [],
        "n_directionality_permutations": DIRECTIONALITY_PERMUTATIONS,
        "interval_edge_censored": None,
        "mean_directionality_index_uncensored": None,
        "interpretation": (
            "2-D apparent outer-annulus texture-front motion by image sector; "
            "not individual-cell migration direction or speed. Only outward velocities are "
            "weighted, so noise alone gives a non-zero index: read it with its permutation "
            "p-value and flags"
        ),
    }
    if "sector_radius_q90_px" in features:
        radii = np.asarray(features["sector_radius_q90_px"], dtype=float)
        if radii.ndim != 2 or radii.shape[0] != times.size or radii.shape[1] < 4:
            raise ValueError("feature 'sector_radius_q90_px' must have shape (time, sectors>=4)")
        prefix_radii = radii[: end + 1]
        dt_direction = np.diff(prefix_t)[:, None]
        valid_pairs = np.isfinite(prefix_radii[:-1]) & np.isfinite(prefix_radii[1:])
        velocity = np.full((end, radii.shape[1]), np.nan, dtype=float)
        expanded_dt = np.broadcast_to(dt_direction, valid_pairs.shape)
        velocity[valid_pairs] = (
            (prefix_radii[1:] - prefix_radii[:-1])[valid_pairs] / expanded_dt[valid_pairs]
        )
        positive_velocity = np.where(np.isfinite(velocity) & (velocity > 0.0), velocity, 0.0)
        n_sectors = radii.shape[1]
        sector_angles = 2.0 * np.pi * (np.arange(n_sectors, dtype=float) + 0.5) / n_sectors
        directionality = np.full(end, np.nan, dtype=float)
        preferred = np.full(end, np.nan, dtype=float)
        permutation_p = np.full(end, np.nan, dtype=float)
        n_valid = np.count_nonzero(valid_pairs, axis=1)
        minimum_valid_sectors = max(4, int(np.ceil(MIN_VALID_SECTOR_FRACTION * n_sectors)))
        status: list[str] = []
        for interval in range(end):
            weights = positive_velocity[interval]
            total = float(np.sum(weights))
            if n_valid[interval] < minimum_valid_sectors:
                status.append("insufficient_valid_sectors")
                continue
            if total <= 1e-12:
                status.append("no_outward_motion")
                continue
            status.append("ok")
            vector = np.sum(weights * np.exp(1j * sector_angles))
            directionality[interval] = float(np.clip(abs(vector) / total, 0.0, 1.0))
            permutation_p[interval] = directionality_permutation_p(
                velocity[interval], sector_angles
            )
            if directionality[interval] >= 0.15:
                preferred[interval] = float(np.mod(np.angle(vector), 2.0 * np.pi) * 180.0 / np.pi)

        persistence = np.full(max(end - 1, 0), np.nan, dtype=float)
        for interval in range(1, end):
            if np.isfinite(preferred[interval - 1]) and np.isfinite(preferred[interval]):
                delta = np.deg2rad(preferred[interval] - preferred[interval - 1])
                persistence[interval - 1] = float(np.cos(delta))
        finite_directionality = directionality[np.isfinite(directionality)]
        finite_persistence = persistence[np.isfinite(persistence)]
        # Radii are read from a pixel grid: motion below one pixel is not resolved. The flag
        # covers the measured sectors and is undefined (None) when too few were measured.
        displacement = np.where(np.isfinite(velocity), np.abs(velocity) * dt_direction, 0.0)
        subpixel = [
            bool(row.max() < 1.0) if count >= minimum_valid_sectors else None
            for row, count in zip(displacement, n_valid, strict=True)
        ]
        uncensored = directionality[
            np.isfinite(directionality)
            & (True if interval_censored is None else ~interval_censored)
        ]
        directional_front.update({
            "time_midpoint_h": (0.5 * (prefix_t[:-1] + prefix_t[1:])).tolist(),
            "sector_front_velocity_px_per_h": velocity.tolist(),
            "directionality_index": directionality.tolist(),
            "preferred_direction_deg": preferred.tolist(),
            "directional_persistence_cosine": persistence.tolist(),
            "mean_directionality_index": (
                float(np.mean(finite_directionality)) if finite_directionality.size else None
            ),
            "mean_directional_persistence_cosine": (
                float(np.mean(finite_persistence)) if finite_persistence.size else None
            ),
            "n_persistence_pairs": int(finite_persistence.size),
            "minimum_valid_sectors": minimum_valid_sectors,
            "n_valid_sectors": n_valid.tolist(),
            "n_outward_sectors": np.count_nonzero(positive_velocity, axis=1).tolist(),
            "directionality_status": status,
            "subpixel_motion": subpixel,
            "directionality_permutation_p": permutation_p.tolist(),
            "interval_edge_censored": (
                None if interval_censored is None else interval_censored.tolist()
            ),
            "mean_directionality_index_uncensored": (
                float(np.mean(uncensored))
                if interval_censored is not None and uncensored.size else None
            ),
        })

    return {
        "origin_index": int(end),
        "origin_time_h": float(prefix_t[-1]),
        "n_revealed_frames": int(prefix_t.size),
        "temporal_scope": "revealed_prefix_only",
        "minimum_segment_frames": int(min_segment),
        "bic_improvement_required": float(bic_margin),
        "series": result,
        "area_growth": area_growth,
        "directional_front": directional_front,
        "interpretation": (
            "finite-difference apparent image-phenotype rates; area doubling refers to "
            "projected image area; directional outputs describe the image front, not "
            "single-cell motion; detected slope changes are descriptive candidates"
        ),
    }
