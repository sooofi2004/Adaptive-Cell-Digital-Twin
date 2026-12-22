"""Raw-image audit of spatial phenotypes and prefix-only temporal dynamics.

This script is descriptive: it does not fit a predictive model or claim a
forecast improvement. The registered forecast origin summaries are computed
from the target prefix only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from digital_twin.data import spheroids as sp
from digital_twin.spatial_phenotype import (
    SPATIAL_FEATURE_VERSION,
    measure_spatial_phenotypes,
    summarize_spatial_dynamics,
)

ROOT = Path(__file__).resolve().parents[1]
FRAME_FLAGS = ("frame_edge_clipped", "core_touches_border", "invasion_burden_denominator_ok")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def run_evaluation(config_path: Path, out_dir: Path) -> dict:
    config = yaml.safe_load(config_path.read_text())
    data_root = ROOT / config["protocol"]["raw_data_root"]
    image_cfg = config["image_observation"]
    origins = tuple(int(value) for value in config["evaluation"]["origins_frames"])
    offsets = tuple(float(value) for value in image_cfg["k_perturbations"])

    cohort: list[dict] = []
    audit: list[dict] = []
    for condition in sp.CONDITIONS:
        for spheroid in sp.list_spheroids(data_root, condition):
            series = sp.load_series(data_root, condition, spheroid)
            observations, qc = sp.extract_frame_observations(
                series.frames,
                series.t_h,
                window=int(image_cfg["texture_window"]),
                k=float(image_cfg["texture_k"]),
                margin=int(image_cfg["edge_margin_px"]),
                k_perturbations=offsets,
                min_sigma_px=float(image_cfg["min_sigma_px"]),
                series=series,
            )
            audit.append(
                {
                    "condition": condition,
                    "spheroid": spheroid,
                    "qc_category": qc.category,
                    "usable_for_twin": qc.usable_for_twin,
                    "qc_reason": qc.reason,
                    "n_frames": len(observations),
                    "edge_clipped_frames": qc.edge_clipped_frames,
                }
            )
            if not qc.usable_for_twin:
                continue

            spatial = measure_spatial_phenotypes(
                series.frames,
                series.t_h,
                margin=int(image_cfg["edge_margin_px"]),
                window=int(image_cfg["texture_window"]),
                k=float(image_cfg["texture_k"]),
                k_offsets=offsets,
                n_angular_sectors=12,
            )
            feature_rows = []
            for frame_index, time_h in enumerate(series.t_h):
                feature_rows.append(
                    {
                        "frame_index": frame_index,
                        "t_h": float(time_h),
                        **{
                            name: float(values[frame_index])
                            for name, values in spatial["features"].items()
                            if np.asarray(values).ndim == 1
                        },
                        **{
                            name: bool(spatial[name][frame_index])
                            for name in FRAME_FLAGS
                        },
                    }
                )

            prefix_dynamics = {}
            for origin in origins:
                if origin < 1 or origin >= len(series.t_h):
                    continue
                prefix_dynamics[str(origin)] = summarize_spatial_dynamics(
                    series.t_h,
                    spatial["features"],
                    origin_index=origin,
                    edge_censored=spatial["frame_edge_clipped"],
                )

            cohort.append(
                {
                    "condition": condition,
                    "spheroid": spheroid,
                    "n_frames": len(series.t_h),
                    "t_h": series.t_h.tolist(),
                    "frame0_center_yx_px": spatial["frame0_center_yx_px"],
                    "initial_core_radius_px": spatial["initial_core_radius_px"],
                    "radial_bin_edges_r0": spatial["radial_bin_edges_r0"],
                    "n_angular_sectors": spatial["n_angular_sectors"],
                    "features": {
                        key: value.tolist()
                        for key, value in spatial["features"].items()
                    },
                    "threshold_sensitivity_sd": {
                        key: value.tolist()
                        for key, value in spatial["threshold_sensitivity_sd"].items()
                    },
                    "per_frame": feature_rows,
                    "prefix_dynamics_by_origin_frame": prefix_dynamics,
                    **{name: spatial[name].tolist() for name in FRAME_FLAGS},
                    "invasion_burden_minimum_core_area_px2": spatial[
                        "invasion_burden_minimum_core_area_px2"
                    ],
                    "n_thresholds_finite": {
                        key: value.tolist()
                        for key, value in spatial["n_thresholds_finite"].items()
                    },
                    "interpretation": spatial["interpretation"],
                }
            )

    scalar_names = (
        "core_circularity",
        "core_solidity",
        "core_aspect_ratio",
        "core_eccentricity",
        "texture_positive_fraction",
        "dispersed_texture_fraction",
        "angular_occupancy_cv",
        "front_roughness_cv",
    )
    descriptive = {}
    for name in scalar_names + ("invasion_burden_ratio", "dispersed_texture_area_px2"):
        all_values = []
        uncensored_values = []
        censored_count = 0
        for item in cohort:
            value = float(np.asarray(item["features"][name], dtype=float)[-1])
            if not np.isfinite(value):
                continue
            all_values.append(value)
            if bool(item["frame_edge_clipped"][-1]):
                censored_count += 1
            else:
                uncensored_values.append(value)
        descriptive[name] = {
            "n_uncensored_last_frame": len(uncensored_values),
            "n_edge_censored_last_frame": censored_count,
            "median_last_frame": (
                float(np.median(uncensored_values)) if uncensored_values else None
            ),
            "range_last_frame": (
                [float(np.min(uncensored_values)), float(np.max(uncensored_values))]
                if uncensored_values else None
            ),
            "median_last_frame_all_usable_sensitivity": (
                float(np.median(all_values)) if all_values else None
            ),
            "range_last_frame_all_usable_sensitivity": (
                [float(np.min(all_values)), float(np.max(all_values))]
                if all_values else None
            ),
        }

    report = {
        "phase": 16,
        "feature_version": SPATIAL_FEATURE_VERSION,
        "dataset": "MV3 bright-field spheroids in 2.4 mg/mL collagen",
        "source_doi": "10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c",
        "measurement_scope": (
            "2-D image morphology and texture distribution; invasion_burden_ratio is "
            "dispersed texture pixel area divided by connected-core pixel area, not cell "
            "count, cell density, single-cell tracking, or 3-D morphology"
        ),
        "coordinate_system": (
            "centre and scale estimated from each spheroid frame zero, then held fixed"
        ),
        "temporal_method": {
            "velocity": "finite differences on adjacent revealed frames",
            "acceleration": "finite differences of interval-average velocity",
            "regime_detection": (
                "one continuous hinge / slope-change candidate selected by BIC from the "
                "revealed prefix; requires BIC improvement >= 6 and four observations "
                "on either side"
            ),
            "future_frame_access": "forbidden; each origin uses prefix t <= origin only",
            "interpretation": (
                "apparent image-phenotype dynamics; a detected slope change is descriptive, "
                "not proof of a biological state transition"
            ),
        },
        "validation": {
            "n_audited_spheroids": len(audit),
            "n_usable_spheroids": len(cohort),
            "registered_origin_frames": list(origins),
            "origin_access": "prefix_only",
            "model_fitting": "none; descriptive feature extraction only",
            "promotion": False,
        },
        "descriptive_summary_policy": (
            "Primary last-frame medians/ranges exclude edge-censored frames; all-usable "
            "values are retained as a sensitivity summary. Edge status is image-QC, not "
            "proof of biological absence or presence."
        ),
        "descriptive_last_frame_summary": descriptive,
        "frame_flag_counts": {
            name: int(sum(np.count_nonzero(item[name]) for item in cohort))
            for name in FRAME_FLAGS
        }
        | {"n_frames": int(sum(item["n_frames"] for item in cohort))},
        "qc_audit": audit,
        "spheroids": cohort,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spatial_phenotypes_real_evaluation.json").write_text(
        json.dumps(_json_safe(report), indent=2, allow_nan=False)
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/phase13_final_twin.yaml",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "reports/experiments/phase16",
    )
    args = parser.parse_args()
    report = run_evaluation(args.config, args.out_dir)
    print(
        f"Phase 16 spatial audit: {report['validation']['n_usable_spheroids']}/"
        f"{report['validation']['n_audited_spheroids']} usable spheroids; "
        f"wrote {args.out_dir / 'spatial_phenotypes_real_evaluation.json'}"
    )


if __name__ == "__main__":
    main()
