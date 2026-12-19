"""Nested LOO benchmark for the image-texture occupancy proxy."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from digital_twin.data import spheroids as sp
from digital_twin.texture_occupancy import (
    TEXTURE_FORECAST_METHODS,
    forecast_texture_occupancy,
    measure_texture_occupancy,
    select_texture_forecast_method,
)

ROOT = Path(__file__).resolve().parents[1]


def run_evaluation(config_path: Path, out_dir: Path) -> dict:
    config = yaml.safe_load(config_path.read_text())
    data_root = ROOT / config["protocol"]["raw_data_root"]
    image_cfg = config["image_observation"]
    origins = tuple(int(value) for value in config["evaluation"]["origins_frames"])
    offsets = tuple(float(value) for value in image_cfg["k_perturbations"])

    cohort = {}
    audit = []
    for condition in sp.CONDITIONS:
        for spheroid in sp.list_spheroids(data_root, condition):
            series = sp.load_series(data_root, condition, spheroid)
            _, qc = sp.extract_frame_observations(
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
                }
            )
            if not qc.usable_for_twin:
                continue
            texture = measure_texture_occupancy(
                series.frames,
                margin=int(image_cfg["edge_margin_px"]),
                window=int(image_cfg["texture_window"]),
                k=float(image_cfg["texture_k"]),
                k_offsets=offsets,
            )
            cohort[(condition, spheroid)] = {
                "condition": condition,
                "spheroid": spheroid,
                "t_h": series.t_h,
                "texture_occupancy": texture["fraction"],
                "threshold_sensitivity_sd": texture["threshold_sensitivity_sd"],
            }

    rows = []
    selections = []
    for (condition, spheroid), target in sorted(cohort.items()):
        training = [
            item
            for key, item in sorted(cohort.items())
            if key[0] == condition and key != (condition, spheroid)
        ]
        if len(training) < 3:
            raise RuntimeError(
                f"Nested texture selection needs >=3 same-condition training spheroids; "
                f"found {len(training)} for {condition}/{spheroid}."
            )
        selection = select_texture_forecast_method(training, origins)
        selections.append(
            {
                "condition": condition,
                "outer_held_out_spheroid": spheroid,
                "inner_training_spheroids": [item["spheroid"] for item in training],
                **selection,
            }
        )
        times = np.asarray(target["t_h"], dtype=float)
        occupancy = np.asarray(target["texture_occupancy"], dtype=float)
        for origin in origins:
            if origin < 1 or origin >= times.size - 1:
                continue
            observed_t = times[: origin + 1]
            observed_p = occupancy[: origin + 1]
            future_t = times[origin + 1 :]
            truth = occupancy[origin + 1 :]
            for method in TEXTURE_FORECAST_METHODS:
                prediction = forecast_texture_occupancy(
                    training, observed_t, observed_p, future_t, method=method
                )
                rows.append(
                    {
                        "condition": condition,
                        "spheroid": spheroid,
                        "origin_frame": int(origin),
                        "method": method,
                        "selected_by_inner_cv": method == selection["selected_method"],
                        "rmse": float(np.sqrt(np.mean(np.square(prediction - truth)))),
                        "n_future_frames": int(truth.size),
                        "observed_occupancy_at_origin": float(observed_p[-1]),
                    }
                )

    grouped = defaultdict(list)
    by_condition = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["method"]].append(row)
        by_condition[row["condition"]][row["method"]].append(row)

    metrics = {}
    for method, method_rows in grouped.items():
        by_spheroid = defaultdict(list)
        for row in method_rows:
            by_spheroid[(row["condition"], row["spheroid"])].append(row["rmse"])
        per_spheroid = {
            f"{condition}/{spheroid}": float(np.mean(values))
            for (condition, spheroid), values in sorted(by_spheroid.items())
        }
        metrics[method] = {
            "n_held_out_spheroids": len(per_spheroid),
            "mean_per_spheroid_origin_rmse": float(np.mean(list(per_spheroid.values()))),
            "pooled_origin_rmse": float(
                np.sqrt(np.mean([row["rmse"] ** 2 for row in method_rows]))
            ),
            "per_spheroid_mean_origin_rmse": per_spheroid,
        }

    condition_metrics = {}
    for condition, methods in by_condition.items():
        condition_metrics[condition] = {
            method: float(np.mean([row["rmse"] for row in method_rows]))
            for method, method_rows in methods.items()
        }

    selected_counts = defaultdict(int)
    for selection in selections:
        selected_counts[selection["selected_method"]] += 1

    report = {
        "phase": 14,
        "dataset": "MV3 bright-field spheroids in 2.4 mg/mL collagen",
        "source_doi": "10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c",
        "observable": "texture-positive pixel fraction within the valid image interior",
        "observable_interpretation": (
            "2-D image-texture occupancy proxy; not cell count, cell density, "
            "or a calibrated volume fraction"
        ),
        "threshold_sensitivity": (
            "standard deviation across registered threshold perturbations; "
            "sensitivity diagnostic, not statistical uncertainty"
        ),
        "validation": {
            "outer_split": "leave_one_spheroid_out_within_condition",
            "model_selection": "inner_leave_one_spheroid_out_training_only",
            "target_future_access": "scoring_only",
            "registered_origins_frames": list(origins),
            "n_usable_spheroids": len(cohort),
            "n_audited_spheroids": len(audit),
            "selected_method_counts": dict(selected_counts),
        },
        "metrics": metrics,
        "mean_rmse_by_condition": condition_metrics,
        "qc_audit": audit,
        "selection_records": selections,
        "forecast_rows": rows,
        "promotion": {
            "promoted": False,
            "reason": (
                "Exploratory secondary observable only. A 15-spheroid image-texture "
                "cohort does not establish cell density or prospective calibration."
            ),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "texture_occupancy_real_evaluation.json").write_text(
        json.dumps(report, indent=2)
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase13_final_twin.yaml")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports/experiments/phase14")
    args = parser.parse_args()
    report = run_evaluation(args.config, args.out_dir)
    print(json.dumps(report["metrics"], indent=2))
    print("Selected methods:", report["validation"]["selected_method_counts"])


if __name__ == "__main__":
    main()
