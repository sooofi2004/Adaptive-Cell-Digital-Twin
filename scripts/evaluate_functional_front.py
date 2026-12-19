"""Nested evaluation of a condition-aware functional spheroid forecast.

Outer leave-one-spheroid-out validation compares a same-condition functional
trajectory-delta forecast with the preregistered decelerating-front baseline.
The target contributes only its chronological observation prefix at each
forecast origin. Its future frames are used exclusively for scoring.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from digital_twin.functional_front import (
    functional_population_delta_forecast,
    functional_scenario_envelope,
    functional_support_diagnostics,
    select_functional_front_blend_weight,
)
from digital_twin.spheroid_twin import anchored_forecast, fit_curve

ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_mean_ci(values: np.ndarray, *, n_boot: int, seed: int) -> list[float]:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("bootstrap requires a non-empty vector")
    if arr.size == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(n_boot, arr.size))
    return [float(x) for x in np.quantile(arr[indices].mean(axis=1), [0.025, 0.975])]


def _per_spheroid_rmse(rows: list[dict], method: str) -> dict[str, float]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row["method"] == method:
            grouped[(row["condition"], row["spheroid"])].append(row)
    if not grouped:
        raise ValueError(f"no evaluation rows for {method}")
    return {
        f"{condition}/{spheroid}": float(
            np.sqrt(np.mean([item["sq_err_rho"] for item in values]))
        )
        for (condition, spheroid), values in grouped.items()
    }


def _method_metrics(rows: list[dict], method: str, *, n_boot: int, seed: int) -> dict:
    selected = [row for row in rows if row["method"] == method]
    per_spheroid = _per_spheroid_rmse(rows, method)
    values = np.asarray(list(per_spheroid.values()), dtype=float)
    short = [row["sq_err_rho"] for row in selected if row["horizon_bucket"] == "short"]
    long = [row["sq_err_rho"] for row in selected if row["horizon_bucket"] == "long"]
    return {
        "n_spheroids": int(values.size),
        "spheroid_mean_rmse_rho": float(values.mean()),
        "spheroid_rmse_ci95": _bootstrap_mean_ci(values, n_boot=n_boot, seed=seed),
        "pooled_rmse_rho": float(np.sqrt(np.mean([row["sq_err_rho"] for row in selected]))),
        "short_rmse_rho": float(np.sqrt(np.mean(short))) if short else None,
        "long_rmse_rho": float(np.sqrt(np.mean(long))) if long else None,
        "per_spheroid_rmse": per_spheroid,
    }


def _paired_delta_ci(candidate: dict, baseline: dict, *, n_boot: int, seed: int) -> list[float]:
    candidate_values = candidate["per_spheroid_rmse"]
    baseline_values = baseline["per_spheroid_rmse"]
    keys = sorted(set(candidate_values) & set(baseline_values))
    if not keys:
        raise ValueError("candidate and baseline have no matched held-out spheroids")
    differences = np.asarray(
        [candidate_values[key] - baseline_values[key] for key in keys], dtype=float
    )
    return _bootstrap_mean_ci(differences, n_boot=n_boot, seed=seed)


def run_real_evaluation(cfg: dict, out_dir: Path) -> dict:
    """Run nested functional forecast evaluation on checksum-verified raw MV3 images."""
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.evaluate_cancer_spheroid_twin import _load_real_series_and_qc

    usable, qc, source = _load_real_series_and_qc(cfg)
    if source != "raw_images_verified_mv3_2.4mg_ml":
        raise RuntimeError(
            "Functional-front evaluation requires verified raw MV3 images; "
            f"loader returned {source!r}."
        )

    origins = tuple(int(value) for value in cfg["evaluation"]["origins_frames"])
    short_horizons = set(int(value) for value in cfg["evaluation"]["horizons_h"]["short"])
    long_horizons = set(int(value) for value in cfg["evaluation"]["horizons_h"]["long"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    seed = int(cfg["protocol"]["seeds"][0])
    functional_weights = tuple(
        float(value)
        for value in cfg.get("functional_front", {}).get(
            "functional_weights", [0.0, 0.25, 0.5, 0.75, 1.0]
        )
    )

    methods = (
        "persistence",
        "repo_constant",
        "repo_diffusive",
        "repo_decelerating",
        "functional_population_delta",
        "nested_functional_blend",
    )
    rows: list[dict] = []
    selections: list[dict] = []

    for condition, spheroid in sorted(usable):
        target = usable[(condition, spheroid)]
        t = np.asarray(target["t_h"], dtype=float)
        radius = np.asarray(target["r_core_px"], dtype=float)
        rho = radius / float(radius[0])

        # Critical leakage boundary: only other quality-controlled spheroids
        # of the same condition enter the outer training collection.
        training = [
            usable[key]
            for key in sorted(usable)
            if key != (condition, spheroid) and key[0] == condition
        ]
        if len(training) < 3:
            raise RuntimeError(
                f"Nested functional selection needs at least three same-condition "
                f"training spheroids; found {len(training)} for {condition}/{spheroid}."
            )

        selection = select_functional_front_blend_weight(
            training,
            origins,
            functional_weights=functional_weights,
        )
        selections.append(
            {
                "condition": condition,
                "outer_held_out_spheroid": spheroid,
                "inner_training_spheroids": [str(item["spheroid"]) for item in training],
                **selection,
            }
        )
        selected_weight = float(selection["selected_functional_weight"])

        fitted = {
            model: np.stack(
                [
                    fit_curve(
                        np.asarray(item["r_core_px"], dtype=float),
                        np.asarray(item["t_h"], dtype=float),
                        model=model,
                    )
                    for item in training
                ]
            )
            for model in ("constant", "diffusive", "decelerating")
        }
        population_means = {model: values.mean(axis=0) for model, values in fitted.items()}

        for origin in origins:
            k = int(origin)
            if k < 0 or k >= t.size - 1:
                continue
            observed_t = t[: k + 1]
            observed_r = radius[: k + 1]
            future_t = t[k + 1 :]
            future_hours = np.asarray(future_t - t[k], dtype=int)
            truth = rho[k + 1 :]

            functional_prediction = functional_population_delta_forecast(
                training, observed_t, observed_r, future_t
            )
            baseline_predictions = {
                f"repo_{model}": (
                    anchored_forecast(
                        float(radius[k]),
                        float(t[k]),
                        population_means[model],
                        future_t,
                        model=model,
                    )[0]
                    / float(radius[0])
                )
                for model in ("constant", "diffusive", "decelerating")
            }
            support = functional_support_diagnostics(
                training, observed_t, observed_r
            )
            scenario_envelope = functional_scenario_envelope(
                training, observed_t, observed_r, future_t,
                baseline_predictions["repo_decelerating"],
            )
            effective_weight = (
                selected_weight * support["functional_reliability"]
            )
            nested_blend = (
                effective_weight * functional_prediction
                + (1.0 - effective_weight)
                * baseline_predictions["repo_decelerating"]
            )
            predictions = {
                "persistence": np.full(truth.size, rho[k]),
                **baseline_predictions,
                "functional_population_delta": functional_prediction,
                "nested_functional_blend": nested_blend,
            }
            if any(np.asarray(value).shape != truth.shape for value in predictions.values()):
                raise RuntimeError("prediction and held-out truth dimensions differ")

            for index, horizon in enumerate(future_hours):
                if int(horizon) in short_horizons:
                    bucket = "short"
                elif int(horizon) in long_horizons:
                    bucket = "long"
                else:
                    bucket = "extended"
                for method, prediction in predictions.items():
                    error = float(prediction[index] - truth[index])
                    rows.append(
                        {
                            "condition": condition,
                            "spheroid": spheroid,
                            "origin_frame": k,
                            "horizon_h": int(horizon),
                            "horizon_bucket": bucket,
                            "method": method,
                            "prediction_rho": float(prediction[index]),
                            "truth_rho": float(truth[index]),
                            "error_rho": error,
                            "abs_err_rho": abs(error),
                            "sq_err_rho": error**2,
                            "selected_functional_weight": selected_weight,
                            "effective_functional_weight": effective_weight,
                            "functional_reliability": support["functional_reliability"],
                            "functional_support_ratio": support["functional_support_ratio"],
                            "nearest_prefix_distance": support["nearest_prefix_distance"],
                            "training_loo_distance_threshold": support[
                                "training_loo_distance_threshold"
                            ],
                            "scenario_lower_rho": float(
                                scenario_envelope["scenario_lower"][index]
                            ),
                            "scenario_upper_rho": float(
                                scenario_envelope["scenario_upper"][index]
                            ),
                            "functional_baseline_abs_gap_rho": float(
                                scenario_envelope["absolute_model_disagreement"][index]
                            ),
                        }
                    )

    metrics = {
        method: _method_metrics(rows, method, n_boot=n_boot, seed=seed)
        for method in methods
    }
    # The comparator is fixed before seeing the outer results: the best
    # established Track B model, repo_decelerating. Do not select a comparator
    # after seeing the new candidate's outer-test scores.
    baseline = metrics["repo_decelerating"]
    candidate = metrics["nested_functional_blend"]
    delta_ci = _paired_delta_ci(candidate, baseline, n_boot=n_boot, seed=seed)
    promoted = bool(
        candidate["spheroid_mean_rmse_rho"] < baseline["spheroid_mean_rmse_rho"]
        and delta_ci[1] < 0.0
    )

    by_condition: dict[str, dict[str, float]] = {}
    for condition in sorted({key[0] for key in usable}):
        by_condition[condition] = {}
        for method in methods:
            subset = [
                row for row in rows
                if row["condition"] == condition and row["method"] == method
            ]
            by_condition[condition][method] = float(
                np.sqrt(np.mean([row["sq_err_rho"] for row in subset]))
            )

    weight_counts: dict[str, int] = defaultdict(int)
    for selection in selections:
        weight_counts[str(selection["selected_functional_weight"])] += 1

    # This is a descriptive scenario range, not a calibrated predictive interval.
    envelope_rows = [row for row in rows if row["method"] == "nested_functional_blend"]
    envelope_covered = [
        row["scenario_lower_rho"] <= row["truth_rho"] <= row["scenario_upper_rho"]
        for row in envelope_rows
    ]
    envelope_by_spheroid: dict[str, list[bool]] = defaultdict(list)
    for row, covered in zip(envelope_rows, envelope_covered, strict=True):
        key = "{}/{}".format(row["condition"], row["spheroid"])
        envelope_by_spheroid[key].append(bool(covered))
    scenario_envelope_metrics = {
        "definition": (
            "min/max of same-condition training trajectories plus "
            "the decelerating baseline"
        ),
        "n_outer_forecast_points": len(envelope_rows),
        "descriptive_point_coverage": (
            float(np.mean(envelope_covered)) if envelope_covered else None
        ),
        "descriptive_coverage_by_spheroid": {
            key: float(np.mean(values)) for key, values in sorted(envelope_by_spheroid.items())
        },
        "mean_width_rho": float(np.mean([
            row["scenario_upper_rho"] - row["scenario_lower_rho"] for row in envelope_rows
        ])) if envelope_rows else None,
        "max_functional_vs_baseline_gap_rho": max(
            (row["functional_baseline_abs_gap_rho"] for row in envelope_rows), default=0.0
        ),
        "calibration_status": "not_calibrated_descriptive_scenario_envelope_only",
    }

    output = {
        "data_source": source,
        "n_audited_series": len(qc),
        "n_usable_spheroids": len(usable),
        "n_excluded_series": len(qc) - len(usable),
        "origins_frames": list(origins),
        "methods": metrics,
        "by_condition_rmse": by_condition,
        "scenario_envelope_outer_loo_diagnostics": scenario_envelope_metrics,
        "nested_inner_selection": {
            "scope": "outer-training-only nested leave-one-spheroid-out",
            "functional_weights": list(functional_weights),
            "selected_functional_weight_counts": dict(weight_counts),
            "per_outer_fold": selections,
        },
        "decision": {
            "pre_registered_baseline": "repo_decelerating",
            "baseline_rmse": baseline["spheroid_mean_rmse_rho"],
            "candidate_rmse": candidate["spheroid_mean_rmse_rho"],
            "paired_delta_ci95": delta_ci,
            "candidate_improves_point_estimate": bool(
                candidate["spheroid_mean_rmse_rho"] < baseline["spheroid_mean_rmse_rho"]
            ),
            "candidate_improvement_supported_by_paired_bootstrap": promoted,
            "promoted": promoted,
            "default_forecast_engine": (
                "nested_functional_blend" if promoted else "repo_decelerating"
            ),
        },
        "limitations": [
            "The sample contains only five usable spheroids per condition.",
            "The model uses normalized image-derived radii; pixel calibration is unavailable.",
            "The member/model-disagreement envelope is descriptive only, "
            "not a calibrated predictive interval.",
            "Prefix OOD similarity cannot foresee an unseen future regime change.",
            "Treatment comparisons are observational and cannot establish causal effects.",
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "functional_real_evaluation.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    (out_dir / "functional_inner_cv_selection.json").write_text(
        json.dumps(selections, indent=2) + "\n"
    )
    with (out_dir / "functional_real_evaluation_rows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        json.dumps(
            {
                "methods": {
                    name: {
                        "spheroid_mean_rmse_rho": value["spheroid_mean_rmse_rho"],
                        "short_rmse_rho": value["short_rmse_rho"],
                        "long_rmse_rho": value["long_rmse_rho"],
                    }
                    for name, value in metrics.items()
                },
                "decision": output["decision"],
                "by_condition_rmse": by_condition,
                "selected_functional_weight_counts": dict(weight_counts),
            },
            indent=2,
        )
    )
    return output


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
        default=ROOT / "reports/experiments/phase13",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    run_real_evaluation(cfg, args.out_dir)


if __name__ == "__main__":
    main()
