"""Evaluate the adaptive decelerating Track B twin on synthetic and raw MV3 data.

The real-data comparison is leave-one-spheroid-out and chronologically replayed.
Every held-out prediction uses same-condition training spheroids only. The new
sequential estimator is compared with the existing constant, diffusive and
decelerating population-front baselines on identical origins and horizons.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from digital_twin.adaptive_front import (
    AdaptiveDeceleratingTwin,
    decelerating_radius,
)
from digital_twin.adaptive_front_selection import select_adaptive_front_hyperparameters
from digital_twin.spheroid_twin import anchored_forecast, fit_curve

ROOT = Path(__file__).resolve().parents[1]


def _prior_from_training(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate a small-sample population prior with diagonal shrinkage and SD floors."""
    values = np.asarray(phi, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] < 2:
        raise ValueError("at least two finite two-parameter training fits are required")
    if not np.all(np.isfinite(values)):
        raise ValueError("training parameter fits must be finite")
    mean = values.mean(axis=0)
    empirical = np.cov(values, rowvar=False, ddof=1)
    diagonal = np.diag(np.maximum(np.diag(empirical), np.array([0.20, 0.35]) ** 2))
    covariance = 0.5 * empirical + 0.5 * diagonal
    covariance += np.diag(np.maximum(np.array([0.20, 0.35]) ** 2 - np.diag(covariance), 0.0))
    sd = np.sqrt(np.diag(covariance))
    return mean, sd, covariance


def _cluster_rmse(rows: list[dict], method: str) -> dict:
    by_spheroid: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row["method"] == method:
            by_spheroid[(row["condition"], row["spheroid"])].append(row)
    if not by_spheroid:
        raise ValueError(f"no evaluation rows for {method}")
    per_spheroid = {
        f"{condition}/{spheroid}": float(
            np.sqrt(np.mean([item["sq_err_rho"] for item in values]))
        )
        for (condition, spheroid), values in by_spheroid.items()
    }
    values = np.asarray(list(per_spheroid.values()), dtype=float)
    return {
        "spheroid_mean_rmse_rho": float(values.mean()),
        "spheroid_rmse_sd_rho": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "pooled_rmse_rho": float(
            np.sqrt(np.mean([row["sq_err_rho"] for row in rows if row["method"] == method]))
        ),
        "per_spheroid_rmse": per_spheroid,
    }


def _bootstrap_mean_ci(values: np.ndarray, *, n_boot: int, seed: int) -> list[float]:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("bootstrap requires a non-empty vector")
    if arr.size == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[indices].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def _paired_delta_ci(
    candidate: dict, baseline: dict, *, n_boot: int, seed: int
) -> list[float]:
    keys = sorted(set(candidate["per_spheroid_rmse"]) & set(baseline["per_spheroid_rmse"]))
    delta = np.asarray(
        [
            candidate["per_spheroid_rmse"][key] - baseline["per_spheroid_rmse"][key]
            for key in keys
        ],
        dtype=float,
    )
    return _bootstrap_mean_ci(delta, n_boot=n_boot, seed=seed)


def run_synthetic_recovery(cfg: dict, out_dir: Path) -> dict:
    """Recover known speed/tau values using independently generated training spheroids."""
    settings = cfg.get("synthetic_adaptive", {})
    repetitions = int(settings.get("repetitions", 100))
    n_training = int(settings.get("n_training_spheroids", 4))
    if repetitions < 30 or n_training < 3:
        raise ValueError("synthetic benchmark requires >=30 repetitions and >=3 training spheroids")
    rng = np.random.default_rng(int(settings.get("seed", 20261219)))
    t = np.arange(26, dtype=float)
    noise_sd = float(settings.get("noise_sd_px", 0.8))
    if not np.isfinite(noise_sd) or noise_sd <= 0:
        raise ValueError("synthetic noise_sd_px must be finite and positive")

    cases = {
        "standard_identifiable": {
            "log_speed_mean": float(np.log(3.5)),
            "log_speed_sd": 0.16,
            "log_tau_mean": float(np.log(10.0)),
            "log_tau_sd": 0.20,
            "target_origin": 16,
        },
        "low_expansion_weak_signal": {
            "log_speed_mean": float(np.log(0.35)),
            "log_speed_sd": 0.12,
            "log_tau_mean": float(np.log(10.0)),
            "log_tau_sd": 0.20,
            "target_origin": 8,
        },
    }
    results: dict[str, dict] = {}
    all_records = []

    for case_name, case in cases.items():
        records = []
        for rep in range(repetitions):
            train_fits = []
            for _ in range(n_training):
                r0 = float(rng.uniform(75.0, 100.0))
                log_speed = float(rng.normal(case["log_speed_mean"], case["log_speed_sd"]))
                log_tau = float(rng.normal(case["log_tau_mean"], case["log_tau_sd"]))
                true_r = r0 * decelerating_radius(t, log_speed - np.log(r0), log_tau)
                observed_r = true_r + rng.normal(0.0, noise_sd, size=t.size)
                train_fits.append(fit_curve(observed_r, t, model="decelerating"))
            prior_mean, prior_sd, prior_cov = _prior_from_training(np.stack(train_fits))

            target_r0 = float(rng.uniform(75.0, 100.0))
            target_log_speed = float(
                rng.normal(case["log_speed_mean"], case["log_speed_sd"])
            )
            target_log_tau = float(rng.normal(case["log_tau_mean"], case["log_tau_sd"]))
            target_true = target_r0 * decelerating_radius(
                t, target_log_speed - np.log(target_r0), target_log_tau
            )
            target_obs = target_true + rng.normal(0.0, noise_sd, size=t.size)
            twin = AdaptiveDeceleratingTwin(
                t,
                target_obs,
                sigma_core_px=np.full(t.size, noise_sd),
                prior_log_parameters_px=prior_mean,
                prior_sd_log=prior_sd,
                prior_cov_log=prior_cov,
                n_posterior_draws=300,
                seed=rep,
            )
            origin = int(case["target_origin"])
            rec = twin.step(origin)
            estimated_log_speed_norm = rec["log_speed_norm_per_h"]
            estimated_log_tau = rec["log_tau_dec_h"]
            posterior_sd = np.asarray(rec["parameter_sd_log"], dtype=float)
            true_pair = np.array(
                [target_log_speed - np.log(target_obs[0]), target_log_tau]
            )
            estimate_pair = np.array([estimated_log_speed_norm, estimated_log_tau])
            lower = estimate_pair - 1.6448536269514722 * posterior_sd
            upper = estimate_pair + 1.6448536269514722 * posterior_sd
            covered = (lower <= true_pair) & (true_pair <= upper)

            forecast_h = np.arange(origin + 1, 26, dtype=int)
            truth_rho = target_true[forecast_h] / target_obs[0]
            forecast_rho = np.asarray(rec["rho_core_mean"], dtype=float)
            if forecast_rho.shape != truth_rho.shape:
                raise RuntimeError("synthetic forecast and truth horizons do not match")
            record = {
                "case": case_name,
                "replicate": rep,
                "origin_frame": origin,
                "log_speed_error": float(estimated_log_speed_norm - true_pair[0]),
                "log_tau_error": float(estimated_log_tau - target_log_tau),
                "speed_covered_90": bool(covered[0]),
                "tau_covered_90": bool(covered[1]),
                "speed_identifiable": bool(rec["speed_identifiable"]),
                "tau_identifiable": bool(rec["tau_identifiable"]),
                "forecast_rmse": float(np.sqrt(np.mean((forecast_rho - truth_rho) ** 2))),
                "converged": bool(rec["converged"]),
            }
            records.append(record)
            all_records.append(record)

        speed_errors = np.asarray([x["log_speed_error"] for x in records])
        tau_errors = np.asarray([x["log_tau_error"] for x in records])
        results[case_name] = {
            "n_repetitions": repetitions,
            "log_speed_bias": float(speed_errors.mean()),
            "log_speed_rmse": float(np.sqrt(np.mean(speed_errors**2))),
            "log_tau_bias": float(tau_errors.mean()),
            "log_tau_rmse": float(np.sqrt(np.mean(tau_errors**2))),
            "speed_90_interval_coverage": float(np.mean([x["speed_covered_90"] for x in records])),
            "tau_90_interval_coverage": float(np.mean([x["tau_covered_90"] for x in records])),
            "speed_data_identifiable_rate": float(
                np.mean([x["speed_identifiable"] for x in records])
            ),
            "tau_data_identifiable_rate": float(
                np.mean([x["tau_identifiable"] for x in records])
            ),
            "forecast_rmse_mean": float(np.mean([x["forecast_rmse"] for x in records])),
            "fit_success_rate": float(np.mean([x["converged"] for x in records])),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adaptive_synthetic_recovery.json").write_text(
        json.dumps({"cases": results, "records": all_records}, indent=2) + "\n"
    )
    return results


def run_real_evaluation(cfg: dict, out_dir: Path) -> dict:
    """Run nested-selection LOO evaluation on verified raw MV3 images."""
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.evaluate_cancer_spheroid_twin import _load_real_series_and_qc

    usable, qc, source = _load_real_series_and_qc(cfg)
    if source != "raw_images_verified_mv3_2.4mg_ml":
        raise RuntimeError(
            "Adaptive front benchmark requires verified raw MV3 images; "
            f"loader returned {source!r}."
        )

    origins = [int(x) for x in cfg["evaluation"]["origins_frames"]]
    short_h = set(int(x) for x in cfg["evaluation"]["horizons_h"]["short"])
    long_h = set(int(x) for x in cfg["evaluation"]["horizons_h"]["long"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])
    seed = int(cfg["protocol"]["seeds"][0])
    adaptive_cfg = cfg.get("adaptive_front", {})
    temperatures = adaptive_cfg.get("prior_temperatures", [0.25, 0.5, 1.0])
    adaptive_weights = adaptive_cfg.get("adaptive_weights", [0.0, 0.25, 0.5, 0.75, 1.0])
    min_sigma_rho = float(adaptive_cfg.get("min_sigma_rho", 0.01))
    n_draws = int(cfg["kinetics"]["n_posterior_draws"])

    rows = []
    parameter_rows = []
    selected_settings = []
    methods = [
        "persistence",
        "repo_constant",
        "repo_diffusive",
        "repo_decelerating",
        "adaptive_decelerating_twin",
        "nested_adaptive_blend",
    ]

    for condition, spheroid in sorted(usable):
        target = usable[(condition, spheroid)]
        t = np.asarray(target["t_h"], dtype=float)
        radius = np.asarray(target["r_core_px"], dtype=float)
        sigma = target.get("sigma_core_px")
        rho = radius / radius[0]
        training = [
            usable[key]
            for key in sorted(usable)
            if key != (condition, spheroid) and key[0] == condition
        ]
        if len(training) < 3:
            raise RuntimeError(
                f"nested selection needs at least three same-condition training spheroids; "
                f"found {len(training)} for {condition}/{spheroid}"
            )

        # Every inner validation spheroid is excluded from its own prior fit.
        # The outer target is not passed to this selector at all.
        selection = select_adaptive_front_hyperparameters(
            training,
            origins,
            prior_temperatures=temperatures,
            adaptive_weights=adaptive_weights,
            min_sigma_rho=min_sigma_rho,
            n_posterior_draws=n_draws,
            seed=seed,
        )
        selected_settings.append(
            {
                "condition": condition,
                "outer_held_out_spheroid": spheroid,
                **selection,
                "inner_training_spheroids": [
                    str(item["spheroid"]) for item in training
                ],
            }
        )

        fitted = {
            model: np.stack(
                [
                    fit_curve(
                        item["r_core_px"],
                        item["t_h"],
                        model=model,
                    )
                    for item in training
                ]
            )
            for model in ("constant", "diffusive", "decelerating")
        }
        means = {model: values.mean(axis=0) for model, values in fitted.items()}
        prior_mean, prior_sd, prior_cov = _prior_from_training(fitted["decelerating"])
        selected_temperature = float(selection["selected_prior_temperature"])
        selected_weight = float(selection["selected_adaptive_weight"])

        twin = AdaptiveDeceleratingTwin(
            t,
            radius,
            sigma_core_px=sigma,
            prior_log_parameters_px=prior_mean,
            prior_sd_log=prior_sd,
            prior_cov_log=prior_cov,
            prior_temperature=selected_temperature,
            n_posterior_draws=n_draws,
            min_sigma_rho=min_sigma_rho,
            seed=seed,
        )

        for origin in origins:
            k0 = int(origin)
            if k0 >= t.size - 1:
                continue
            record = twin.step(k0)
            future_t = t[k0 + 1 :]
            future_hours = np.asarray(future_t - t[k0], dtype=int)
            truth = rho[k0 + 1 :]

            baseline_predictions = {
                f"repo_{model}": anchored_forecast(
                    float(radius[k0]),
                    float(t[k0]),
                    means[model],
                    future_t,
                    model=model,
                )[0]
                / radius[0]
                for model in ("constant", "diffusive", "decelerating")
            }
            adaptive_prediction = np.asarray(record["rho_core_mean"], dtype=float)
            best_population_prediction = baseline_predictions["repo_decelerating"]
            nested_blend_prediction = (
                selected_weight * adaptive_prediction
                + (1.0 - selected_weight) * best_population_prediction
            )
            predictions = {
                "persistence": np.full(truth.size, rho[k0]),
                **baseline_predictions,
                "adaptive_decelerating_twin": adaptive_prediction,
                "nested_adaptive_blend": nested_blend_prediction,
            }
            if any(
                np.asarray(value).shape != truth.shape
                for value in predictions.values()
            ):
                raise RuntimeError("forecast dimensions do not match held-out truth")

            for h_index, horizon in enumerate(future_hours):
                bucket = (
                    "short"
                    if int(horizon) in short_h
                    else ("long" if int(horizon) in long_h else "extended")
                )
                for method, prediction in predictions.items():
                    error = float(prediction[h_index] - truth[h_index])
                    rows.append(
                        {
                            "condition": condition,
                            "spheroid": spheroid,
                            "origin_frame": k0,
                            "horizon_h": int(horizon),
                            "horizon_bucket": bucket,
                            "method": method,
                            "error_rho": error,
                            "abs_err_rho": abs(error),
                            "sq_err_rho": error**2,
                            "selected_prior_temperature": selected_temperature,
                            "selected_adaptive_weight": selected_weight,
                        }
                    )

            parameter_rows.append(
                {
                    "condition": condition,
                    "spheroid": spheroid,
                    "origin_frame": k0,
                    "origin_time_h": float(t[k0]),
                    "speed_px_per_h": record["speed_px_per_h"],
                    "speed_norm_per_h": record["speed_norm_per_h"],
                    "tau_dec_h": record["tau_dec_h"],
                    "t10_h": record["t10_h"],
                    "t10_censored": record["t10_censored"],
                    "speed_status": record["speed_status"],
                    "tau_status": record["tau_status"],
                    "data_fim_rank": record["data_fim_rank"],
                    "data_fim_condition_number": record["data_fim_condition_number"],
                    "speed_sd_log": record["parameter_sd_log"][0],
                    "tau_sd_log": record["parameter_sd_log"][1],
                    "speed_identifiable": record["speed_identifiable"],
                    "tau_identifiable": record["tau_identifiable"],
                    "at_bound": record["at_bound"],
                    "converged": record["converged"],
                    "selected_prior_temperature": selected_temperature,
                    "selected_adaptive_weight": selected_weight,
                    "inner_cv_spheroid_mean_rmse": selection[
                        "selected_inner_cv_spheroid_mean_rmse"
                    ],
                }
            )

    metrics = {}
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        by_spheroid: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in method_rows:
            by_spheroid[(row["condition"], row["spheroid"])].append(row)
        spheroid_rmse = np.asarray(
            [
                np.sqrt(np.mean([row["sq_err_rho"] for row in group]))
                for group in by_spheroid.values()
            ],
            dtype=float,
        )
        short_rows = [row for row in method_rows if row["horizon_bucket"] == "short"]
        long_rows = [row for row in method_rows if row["horizon_bucket"] == "long"]
        metrics[method] = {
            "n_spheroids": int(spheroid_rmse.size),
            "spheroid_mean_rmse_rho": float(spheroid_rmse.mean()),
            "spheroid_rmse_ci95": _bootstrap_mean_ci(
                spheroid_rmse, n_boot=n_boot, seed=seed
            ),
            "pooled_rmse_rho": float(
                np.sqrt(np.mean([row["sq_err_rho"] for row in method_rows]))
            ),
            "short_rmse_rho": float(
                np.sqrt(np.mean([row["sq_err_rho"] for row in short_rows]))
            )
            if short_rows
            else None,
            "long_rmse_rho": float(
                np.sqrt(np.mean([row["sq_err_rho"] for row in long_rows]))
            )
            if long_rows
            else None,
            "per_spheroid_rmse": {
                f"{key[0]}/{key[1]}": float(
                    np.sqrt(np.mean([row["sq_err_rho"] for row in group]))
                )
                for key, group in by_spheroid.items()
            },
        }

    baseline_names = [
        "repo_decelerating",
        "repo_diffusive",
        "repo_constant",
        "persistence",
    ]
    strongest_baseline = min(
        baseline_names,
        key=lambda name: metrics[name]["spheroid_mean_rmse_rho"],
    )
    raw_candidate = metrics["adaptive_decelerating_twin"]
    candidate = metrics["nested_adaptive_blend"]
    baseline = metrics[strongest_baseline]
    delta_ci = _paired_delta_ci(candidate, baseline, n_boot=n_boot, seed=seed)
    promoted = bool(
        candidate["spheroid_mean_rmse_rho"] < baseline["spheroid_mean_rmse_rho"]
        and delta_ci[1] < 0.0
    )

    by_condition = {}
    for condition in sorted({key[0] for key in usable}):
        by_condition[condition] = {}
        for method in methods:
            subset = [
                row
                for row in rows
                if row["condition"] == condition and row["method"] == method
            ]
            by_condition[condition][method] = float(
                np.sqrt(np.mean([row["sq_err_rho"] for row in subset]))
            )

    selected_temperature_counts = defaultdict(int)
    selected_weight_counts = defaultdict(int)
    for setting in selected_settings:
        selected_temperature_counts[str(setting["selected_prior_temperature"])] += 1
        selected_weight_counts[str(setting["selected_adaptive_weight"])] += 1

    out = {
        "data_source": source,
        "n_audited_series": len(qc),
        "n_usable_spheroids": len(usable),
        "n_excluded_series": len(qc) - len(usable),
        "methods": metrics,
        "by_condition_rmse": by_condition,
        "n_parameter_estimates": len(parameter_rows),
        "nested_inner_selection": {
            "scope": "outer-training-only nested leave-one-spheroid-out",
            "prior_temperatures": [float(x) for x in temperatures],
            "adaptive_weights": [float(x) for x in adaptive_weights],
            "selected_prior_temperature_counts": dict(selected_temperature_counts),
            "selected_adaptive_weight_counts": dict(selected_weight_counts),
            "per_outer_fold": selected_settings,
        },
        "parameter_identifiability": {
            "speed_rate": float(
                np.mean([row["speed_identifiable"] for row in parameter_rows])
            ),
            "tau_rate": float(
                np.mean([row["tau_identifiable"] for row in parameter_rows])
            ),
            "tau_prior_supported": float(
                np.mean([row["tau_status"] == "PRIOR_SUPPORTED" for row in parameter_rows])
            ),
        },
        "decision": {
            "strongest_baseline": strongest_baseline,
            "raw_adaptive_rmse": raw_candidate["spheroid_mean_rmse_rho"],
            "nested_adaptive_blend_rmse": candidate["spheroid_mean_rmse_rho"],
            "baseline_rmse": baseline["spheroid_mean_rmse_rho"],
            "paired_delta_ci95": delta_ci,
            "candidate_improves_point_estimate": bool(
                candidate["spheroid_mean_rmse_rho"] < baseline["spheroid_mean_rmse_rho"]
            ),
            "candidate_improvement_supported_by_paired_bootstrap": promoted,
            "promoted": promoted,
            "default_forecast_engine": (
                "nested_adaptive_blend" if promoted else strongest_baseline
            ),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adaptive_real_evaluation.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    (out_dir / "adaptive_inner_cv_selection.json").write_text(
        json.dumps(selected_settings, indent=2) + "\n"
    )
    with (out_dir / "adaptive_real_evaluation_rows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "adaptive_parameter_estimates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(parameter_rows[0]))
        writer.writeheader()
        writer.writerows(parameter_rows)
    return out

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase13_final_twin.yaml")
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "reports/experiments/phase13"
    )
    parser.add_argument("--mode", choices=("synthetic", "real", "all"), default="all")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.mode in ("synthetic", "all"):
        synthetic = run_synthetic_recovery(cfg, args.out_dir)
        print("ADAPTIVE SYNTHETIC:", json.dumps(synthetic, indent=2))
    if args.mode in ("real", "all"):
        real = run_real_evaluation(cfg, args.out_dir)
        print(
            "ADAPTIVE REAL:",
            json.dumps(
                {
                    "methods": {
                        key: {
                            "spheroid_mean_rmse_rho": value["spheroid_mean_rmse_rho"],
                            "short_rmse_rho": value["short_rmse_rho"],
                            "long_rmse_rho": value["long_rmse_rho"],
                        }
                        for key, value in real["methods"].items()
                    },
                    "decision": real["decision"],
                    "parameter_identifiability": real["parameter_identifiability"],
                },
                indent=2,
            ),
        )


if __name__ == "__main__":
    main()
