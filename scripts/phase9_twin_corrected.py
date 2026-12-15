"""Nested evaluation of a state-assimilation Twin plus horizon-aware correction.

The Twin sees only chronologically revealed observations through ObservationStream.
Residual correction is trained on cross-fitted training-experiment forecasts, selected
in an inner leave-one-experiment-out loop, and scored once on the outer held-out fold.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phase7_limited_obs import Fold, load, write_json

from digital_twin.limited_obs import KalmanTwin, KFConfig, ObservationStream
from digital_twin.nested import nested_fold

ROOT = Path(__file__).resolve().parents[1]
METHOD = "twin_state_nested_corrected"


class TwinStateForecaster:
    """Fixed-parameter Fisher–KPP Kalman Twin with a fold-specific training prior."""

    def __init__(self, exps, sim, cfg, fits, p7, setting, seed):
        self.exps = exps
        self.sim = sim
        self.cfg = cfg
        self.fits = fits
        self.p7 = p7
        self.setting = setting
        self.seed = int(seed)
        self.name = f"kf_state_nested_{setting.name}_s{seed}"
        self._folds = {}

    def _fold(self, k, exclude):
        key = frozenset(exclude)
        if key not in self._folds:
            self._folds[key] = Fold(
                k, self.exps, self.sim, self.cfg, self.fits, self.p7,
                exclude=exclude, with_process=True,
            )
        return self._folds[key]

    def run(self, k, exclude, origins):
        if k not in exclude:
            raise ValueError("the forecast experiment must be excluded from its own prior")
        fold = self._fold(k, exclude)
        frames = self.exps[k].density
        observation_variance = fold.obs_sd**2 + self.setting.sigma_add**2
        twin = KalmanTwin(
            self.sim,
            fold.clim,
            fold.pm["state"],
            fold.phi,
            observation_variance,
            frames.shape[1:],
            KFConfig(
                open_params=(False, False, False),
                use_process_noise=True,
                param_prior_sd=fold.phi_sd,
                param_bounds=fold.bounds,
            ),
        )
        stream = ObservationStream(frames, self.setting, self.seed, k)
        forecasts = twin.run(stream, sorted(origins))
        if not stream.requests or max(stream.requests) > max(origins):
            raise RuntimeError("Twin requested a frame beyond its latest forecast origin")
        result = {}
        for origin, (mean, _, _, _) in forecasts.items():
            horizon = frames.shape[0] - 1 - int(origin)
            expected = (horizon, int(np.prod(frames.shape[1:])))
            values = np.asarray(mean, dtype=np.float64)
            if values.shape != expected:
                raise RuntimeError(
                    f"unexpected Twin forecast shape at origin {origin}: "
                    f"{values.shape}, expected {expected}"
                )
            result[int(origin)] = values.reshape((horizon, *frames.shape[1:]))
        return result


def run(args) -> None:
    p7, cfg, protocol, exps, sim, fits = load(
        SimpleNamespace(config=args.config)
    )
    from digital_twin.limited_obs import settings_from_config

    settings = {setting.name: setting for setting in settings_from_config(p7["settings"])}
    discrepancy = protocol["discrepancy"]
    origins = protocol["origins"]
    e0 = next(iter(exps.values()))
    out_dir = args.out_dir / "twin_corrected"
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = args.folds or sorted(exps)

    for setting_name in args.settings or list(settings):
        setting = settings[setting_name]
        seeds = [0] if setting.pattern == "all" else (args.seeds or p7["seeds"])
        for seed in seeds:
            forecaster = TwinStateForecaster(
                exps, sim, cfg, fits, p7, setting, seed
            )
            for experiment in folds:
                result_path = out_dir / (
                    f"{setting_name}_s{seed}_fold_{experiment}.json"
                )
                if result_path.with_suffix(".json.gz").exists() and not args.overwrite:
                    continue

                started = time.time()
                result = nested_fold(
                    forecaster,
                    exps,
                    experiment,
                    {experiment},
                    origins,
                    train_origins=discrepancy["train_origins"],
                    lams=[float(value) for value in discrepancy["lambdas"]],
                    strategies=discrepancy["strategies"],
                    dt=e0.dt_h,
                    dx=e0.dx_um,
                    pix=discrepancy["pixels_per_frame"],
                    seed=discrepancy["sampling_seed"],
                    front_threshold=cfg["evaluation"]["front_threshold"],
                    cache_dir=args.cache_dir,
                )
                elapsed = time.time() - started
                selected_scores = result["scores"]["selected"]
                selected_rmse = float(np.mean([
                    np.mean(scores["rmse"]) for scores in selected_scores.values()
                ]))
                record = {
                    "experiment": int(experiment),
                    "setting": setting_name,
                    "seed": int(seed),
                    "method": METHOD,
                    "forecaster": "kf_state_fixed_physical_parameters",
                    "selected": result["selected"],
                    "best_lambda": result["best_lambda"],
                    "inner_mean": result["inner_mean"],
                    "inner_winner_counts": result["inner_winner_counts"],
                    "train": result["train"],
                    "scores": result["scores"],
                    "seconds": elapsed,
                    "runtime_s": {METHOD: elapsed},
                }
                write_json(result_path.with_suffix(".json.gz"), record)
                print(
                    f"twin-corrected fold {experiment} {setting_name} seed {seed}: "
                    f"selected={result['selected']}, RMSE={selected_rmse:.1f}, "
                    f"seconds={elapsed:.1f}",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "configs/phase7_limited_obs.yaml",
    )
    parser.add_argument(
        "--out-dir", type=Path,
        default=ROOT / "reports/experiments/phase9_twin_corrected",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--folds", type=int, nargs="*")
    parser.add_argument("--settings", nargs="*")
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
