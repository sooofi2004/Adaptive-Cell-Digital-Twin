"""Leave-one-experiment-out test of the discrepancy correction (Track A).

For each held-out experiment: Fisher–KPP forecasts with the prior-mean
parameters of the other seven experiments are made from origins every 6 frames
in those seven experiments; the residual (observed − forecast) at sampled
pixels trains the ridge correction, with the penalty chosen by
leave-one-training-experiment-out CV. The held-out experiment is then
forecast from the evaluation origins with and without the correction.
With --by-geometry the correction is trained only on training experiments of
the held-out experiment's initial geometry (a known experimental condition);
the PDE parameters stay pooled over all seven.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import jax
import numpy as np

from digital_twin import metrics
from digital_twin.config import fit_experiment, load_config, setup
from digital_twin.discrepancy import FEATURES, features, fit_ridge, select_lambda

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("discrepancy")
TRAIN_ORIGINS = range(0, 70, 6)
PIX = 150
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3]


def forecast(sim, u0, phi, n):
    return np.asarray(sim(u0, phi, n))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/discrepancy.json")
    p.add_argument("--by-geometry", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    dx, dt = next(iter(exps.values())).dx_um, next(iter(exps.values())).dt_h
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in exps.items()}
    origins = cfg["evaluation"]["origins"]
    rng = np.random.default_rng(0)
    out = {"features": FEATURES, "by_geometry": args.by_geometry, "folds": {}}
    for k in exps:
        train = [j for j in exps if j != k]
        phi = np.mean([fits[j] for j in train], axis=0)
        scale = float(max(exps[j].density.max() for j in train))
        blocks = []
        corr_train = [j for j in train if not args.by_geometry
                      or exps[j].geometry == exps[k].geometry]
        for j in corr_train:
            d = exps[j].density
            xs, ys = [], []
            for o in TRAIN_ORIGINS:
                fc = forecast(sim, d[o], phi, d.shape[0] - 1 - o)
                for h in range(fc.shape[0]):
                    idx = rng.choice(d[0].size, PIX, replace=False)
                    xs.append(features(fc[h], (h + 1) * dt, dx, scale)[idx])
                    ys.append((d[o + h + 1] - fc[h]).ravel()[idx])
            blocks.append((np.concatenate(xs), np.concatenate(ys)))
        lam, cv = select_lambda(blocks, LAMS, scale)
        model = fit_ridge(np.concatenate([b[0] for b in blocks]),
                          np.concatenate([b[1] for b in blocks]), lam, scale)
        d = exps[k].density
        res = {}
        for o in origins:
            fc = forecast(sim, d[o], phi, d.shape[0] - 1 - o)
            corr = np.stack([np.maximum(fc[h] + model.predict(
                features(fc[h], (h + 1) * dt, dx, scale)).reshape(fc[h].shape), 0.0)
                for h in range(fc.shape[0])])
            truth = d[o + 1:]
            res[int(o)] = {
                "pde_rmse": [metrics.rmse(fc[h], truth[h]) for h in range(len(truth))],
                "corrected_rmse": [metrics.rmse(corr[h], truth[h]) for h in range(len(truth))],
                "correction_rms": float(np.sqrt(np.mean((corr - fc) ** 2))),
            }
        out["folds"][int(k)] = {"lambda": lam, "cv_mse": cv, "coef": model.coef.tolist(),
                                "intercept": model.intercept, "origins": res}
        log.info("exp %d lambda %g: mean RMSE PDE %.1f -> corrected %.1f (correction rms %.1f)",
                 k, lam, np.mean([np.mean(v["pde_rmse"]) for v in res.values()]),
                 np.mean([np.mean(v["corrected_rmse"]) for v in res.values()]),
                 np.mean([v["correction_rms"] for v in res.values()]))
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
