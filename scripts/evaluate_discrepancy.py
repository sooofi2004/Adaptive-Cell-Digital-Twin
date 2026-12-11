"""Nested leave-one-experiment-out test of the discrepancy correction (Track A, protocol v2).

Outer loop: each experiment k is held out once and touched only for the final
score. Inner loop: within the seven training experiments T, each v is held out
in turn as a validation experiment and everything used to forecast and correct
v comes from T without v.

Cross-fitting (``digital_twin.discrepancy.crossfit_plan``): the residual block
of a training experiment j is made from Fisher–KPP forecasts whose parameters
are the mean of the per-experiment fits excluding j and every held-out
experiment (k, and v in the inner loop). Forecasts of v use the mean over T
without v; forecasts of k use the mean over T. Per-experiment fits use each
experiment's own frames only.

Candidates: no correction; pooled ridge correction; geometry-conditioned ridge
correction (trained only on experiments of the target's initial geometry), each
with penalties in LAMS. Inner selection minimises the mean over validation
experiments of the primary metric: the mean over the evaluation origins of the
mean RMSE over the remaining horizons. The selected candidate, and each
strategy with its own inner-selected penalty, are then refitted on the outer
training blocks and scored once on k.

Before v2, residual blocks used a prior that included the block's own
experiment and the inner validation experiment, and the choice between pooled
and geometry-conditioned correction was made after seeing outer results; the
historical script is at commit 17f1b6e.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path

import jax
import numpy as np

from digital_twin import metrics
from digital_twin.config import fit_experiment, load_config, setup
from digital_twin.discrepancy import FEATURES, crossfit_plan, features, fit_ridge, mean_prior

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("discrepancy")
TRAIN_ORIGINS = range(0, 70, 6)
LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)
STRATEGIES = ("pooled", "geometry")
SCALE = 1.0e4  # cells mm⁻²; has no effect on predictions (see digital_twin.discrepancy)


class Forecaster:
    def __init__(self, sim, exps, fits, dt, dx, pix, seed):
        self.sim, self.exps, self.fits = sim, exps, fits
        self.dt, self.dx, self.pix, self.seed = dt, dx, pix, seed

    def run(self, k, exclude, origins):
        d, phi = self.exps[k].density, mean_prior(self.fits, exclude)
        return {o: np.asarray(self.sim(d[o], phi, d.shape[0] - 1 - o)) for o in origins}

    def block(self, j, exclude):
        """Residuals at sampled pixels of out-of-sample forecasts of training experiment j."""
        assert j in exclude, "cross-fitting requires the block's own experiment to be excluded"
        rng = np.random.default_rng([self.seed, j, *sorted(exclude)])
        d, xs, ys = self.exps[j].density, [], []
        for o, fc in self.run(j, exclude, TRAIN_ORIGINS).items():
            for h in range(fc.shape[0]):
                idx = rng.choice(d[0].size, self.pix, replace=False)
                xs.append(features(fc[h], (h + 1) * self.dt, self.dx, SCALE)[idx])
                ys.append((d[o + h + 1] - fc[h]).ravel()[idx])
        return np.concatenate(xs), np.concatenate(ys)

    def target(self, k, exclude, origins):
        """Forecasts, their features and the truth for a validation or test experiment."""
        d, out = self.exps[k].density, {}
        for o, fc in self.run(k, exclude, origins).items():
            x = [features(fc[h], (h + 1) * self.dt, self.dx, SCALE) for h in range(fc.shape[0])]
            out[o] = (fc, x, d[o + 1:])
        return out


def score(target, model) -> dict[int, list[float]]:
    """RMSE per horizon for each origin, corrected by ``model`` (None: uncorrected)."""
    res = {}
    for o, (fc, xs, truth) in target.items():
        pred = fc if model is None else np.stack(
            [np.maximum(fc[h] + model.predict(xs[h]).reshape(fc[h].shape), 0.0)
             for h in range(fc.shape[0])])
        res[o] = [metrics.rmse(pred[h], truth[h]) for h in range(len(truth))]
    return res


def primary(per_origin: dict[int, list[float]]) -> float:
    return float(np.mean([np.mean(v) for v in per_origin.values()]))


def fit(blocks, ids, lam):
    return fit_ridge(np.concatenate([blocks[j][0] for j in ids]),
                     np.concatenate([blocks[j][1] for j in ids]), lam, SCALE)


def members(strategy, ids, exps, geometry):
    return [j for j in ids if strategy == "pooled" or exps[j].geometry == geometry]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--out", type=Path,
                   default=ROOT / "reports/experiments/v2/discrepancy_nested.json")
    p.add_argument("--pixels", type=int, default=150, help="sampled pixels per residual frame")
    p.add_argument("--seed", type=int, default=0, help="residual pixel-sampling seed")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    e0 = next(iter(exps.values()))
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in exps.items()}
    fc = Forecaster(sim, exps, fits, e0.dt_h, e0.dx_um, args.pixels, args.seed)
    origins = cfg["evaluation"]["origins"]
    cands = [("none", None)] + [(s, lam) for s in STRATEGIES for lam in LAMS]
    out = {"protocol": "v2-nested", "features": FEATURES, "lams": LAMS, "strategies": STRATEGIES,
           "train_origins": list(TRAIN_ORIGINS), "eval_origins": origins,
           "pixels": args.pixels, "seed": args.seed, "dx_um": e0.dx_um, "folds": {}}
    for k in exps:
        t0 = time.time()
        T = [j for j in exps if j != k]
        val = {}  # v -> candidate -> primary metric
        for v in T:
            plan = crossfit_plan(T, {k, v})
            blocks = {j: fc.block(j, ex) for j, ex in plan.items()}
            tgt = fc.target(v, {k, v}, origins)
            row = {}
            for s, lam in cands:
                if s == "none":
                    row["none"] = primary(score(tgt, None))
                    continue
                use = members(s, plan, exps, exps[v].geometry)
                row[f"{s}:{lam:g}"] = primary(score(tgt, fit(blocks, use, lam)))
            val[v] = row
        mean_val = {c: float(np.mean([val[v][c] for v in T])) for c in val[T[0]]}
        selected = min(mean_val, key=mean_val.get)
        best_lam = {s: min((c for c in mean_val if c.startswith(s + ":")), key=mean_val.get)
                    for s in STRATEGIES}
        winners = Counter(min(val[v], key=val[v].get).split(":")[0] for v in T)

        plan = crossfit_plan(T, {k})
        blocks = {j: fc.block(j, ex) for j, ex in plan.items()}
        tgt = fc.target(k, {k}, origins)
        test = {"none": score(tgt, None)}
        for s in STRATEGIES:
            lam = float(best_lam[s].split(":")[1])
            test[s] = score(tgt, fit(blocks, members(s, plan, exps, exps[k].geometry), lam))
        test["selected"] = test[selected.split(":")[0]]
        out["folds"][int(k)] = {
            "geometry": exps[k].geometry, "train": T,
            "selected": selected, "best_lambda": best_lam, "inner_mean": mean_val,
            "inner_per_validation": {int(v): val[v] for v in T},
            "inner_winner_counts": dict(winners),
            "test_rmse": {m: {int(o): r for o, r in res.items()} for m, res in test.items()},
            "test_primary": {m: primary(res) for m, res in test.items()},
        }
        tp = out["folds"][int(k)]["test_primary"]
        log.info("exp %d (%s, %.0fs) selected %s; primary RMSE none %.1f pooled %.1f "
                 "geometry %.1f selected %.1f; inner winners %s", k, exps[k].geometry,
                 time.time() - t0, selected, tp["none"], tp["pooled"], tp["geometry"],
                 tp["selected"], dict(winners))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
