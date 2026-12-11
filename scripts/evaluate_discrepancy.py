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
historical script is at commit 17f1b6e. The machinery is in
``digital_twin.nested``; ``evaluate_track_a.py`` uses the same code for the
twin-based correction.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import jax
import numpy as np

from digital_twin.config import fit_experiment, load_config, setup
from digital_twin.discrepancy import FEATURES
from digital_twin.nested import OfflineForecaster, nested_fold

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("discrepancy")
TRAIN_ORIGINS = tuple(range(0, 70, 6))
LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)
STRATEGIES = ("pooled", "geometry")


def primary(per_origin: dict) -> float:
    return float(np.mean([np.mean(v["rmse"]) for v in per_origin.values()]))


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
    fc = OfflineForecaster(sim, exps, fits)
    origins = cfg["evaluation"]["origins"]
    out = {"protocol": "v2-nested", "features": FEATURES, "lams": LAMS, "strategies": STRATEGIES,
           "train_origins": list(TRAIN_ORIGINS), "eval_origins": origins,
           "pixels": args.pixels, "seed": args.seed, "dx_um": e0.dx_um, "folds": {}}
    for k in exps:
        t0 = time.time()
        r = nested_fold(fc, exps, k, {k}, origins, train_origins=TRAIN_ORIGINS, lams=LAMS,
                        strategies=STRATEGIES, dt=e0.dt_h, dx=e0.dx_um, pix=args.pixels,
                        seed=args.seed, front_threshold=cfg["evaluation"]["front_threshold"])
        scores = r.pop("scores")
        r.update(geometry=exps[k].geometry,
                 test_rmse={m: {o: v["rmse"] for o, v in sc.items()} for m, sc in scores.items()},
                 test_primary={m: primary(sc) for m, sc in scores.items()})
        out["folds"][int(k)] = r
        tp = r["test_primary"]
        log.info("exp %d (%s, %.0fs) selected %s; primary RMSE none %.1f pooled %.1f "
                 "geometry %.1f selected %.1f; inner winners %s", k, exps[k].geometry,
                 time.time() - t0, r["selected"], tp["none"], tp["pooled"], tp["geometry"],
                 tp["selected"], r["inner_winner_counts"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
