"""Retrospective equal-budget observation scheduling on MDCK experiments.

For each held-out experiment and budget B, the twin (observed frames
inserted as state, parameter EnKF, finite-difference forecaster) may assimilate B frames chosen in
1..obs_until, plus frame 0. Afterwards it forecasts the remaining frames,
which are scored. Strategies: uniform, random (several seeds), uncertainty
(full-state information gain) and identifiability (parameter log-det
reduction). Frames are withheld from recorded data; this is simulated
sensing, not adaptive microscopy.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import jax
import numpy as np

from digital_twin.config import fold_setup, load_config, setup
from digital_twin.experiments import run_schedule
from digital_twin.twin import DigitalTwin, TwinConfig, fd_propagator

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("active")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--experiments", type=int, nargs="*")
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/active_sensing.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    ac, tc = cfg["evaluation"]["active"], cfg["twin"]
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    propagate = fd_propagator(sim)
    dx = next(iter(exps.values())).dx_um

    # Reuse fold quantities (prior, POD, noise) exactly as in run_digital_twin.py.
    runs = []
    for k in args.experiments or list(exps):
        fs = fold_setup(exps, sim, cfg, {k})
        phis, pod, obs_sd = fs.phis, fs.pod, fs.obs_sd
        jobs = [("uniform", 0), ("uncertainty", 0), ("identifiability", 0)]
        jobs += [("random", s) for s in ac["random_seeds"]]
        for budget in ac["budgets"]:
            for strategy, seed in jobs:
                t0 = time.time()
                twin = DigitalTwin(propagate, pod, phis.mean(0), np.asarray(tc["prior_sd_log"]),
                                   TwinConfig(n_members=tc["n_members"], obs_sd=obs_sd,

                                              inflation=tc["inflation"],
                                              param_jitter=tc["param_jitter"], seed=tc["seed"],
                                              state_update="insert"))
                r = run_schedule(exps[k].density, twin, strategy, budget, ac["obs_until"],
                                 obs_sd=obs_sd, dx=dx,
                                 front_threshold=cfg["evaluation"]["front_threshold"], seed=seed)
                r.update(experiment=int(k), budget=budget, strategy=strategy, seed=seed,
                         seconds=time.time() - t0)
                runs.append(r)
                log.info("exp %d B=%2d %-15s seed %d: rmse %.1f  sd_log %s  frames %s", k,
                         budget, strategy, seed, np.mean(r["scores"]["rmse"]),
                         np.round(r["final_param"]["sd_log"], 3), r["schedule"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": {"active": ac, "twin": tc}, "runs": runs},
                                   indent=1) + "\n")
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
