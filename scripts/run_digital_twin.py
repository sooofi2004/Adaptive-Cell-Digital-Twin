"""Leave-one-experiment-out evaluation of the MDCK digital twin.

For each held-out experiment, POD, parameter prior and observation-noise level
are built from the other experiments only (``digital_twin.config.fold_setup``).
With ``--forecaster operator`` all of the operator's test experiments are
withheld from those quantities, not only the one being forecast (protocol v2;
before v2 the other test experiment entered the POD basis and noise level).

Methods compared at each forecast origin (all forecasts run to the last frame):

  persistence        last revealed frame
  offline_pde        Fisher–KPP from the last revealed frame, prior-mean parameters
  enkf_state         EnKF updating the state only (parameters stay at prior draws)
  enkf_state_params  EnKF updating state and log-parameters
  pod_enkf_reduced   as enkf_state_params with the state truncated to POD space
  twin_param         observed frame inserted as state; EnKF updates parameters only

The two enkf_* methods keep full member fields and correct their POD-resolved
part (see digital_twin.twin); pod_enkf_reduced is the plain POD-EnKF.

``--forecaster operator`` replaces the finite-difference model inside the
offline and EnKF methods with a trained DeepONet bundle and restricts the
held-out experiments to that bundle's test set.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path

import jax
import numpy as np

from digital_twin import metrics
from digital_twin.config import excluded_experiments, fold_setup, load_config, setup
from digital_twin.experiments import run_replay
from digital_twin.twin import DigitalTwin, TwinConfig, fd_propagator, operator_propagator

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("twin")
METHODS = ("persistence", "offline_pde", "enkf_state", "enkf_state_params", "pod_enkf_reduced",
           "twin_param")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--forecaster", choices=["fd", "operator"], default="fd")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/operator_fold_2_7.pkl")
    p.add_argument("--experiments", type=int, nargs="*", help="held-out experiments (default all)")
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, help="override twin.seed (ensemble and noise draws)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    ev, tc = cfg["evaluation"], cfg["twin"]
    if args.seed is not None:
        tc["seed"] = args.seed
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    dx = next(iter(exps.values())).dx_um

    bundle = None
    if args.forecaster == "operator":
        with args.checkpoint.open("rb") as f:
            bundle = pickle.load(f)
        held_out = cfg["operator"]["test_experiments"]
    else:
        held_out = args.experiments or list(exps)
    propagate = operator_propagator(bundle) if bundle else fd_propagator(sim)

    results = {"config": {"evaluation": ev, "twin": tc, "forecaster": args.forecaster},
               "folds": {}}
    for k in held_out:
        t0 = time.time()
        exclude = excluded_experiments(k, args.forecaster, cfg["operator"]["test_experiments"])
        fs = fold_setup(exps, sim, cfg, exclude)
        phis, pod, obs_sd = fs.phis, fs.pod, fs.obs_sd
        if bundle is not None:
            fits = bundle_fits(args)
            if exclude & set(fits):
                raise ValueError(f"operator bundle was fitted on held-out {exclude & set(fits)}")
            phis = np.stack([np.log(v) for v in fits.values()])
        prior_mean, prior_sd = phis.mean(0), np.asarray(tc["prior_sd_log"])
        frames = exps[k].density
        common = dict(obs_sd=obs_sd, dx=dx, front_threshold=ev["front_threshold"])
        fold = {"train_experiments": list(fs.train_ids), "obs_sd": obs_sd,
                "prior_mean_physical": np.exp(prior_mean).tolist(),
                "pod_rank": pod.rank,
                "pod_floor_rmse": metrics.rmse(pod.reconstruct(pod.project(frames)), frames)}
        fold["persistence"] = run_replay(frames, ev["origins"], **common)
        fold["offline_pde"] = run_replay(frames, ev["origins"], point_forecast=propagate,
                                         prior_mean=prior_mean, **common)
        for name, upd, red, mode in (("enkf_state", False, False, "hybrid"),
                                     ("enkf_state_params", True, False, "hybrid"),
                                     ("pod_enkf_reduced", True, True, "hybrid"),
                                     ("twin_param", True, False, "insert")):
            twin = DigitalTwin(propagate, pod, prior_mean, prior_sd, TwinConfig(
                n_members=tc["n_members"], obs_sd=obs_sd,
                inflation=tc["inflation"], param_jitter=tc["param_jitter"] if upd else 0.0,
                seed=tc["seed"], state_update=mode), update_params=upd, reduced_only=red)
            fold[name] = run_replay(frames, ev["origins"], twin=twin,
                                    assim_every=ev["assim_every"], seed=tc["seed"], **common)
        results["folds"][int(k)] = fold
        o = max(ev["origins"])
        log.info("exp %d (%.0fs) mean RMSE after origin %d: %s", k, time.time() - t0, o,
                 {m: round(float(np.mean(fold[m]["origins"][o]["rmse"])), 1)
                  for m in METHODS})

    out = args.out or ROOT / f"reports/experiments/twin_{args.forecaster}_loo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    log.info("wrote %s", out)


def bundle_fits(args) -> dict[int, list[float]]:
    """Parameter fits recorded when the operator bundle was trained (training experiments)."""
    tag = args.checkpoint.stem.removeprefix("operator_")
    rec = json.loads((ROOT / f"reports/experiments/operator_training_{tag}.json").read_text())
    return {int(k): v for k, v in rec["theta_fits_physical"].items()}


if __name__ == "__main__":
    main()
