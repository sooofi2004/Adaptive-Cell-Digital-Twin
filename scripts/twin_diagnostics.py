"""Filter diagnostics over time for the Track A twin, on real and synthetic data.

For each experiment k, under its leave-one-out fold (prior, POD and noise level from
the other seven experiments), the twin assimilates every frame with the settings in
configs/mdck.yaml and records, per analysis (``DigitalTwin._diagnose``): normalised
innovation squared, innovation and predicted-spread size, parameter mean, spread,
increments and covariance eigenvalues, raw (unprojected) parameter range, and the
effective rank of the state anomalies. One-step forecast error and spread are
recorded too.

Each run is repeated on synthetic data that the model can represent exactly:
Fisher–KPP from the real first frame with experiment k's own fitted parameters, plus
white noise at the fold's observation-noise level. If parameters converge to the truth
on synthetic data but drift on real data, the drift comes from model misspecification
rather than from the filter.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import jax
import numpy as np

from digital_twin.config import fit_experiment, fold_setup, load_config, setup
from digital_twin.twin import DigitalTwin, ReplayStream, TwinConfig, fd_propagator

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("twin_diag")
MODES = {"twin_param": ("insert", True), "enkf_state_params": ("hybrid", True)}


def synthetic(sim, frame0, phi, n, sd, seed):
    rng = np.random.default_rng(seed)
    clean = np.concatenate([frame0[None], np.asarray(sim(frame0, phi, n))])
    noisy = np.maximum(clean + rng.normal(0.0, sd, clean.shape), 0.0)
    noisy[0] = frame0
    return noisy


def run(sim, fs, frames, cfg, mode, update):
    tc = cfg["twin"]
    twin = DigitalTwin(fd_propagator(sim), fs.pod, fs.phis.mean(0), np.asarray(tc["prior_sd_log"]),
                       TwinConfig(n_members=tc["n_members"], obs_sd=fs.obs_sd,
                                  inflation=tc["inflation"], param_jitter=tc["param_jitter"],
                                  seed=tc["seed"], state_update=mode, record=True),
                       update_params=update)
    stream = ReplayStream(frames)
    twin.initialize(stream.reveal(0), 0)
    one_step = []
    for k in range(1, frames.shape[0]):
        ens = twin.advance_to(k)
        truth = stream.reveal(k)
        one_step.append({"rmse": float(np.sqrt(np.mean((ens.mean(0) - truth) ** 2))),
                         "spread": float(np.sqrt(np.mean(ens.var(0, ddof=1))))})
        twin.assimilate(truth)
    return {"analyses": twin.diagnostics, "one_step": one_step}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--out", type=Path,
                   default=ROOT / "reports/experiments/phase3/twin_diagnostics.json")
    p.add_argument("--noise-seed", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in exps.items()}
    ph = cfg["physics"]
    out = {"config": cfg["twin"], "stability_bounds": {"d_max": ph["d_max"], "r_max": ph["r_max"]},
           "fit_bounds": {"lower": ph["fit_lower"], "upper": ph["fit_upper"]},
           "own_fits_physical": {int(k): np.exp(v).tolist() for k, v in fits.items()},
           "experiments": {}}
    for k, e in exps.items():
        t0 = time.time()
        fs = fold_setup(exps, sim, cfg, {k}, fits)
        data = {"real": e.density,
                "synthetic": synthetic(sim, e.density[0], fits[k], e.density.shape[0] - 1,
                                       fs.obs_sd, args.noise_seed + k)}
        rec = {"geometry": e.geometry, "prior_mean_physical": np.exp(fs.phis.mean(0)).tolist(),
               "obs_sd": fs.obs_sd}
        for dname, frames in data.items():
            for name, (mode, upd) in MODES.items():
                rec[f"{dname}/{name}"] = run(sim, fs, frames, cfg, mode, upd)
        out["experiments"][int(k)] = rec
        log.info("exp %d done (%.0fs)", k, time.time() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out) + "\n")
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
