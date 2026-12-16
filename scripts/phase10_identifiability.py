"""Phase 10 identifiability of (D, r, K) on the real MDCK experiments.

For each experiment separately (each fit uses only that experiment's frames):

  windows    sliding and growing window fits from the recorded frame at the window start:
             estimates, naive (independent-pixel) and cluster-robust uncertainty,
             correlations, conditioning in (log D, log r, log K) and front coordinates
  profiles   least-squares profiles over each front coordinate ([0, 24] and [0, 76])
  bootstrap  moving-block residual bootstrap (whole frames, blocks of 4) for experiments
             1 and 3, window [0, 24], to check the robust standard errors
  loo_fits   past [o-12, o] and future [o, 76] window fits for every protocol origin,
             used by the leave-one-out prior (fold-specific aggregation excludes the
             held-out experiment)

    PYTHONPATH=src python scripts/phase10_identifiability.py --part PART
    (PART: windows, profiles, bootstrap, loo_fits)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import jax
import numpy as np
import yaml

from digital_twin import config as dtc
from digital_twin.metrics import noise_sd_estimate
from digital_twin.param_estimation import (
    WindowObs,
    fit_window,
    gated_update,
    phi_to_psi,
    profile_psi,
)

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/phase10/real"


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def full_window(frames, s, o):
    n = frames[0].size
    return WindowObs(frames[s], list(range(1, o - s + 1)), [np.arange(n)] * (o - s),
                     [frames[k].ravel() for k in range(s + 1, o + 1)])


def setup(p10):
    cfg = dtc.load_config(ROOT / p10["model_config"])
    exps, sim = dtc.setup(cfg, ROOT)
    ph = cfg["physics"]
    bounds = (np.log(ph["fit_lower"]), np.log(ph["fit_upper"]))
    return cfg, exps, sim, bounds


def fit(sim, frames, s, o, sigma, bounds, est, prior_m, prior_sd, seed=0):
    return fit_window(sim, full_window(frames, s, o), sigma, prior_m, prior_sd, bounds=bounds,
                      weak=est["weak_prior_multiplier"], starts=tuple(est["starts"]),
                      tile=est["cluster_tile_pixels"], seed=seed)


def part_windows(args, p10, cfg, exps, sim, bounds):
    est, ri = p10["estimator"], p10["real_identifiability"]
    pm = np.log(cfg["physics"]["fit_init"])
    psd = np.full(3, 0.5)
    out = {"commit": commit(), "experiments": {},
           "prior_for_regularisation": {"mean": pm.tolist(), "sd": psd.tolist()}}
    for k, e in sorted(exps.items()):
        sigma = noise_sd_estimate(e.density)
        recs = {}
        for kind in ("sliding_windows", "growing_windows"):
            for s, o in ri[kind]:
                t0 = time.time()
                f = fit(sim, e.density, s, o, sigma, bounds, est, pm, psd)
                post = gated_update(f.phi, f.info_robust_phi, pm, np.diag(psd**2),
                                    est["informed_lambda_min"])
                recs[f"{s}-{o}"] = {**f.summary(), "kind": kind, "seconds": time.time() - t0,
                                    "informed_rank_vs_sd0.5": post.rank,
                                    "lambda_vs_sd0.5": post.lam.tolist()}
        out["experiments"][k] = {"geometry": e.geometry, "noise_sd": sigma, "windows": recs}
        print(k, {w: np.round(r["phi"], 3).tolist() for w, r in recs.items()}, flush=True)
    (args.out_dir / "windows.json").write_text(json.dumps(out, indent=1))


def part_profiles(args, p10, cfg, exps, sim, bounds):
    ri = p10["real_identifiability"]
    win = json.loads((args.out_dir / "windows.json").read_text())
    half = ri["profile_grid_halfwidth"]
    out = {"commit": commit(), "experiments": {}}
    for k, e in sorted(exps.items()):
        sigma = win["experiments"][str(k)]["noise_sd"]
        recs = {}
        for s, o in ([0, 24], [0, 76]):
            w = win["experiments"][str(k)]["windows"][f"{s}-{o}"]
            phi_hat = np.asarray(w["phi"])
            psi_hat = phi_to_psi(phi_hat)
            wo = full_window(e.density, s, o)
            prof = {}
            for i in range(3):
                grid = psi_hat[i] + np.linspace(-half, half, 13)
                cost = profile_psi(sim, wo, sigma, phi_hat, i, grid)
                prof[i] = {"grid": grid.tolist(), "cost": cost.tolist()}
            recs[f"{s}-{o}"] = {"psi_hat": psi_hat.tolist(), "cost_hat": w["cost"],
                                "sigma_hat": w["sigma_hat"], "noise_sd": sigma,
                                "naive_sd_psi": w["naive"]["sd_psi"],
                                "robust_sd_psi": w["robust"]["sd_psi"], "profiles": prof}
        out["experiments"][k] = recs
        print("profiles", k, flush=True)
    (args.out_dir / "profiles.json").write_text(json.dumps(out))


def part_bootstrap(args, p10, cfg, exps, sim, bounds):
    est, bs = p10["estimator"], p10["real_identifiability"]["block_bootstrap"]
    pm = np.log(cfg["physics"]["fit_init"])
    psd = np.full(3, 0.5)
    s, o = bs["window"]
    out = {"commit": commit(), "config": bs, "experiments": {}}
    for k in bs["experiments"]:
        d = exps[k].density
        sigma = noise_sd_estimate(d)
        f0 = fit(sim, d, s, o, sigma, bounds, est, pm, psd)
        pred = np.concatenate([d[s][None], np.asarray(sim(d[s], f0.phi, o - s))])
        resid = d[s:o + 1] - pred                         # frame 0 of the window has 0 residual
        T = o - s
        rng = np.random.default_rng([k, 5])
        blocks = [list(range(a, min(a + bs["block_frames"], T + 1)))
                  for a in range(1, T + 1, bs["block_frames"])]
        ests = []
        for _ in range(bs["replicates"]):
            # moving-block bootstrap of whole residual frames (keeps spatial correlation and
            # within-block temporal correlation)
            starts = rng.integers(1, T - bs["block_frames"] + 2, size=len(blocks))
            new = pred.copy()
            for blk, st in zip(blocks, starts, strict=True):
                src = list(range(st, st + len(blk)))
                new[blk] = pred[blk] + resid[src]
            new = np.maximum(new, 0.0)
            fb = fit(sim, new, 0, T, sigma, bounds, est, pm, psd)
            ests.append(fb.phi)
        ests = np.asarray(ests)
        out["experiments"][k] = {
            "phi_hat": f0.phi.tolist(), "bootstrap_phi": ests.tolist(),
            "bootstrap_sd_phi": ests.std(0, ddof=1).tolist(),
            "bootstrap_sd_psi": np.asarray([phi_to_psi(x) for x in ests]).std(0, ddof=1).tolist(),
            "naive_sd_phi": np.sqrt(np.diag(f0.cov_naive_phi)).tolist(),
            "robust_sd_phi": np.sqrt(np.diag(f0.cov_robust_phi)).tolist(),
            "naive_sd_psi": f0.summary()["naive"]["sd_psi"],
            "robust_sd_psi": f0.summary()["robust"]["sd_psi"]}
        print("bootstrap", k, out["experiments"][k]["bootstrap_sd_phi"],
              out["experiments"][k]["robust_sd_phi"], out["experiments"][k]["naive_sd_phi"],
              flush=True)
    (args.out_dir / "bootstrap.json").write_text(json.dumps(out, indent=1))


def part_loo_fits(args, p10, cfg, exps, sim, bounds):
    est = p10["estimator"]
    proto = yaml.safe_load((ROOT / p10["protocol_config"]).read_text())
    W = est["window_frames"]
    pm = np.log(cfg["physics"]["fit_init"])
    psd = np.full(3, 0.5)
    out = {"commit": commit(), "window_frames": W, "experiments": {}}
    for k, e in sorted(exps.items()):
        sigma = noise_sd_estimate(e.density)
        last = e.density.shape[0] - 1
        recs = {}
        for o in proto["origins"]:
            for name, (s, t) in (("past", (max(0, o - W), o)), ("future", (o, last))):
                f = fit(sim, e.density, s, t, sigma, bounds, est, pm, psd)
                recs[f"{name}_{o}"] = {"window": [s, t], "phi": f.phi.tolist(),
                                       "psi": f.psi.tolist(),
                                       "robust_sd_psi": f.summary()["robust"]["sd_psi"]}
        out["experiments"][k] = recs
        print("loo_fits", k, flush=True)
    (args.out_dir / "loo_window_fits.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True,
                   choices=["windows", "profiles", "bootstrap", "loo_fits"])
    p.add_argument("--config", type=Path,
                   default=ROOT / "configs/phase10_parameter_estimation.yaml")
    p.add_argument("--out-dir", type=Path, default=OUT)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p10 = yaml.safe_load(args.config.read_text())
    cfg, exps, sim, bounds = setup(p10)
    {"windows": part_windows, "profiles": part_profiles, "bootstrap": part_bootstrap,
     "loo_fits": part_loo_fits}[args.part](args, p10, cfg, exps, sim, bounds)


if __name__ == "__main__":
    main()
