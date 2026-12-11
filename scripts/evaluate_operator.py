"""Offline evaluation of a trained PI-DeepONet bundle on its held-out experiments.

From each origin, using the prior-mean parameters of the training experiments:
  * direct forecasts at horizons 1..H (H = trained horizon),
  * one-frame autoregressive rollouts to the same horizons,
  * block-autoregressive rollouts (blocks of H) to the last frame,
compared with the finite-difference Fisher–KPP solver and persistence.
Also reports whether the operator's forecasts respond to parameter changes
like the solver does, and inference latency.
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
from digital_twin.config import load_config, setup
from digital_twin.twin import fd_propagator, operator_propagator

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("operator-eval")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--tag", default="fold_2_7")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    with (ROOT / f"checkpoints/operator_{args.tag}.pkl").open("rb") as f:
        bundle = pickle.load(f)
    rec = json.loads((ROOT / f"reports/experiments/operator_training_{args.tag}.json").read_text())
    phi = np.log(np.array(list(rec["theta_fits_physical"].values()))).mean(0)
    H = bundle.horizon_frames
    op, fd = operator_propagator(bundle), fd_propagator(sim)

    def op_one_step(u0, n):
        out, cur = [], u0
        for _ in range(n):
            cur = op(cur, phi[None], 1)[:, 0]
            out.append(cur)
        return np.stack(out, 1)

    out = {"phi_prior_physical": np.exp(phi).tolist(), "horizon_frames": H, "experiments": {}}
    for k in rec["test_experiments"]:
        frames = exps[k].density
        res = {}
        for o in cfg["evaluation"]["origins"]:
            u0 = frames[o][None]
            n_all = frames.shape[0] - 1 - o
            truth = frames[o + 1:]
            t0 = time.perf_counter()
            direct = op(u0, phi[None], min(H, n_all))[0]
            t_op = time.perf_counter() - t0
            t0 = time.perf_counter()
            fd_all = fd(u0, phi[None], n_all)[0]
            t_fd = time.perf_counter() - t0
            onestep = op_one_step(u0, min(H, n_all))[0]
            block = op(u0, phi[None], n_all)[0]  # chains direct blocks of H frames
            res[int(o)] = {
                "direct_rmse": [metrics.rmse(direct[h], truth[h]) for h in range(len(direct))],
                "onestep_ar_rmse": [metrics.rmse(onestep[h], truth[h])
                                    for h in range(len(onestep))],
                "block_ar_rmse": [metrics.rmse(block[h], truth[h]) for h in range(n_all)],
                "fd_rmse": [metrics.rmse(fd_all[h], truth[h]) for h in range(n_all)],
                "persistence_rmse": [metrics.rmse(frames[o], truth[h]) for h in range(n_all)],
                "op_vs_fd_rmse": [metrics.rmse(block[h], fd_all[h]) for h in range(n_all)],
                "latency_s": {"operator_direct": t_op, "fd_full_rollout": t_fd},
            }
            log.info("exp %d origin %d: h=%d rmse op %.0f  1-step AR %.0f  FD %.0f  persist %.0f",
                     k, o, H, res[o]["direct_rmse"][-1], res[o]["onestep_ar_rmse"][-1],
                     res[o]["fd_rmse"][H - 1], res[o]["persistence_rmse"][H - 1])
        # parameter sensitivity: change of the H-frame forecast when each parameter doubles
        o = cfg["evaluation"]["origins"][1]
        u0 = frames[o][None]
        sens = {}
        for i, name in enumerate(("D", "r", "K")):
            d = np.zeros(3)
            d[i] = np.log(2.0)
            dop = op(u0, (phi + d)[None], H)[0, -1] - op(u0, phi[None], H)[0, -1]
            dfd = fd(u0, (phi + d)[None], H)[0, -1] - fd(u0, phi[None], H)[0, -1]
            sens[name] = {"corr": float(np.corrcoef(dop.ravel(), dfd.ravel())[0, 1]),
                          "norm_ratio_op_over_fd": float(np.linalg.norm(dop)
                                                         / np.linalg.norm(dfd))}
        res[f"parameter_sensitivity_origin_{o}"] = sens
        log.info("exp %d sensitivity to doubling each parameter: %s", k, sens)
        out["experiments"][int(k)] = res
    path = ROOT / f"reports/experiments/operator_eval_{args.tag}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
