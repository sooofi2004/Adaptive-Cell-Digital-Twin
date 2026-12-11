"""Train the physics-informed DeepONet on the MDCK training experiments.

Test experiments (configs/mdck.yaml: operator.test_experiments) are excluded
from POD, scaling, parameter fits and training. Writes the trained bundle to
checkpoints/ (not tracked) and the loss history to reports/experiments/.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import jax
import numpy as np

from digital_twin.config import fit_experiment, load_config, setup
from digital_twin.models import deeponet as don
from digital_twin.models import training as tr
from digital_twin.pod import fit_pod

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--steps", type=int, help="override operator.steps (e.g. for a smoke test)")
    p.add_argument("--tag", default="fold_2_7")
    p.add_argument("--w-pde", type=float,
                   help="override operator.w_pde; 0 trains the data-only DeepONet ablation")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    oc = cfg["operator"]
    if args.steps:
        oc["steps"] = args.steps
    if args.w_pde is not None:
        oc["w_pde"] = args.w_pde

    jax.config.update("jax_enable_x64", True)  # parameter fits in double precision
    exps, sim = setup(cfg, ROOT)
    train = {k: e for k, e in exps.items() if k not in oc["test_experiments"]}
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in train.items()}
    jax.config.update("jax_enable_x64", False)

    scale = max(e.density.max() for e in train.values())
    pod = fit_pod(np.concatenate([e.density for e in train.values()]) / scale,
                  rank=cfg["pod"]["rank"])
    logging.info("train %s, POD rank %d captures %.4f of variance", list(train), pod.rank,
                 pod.energy[pod.rank - 1])
    op_cfg = don.OperatorConfig(n_coeffs=pod.rank, width=oc["width"], depth=oc["depth"],
                                latent=oc["latent"])
    t_cfg = tr.TrainConfig(**{k: oc[k] for k in ("horizon_frames", "steps", "lr", "batch_inputs",
                                                 "batch_points", "w_data", "w_ic", "w_pde",
                                                 "seed")})
    bundle = tr.train_operator(train, fits, pod, op_cfg, t_cfg)

    ckpt = ROOT / "checkpoints" / f"operator_{args.tag}.pkl"
    ckpt.parent.mkdir(exist_ok=True)
    with ckpt.open("wb") as f:
        pickle.dump(bundle, f)
    out = ROOT / "reports/experiments" / f"operator_training_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "train_experiments": list(train), "test_experiments": oc["test_experiments"],
        "pod_rank": pod.rank, "pod_energy": float(pod.energy[pod.rank - 1]),
        "theta_fits_physical": {k: np.exp(v).tolist() for k, v in fits.items()},
        "config": oc, "history": bundle.history}, indent=1) + "\n")
    logging.info("saved %s and %s", ckpt, out)


if __name__ == "__main__":
    main()
