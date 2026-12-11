"""Twin + geometry-conditioned discrepancy correction, leave-one-experiment-out (Track A).

The frame-insertion twin (parameter EnKF) produces ensemble-mean forecasts
from each origin. A ridge correction on local forecast features
(``digital_twin.discrepancy``) is trained on the residuals of twin forecasts
of the training experiments with the same initial geometry. To avoid leakage,
those training twins use a parameter prior that excludes the held-out
experiment as well as themselves. Compared on the held-out experiment:
offline Fisher–KPP, offline + correction, twin, twin + correction.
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
from digital_twin.discrepancy import features, fit_ridge, select_lambda
from digital_twin.pod import fit_pod
from digital_twin.twin import DigitalTwin, ReplayStream, TwinConfig, fd_propagator

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("twin-discrepancy")
TRAIN_ORIGINS = tuple(range(0, 70, 6))
PIX = 150
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def twin_forecasts(exps, sim, cfg, fits, k, exclude, origins) -> dict[int, np.ndarray]:
    """Ensemble-mean forecasts (to the last frame) from each origin for experiment k.

    Prior, POD and noise level come from experiments not in ``exclude`` ∪ {k}.
    """
    tc = cfg["twin"]
    others = [j for j in exps if j != k and j not in exclude]
    phis = np.stack([fits[j] for j in others])
    pod = fit_pod(np.concatenate([exps[j].density for j in others]), rank=tc["pod_rank"])
    obs_sd = float(np.mean([metrics.noise_sd_estimate(exps[j].density) for j in others]))
    twin = DigitalTwin(fd_propagator(sim), pod, phis.mean(0), np.asarray(tc["prior_sd_log"]),
                       TwinConfig(n_members=tc["n_members"], obs_sd=obs_sd,
                                  inflation=tc["inflation"], param_jitter=tc["param_jitter"],
                                  seed=tc["seed"], state_update="insert"))
    frames = exps[k].density
    stream = ReplayStream(frames)
    twin.initialize(stream.reveal(0), 0)
    out = {}
    for o in sorted(origins):
        while twin.time < o:
            twin.advance_to(twin.time + 1)
            twin.assimilate(stream.reveal(twin.time))
        out[o] = twin.forecast_fields(frames.shape[0] - 1 - o).mean(0)
    return out


def residual_block(exp, fc: dict, dt, dx, scale, rng):
    xs, ys = [], []
    for o, f in fc.items():
        for h in range(f.shape[0]):
            idx = rng.choice(f[h].size, PIX, replace=False)
            xs.append(features(f[h], (h + 1) * dt, dx, scale)[idx])
            ys.append((exp.density[o + h + 1] - f[h]).ravel()[idx])
    return np.concatenate(xs), np.concatenate(ys)


def corrected(f, model, dt, dx, scale):
    return np.stack([np.maximum(f[h] + model.predict(features(f[h], (h + 1) * dt, dx, scale))
                                .reshape(f[h].shape), 0.0) for h in range(f.shape[0])])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/twin_discrepancy.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    e0 = next(iter(exps.values()))
    dx, dt = e0.dx_um, e0.dt_h
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in exps.items()}
    origins = cfg["evaluation"]["origins"]
    rng = np.random.default_rng(0)
    out = {"folds": {}}
    for k in exps:
        train = [j for j in exps if j != k]
        same = [j for j in train if exps[j].geometry == exps[k].geometry]
        scale = float(max(exps[j].density.max() for j in train))
        phi = np.mean([fits[j] for j in train], axis=0)
        # offline correction (as evaluate_discrepancy.py --by-geometry)
        off_blocks = []
        for j in same:
            d = exps[j].density
            fc = {o: np.asarray(sim(d[o], phi, d.shape[0] - 1 - o)) for o in TRAIN_ORIGINS}
            off_blocks.append(residual_block(exps[j], fc, dt, dx, scale, rng))
        # twin correction: training twins exclude k from their prior
        tw_blocks = [residual_block(exps[j], twin_forecasts(exps, sim, cfg, fits, j, {k},
                                                            TRAIN_ORIGINS), dt, dx, scale, rng)
                     for j in same]
        models = {}
        for name, blocks in (("offline", off_blocks), ("twin", tw_blocks)):
            lam, _ = select_lambda(blocks, LAMS, scale)
            models[name] = fit_ridge(np.concatenate([b[0] for b in blocks]),
                                     np.concatenate([b[1] for b in blocks]), lam, scale)
        d = exps[k].density
        tw = twin_forecasts(exps, sim, cfg, fits, k, set(), origins)
        res = {}
        for o in origins:
            off = np.asarray(sim(d[o], phi, d.shape[0] - 1 - o))
            preds = {"offline_pde": off,
                     "offline_corrected": corrected(off, models["offline"], dt, dx, scale),
                     "twin": tw[o], "twin_corrected": corrected(tw[o], models["twin"], dt, dx,
                                                                scale)}
            truth = d[o + 1:]
            res[int(o)] = {m: [metrics.rmse(v[h], truth[h]) for h in range(len(truth))]
                           for m, v in preds.items()}
        out["folds"][int(k)] = {"geometry": exps[k].geometry, "origins": res,
                                "lambda": {n: m.lam for n, m in models.items()}}
        log.info("exp %d: %s", k, {m: round(float(np.mean([np.mean(r[m]) for r in res.values()])),
                                            1) for m in next(iter(res.values()))})
        args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
