"""Experiment-level conformal calibration of Track A twin forecasts (protocol v2).

For every held-out experiment the frame-insertion twin (as in
run_digital_twin.py) forecasts from each origin. At every scored pixel
(occupied in the truth or in the forecast) the normalised error
s = |y − μ| / σ is formed, with μ the ensemble mean and σ² = ensemble variance
+ observation-noise variance.

Calibration for experiment k uses the other seven experiments at the same
origin and horizon, each reduced to one score (``digital_twin.calibration``):
``fraction`` (the 90th percentile of s within the experiment) or ``max``. The
conformal quantile is taken across experiments, never across pixels. Seven
calibration experiments support an experiment-level level of at most 7/8; the
90 % level is reported as unsupported. For ``fraction`` at level 7/8 the
statement is: if experiments are exchangeable, a new experiment has at least
90 % of its scored pixels inside μ ± q σ with probability at least 0.875.
Initial geometry differs between experiments, so exchangeability is only
approximate.

Reported alongside, for comparison only: the raw ensemble interval
(q = 1.645) and the pre-v2 pixel-pooled quantile, which treats correlated
pixels as exchangeable and carries no finite-sample guarantee.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import jax
import numpy as np

from digital_twin.calibration import conformal_quantile, experiment_score, max_level
from digital_twin.config import fold_setup, load_config, setup
from digital_twin.twin import DigitalTwin, ReplayStream, TwinConfig, fd_propagator

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("conformal")
ORIGINS = (12, 24, 36, 48)
HORIZONS = (3, 12, 24)  # frames: 1, 4 and 8 h
PIXEL_LEVEL = 0.9    # beta: fraction of a field's pixels to cover
LEVELS = (0.75, 0.875, 0.9)  # experiment-level confidence 1 − alpha


def collect(exps, sim, cfg, k, seed) -> dict:
    tc = cfg["twin"]
    fs = fold_setup(exps, sim, cfg, {k})
    phis, pod, obs_sd = fs.phis, fs.pod, fs.obs_sd
    twin = DigitalTwin(fd_propagator(sim), pod, phis.mean(0), np.asarray(tc["prior_sd_log"]),
                       TwinConfig(n_members=tc["n_members"], obs_sd=obs_sd,
                                  inflation=tc["inflation"], param_jitter=tc["param_jitter"],
                                  seed=seed, state_update="insert"))
    frames = exps[k].density
    stream = ReplayStream(frames)
    twin.initialize(stream.reveal(0), 0)
    out = {}
    for k0 in ORIGINS:
        while twin.time < k0:
            nxt = twin.time + 1
            twin.advance_to(nxt)
            twin.assimilate(stream.reveal(nxt))
        ens = twin.forecast_fields(max(HORIZONS))
        for h in HORIZONS:
            if k0 + h >= frames.shape[0]:
                continue
            mu = ens[:, h - 1].mean(0).ravel()
            sd = np.sqrt(ens[:, h - 1].var(0).ravel() + obs_sd**2)
            y = frames[k0 + h].ravel()  # scoring only
            occ = np.flatnonzero((y > 0) | (mu > 0.1 * obs_sd))  # all scored pixels
            out[f"{k0}_{h}"] = {"y": y[occ], "mu": mu[occ], "sd": sd[occ]}
    return out


def calibrate(store: dict) -> dict:
    exps = sorted(store)
    keys = sorted({key for e in exps for key in store[e]})
    res = {}
    for key in keys:
        rows = []
        for k in exps:
            if key not in store[k]:
                continue
            t = store[k][key]
            err = np.abs(t["y"] - t["mu"])
            cal = [j for j in exps if j != k and key in store[j]]
            row = {"experiment": k, "n_calibration_experiments": len(cal),
                   "raw_coverage": float(np.mean(err <= 1.645 * t["sd"])),
                   "raw_width": float(np.mean(2 * 1.645 * t["sd"]))}
            pooled = np.concatenate([np.abs(store[j][key]["y"] - store[j][key]["mu"])
                                     / store[j][key]["sd"] for j in cal])
            n = pooled.size
            q = float(np.quantile(pooled, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher"))
            row["pixel_pooled_pre_v2"] = {"q": q, "coverage": float(np.mean(err <= q * t["sd"])),
                                          "width": float(np.mean(2 * q * t["sd"]))}
            for kind in ("fraction", "max"):
                scores = [experiment_score(store[j][key]["y"], store[j][key]["mu"],
                                           store[j][key]["sd"], kind, PIXEL_LEVEL) for j in cal]
                own = experiment_score(t["y"], t["mu"], t["sd"], kind, PIXEL_LEVEL)
                for level in LEVELS:
                    q = conformal_quantile(scores, level)
                    name = f"{kind}@{level:g}"
                    if q is None:
                        row[name] = {"supported": False, "max_level": max_level(len(cal))}
                        continue
                    row[name] = {"supported": True, "q": q, "held_out_score": own,
                                 "event_holds": bool(own <= q),
                                 "coverage": float(np.mean(err <= q * t["sd"])),
                                 "width": float(np.mean(2 * q * t["sd"]))}
            rows.append(row)
        res[key] = rows
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/v2/conformal_twin.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    store = {}
    for k in exps:
        store[k] = collect(exps, sim, cfg, k, args.seed)
        log.info("experiment %d collected", k)
    res = calibrate(store)
    for key, rows in res.items():
        o, h = (int(x) for x in key.split("_"))
        f = [r["fraction@0.875"] for r in rows]
        log.info("origin %2d h, horizon %d h: raw cov %.3f | pixel-pooled cov %.3f | "
                 "experiment-level fraction@0.875: event %d/%d, cov %.3f, width %.0f",
                 o // 3, h // 3, np.mean([r["raw_coverage"] for r in rows]),
                 np.mean([r["pixel_pooled_pre_v2"]["coverage"] for r in rows]),
                 sum(x["event_holds"] for x in f), len(f), np.mean([x["coverage"] for x in f]),
                 np.mean([x["width"] for x in f]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"protocol": "v2-experiment-level", "pixel_level": PIXEL_LEVEL,
                                    "levels": LEVELS, "origins": ORIGINS, "horizons": HORIZONS,
                                    "seed": args.seed, "results": res}, indent=1) + "\n")
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
