"""Cross-experiment conformal calibration of Track A twin forecasts.

For every held-out experiment the frame-insertion twin (as in
run_digital_twin.py) forecasts from each origin. At sampled occupied pixels
the normalised score s = |y − μ| / σ is stored, with μ the ensemble mean and
σ² = ensemble variance + observation-noise variance.

Calibration for experiment k uses only the scores of the other seven
experiments at the same origin and horizon: q = the ⌈(n + 1)·0.9⌉/n empirical
quantile, interval μ ± q σ. The raw ensemble interval (q = 1.645, Gaussian)
is reported alongside. Pixels within one field are correlated, so the
exchangeable units are experiments; with eight of them the usual finite-sample
coverage guarantee does not hold at pixel level, and coverage is reported as
measured.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import jax
import numpy as np

from digital_twin.config import fold_setup, load_config, setup
from digital_twin.twin import DigitalTwin, ReplayStream, TwinConfig, fd_propagator

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("conformal")
ORIGINS = (12, 24, 36, 48)
HORIZONS = (3, 12, 24)  # frames: 1, 4 and 8 h
PIXELS = 1500
LEVEL = 0.9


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
    rng = np.random.default_rng(seed + k)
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
            occ = np.flatnonzero((y > 0) | (mu > 0.1 * obs_sd))
            idx = rng.choice(occ, min(PIXELS, occ.size), replace=False)
            out[f"{k0}_{h}"] = {"y": y[idx].tolist(), "mu": mu[idx].tolist(),
                                "sd": sd[idx].tolist()}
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
            test = {v: np.asarray(store[k][key][v]) for v in ("y", "mu", "sd")}
            cal = np.concatenate([np.abs(np.asarray(store[j][key]["y"])
                                         - np.asarray(store[j][key]["mu"]))
                                  / np.asarray(store[j][key]["sd"])
                                  for j in exps if j != k and key in store[j]])
            n = cal.size
            q = np.quantile(cal, min(1.0, np.ceil((n + 1) * LEVEL) / n), method="higher")
            err = np.abs(test["y"] - test["mu"])
            rows.append({"experiment": k, "q": float(q),
                         "conformal_coverage": float(np.mean(err <= q * test["sd"])),
                         "conformal_width": float(np.mean(2 * q * test["sd"])),
                         "raw_coverage": float(np.mean(err <= 1.645 * test["sd"])),
                         "raw_width": float(np.mean(2 * 1.645 * test["sd"]))})
        res[key] = rows
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/mdck.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/conformal_twin.json")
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
        log.info("origin %2d h, horizon %d h: raw coverage %.3f (width %.0f) -> conformal %.3f "
                 "(width %.0f)", o // 3, h // 3, np.mean([r["raw_coverage"] for r in rows]),
                 np.mean([r["raw_width"] for r in rows]),
                 np.mean([r["conformal_coverage"] for r in rows]),
                 np.mean([r["conformal_width"] for r in rows]))
    args.out.write_text(json.dumps({"level": LEVEL, "origins": ORIGINS, "horizons": HORIZONS,
                                    "pixels_per_cell": PIXELS, "seed": args.seed,
                                    "results": res}, indent=1) + "\n")
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
