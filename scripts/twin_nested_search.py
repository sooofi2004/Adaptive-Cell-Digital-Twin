"""Nested, staged selection of twin settings and outer comparison (Track A, Phase 3).

For each outer test experiment k, settings are chosen on the seven training
experiments only: each inner validation experiment v is forecast by a twin whose prior,
POD and noise level come from the six experiments other than k and v. Candidates and
the staged rule are in configs/phase3_twin_search.yaml; the metric is the primary
metric of configs/track_a_protocol.yaml.

The selected settings ("improved twin"), the reference twin (configs/mdck.yaml), the
state-only EnKF and the state + parameter EnKF are then run on k with every outer
seed, and scored with RMSE, MAE, relative L2, front distance and raw ensemble 90 %
interval coverage and width. Fold files are written as they finish; inner scores are
cached in the output folder so a run can resume.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import jax
import numpy as np
import yaml

from digital_twin.config import fit_experiment, load_config, setup
from digital_twin.experiments import score_forecast
from digital_twin.nested import make_twin, settings_key, twin_replay, twin_settings

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("twin_search")
OUTER_METHODS = {"twin_reference": {}, "enkf_state": {"mode": "hybrid", "update": "none"},
                 "enkf_state_params": {"mode": "hybrid"}}


def primary(ens_by_origin: dict, frames: np.ndarray) -> float:
    return float(np.mean([np.mean(np.sqrt(np.mean((e.mean(0) - frames[o + 1:]) ** 2,
                                                  axis=(1, 2))))
                          for o, e in ens_by_origin.items()]))


class Inner:
    """Memoised inner-validation scores, persisted to disk."""

    def __init__(self, path: Path, sim, exps, cfg, fits, origins, seed):
        self.path, self.sim, self.exps, self.cfg, self.fits = path, sim, exps, cfg, fits
        self.origins, self.seed = origins, seed
        self.cache = json.loads(path.read_text()) if path.exists() else {}

    def score(self, k: int, overrides: dict) -> float:
        s = twin_settings(self.cfg, overrides)
        vals = []
        for v in sorted(self.exps):
            if v == k:
                continue
            key = f"{k}|{v}|{settings_key(s)}"
            if key not in self.cache:
                twin, _ = make_twin(self.sim, self.exps, self.cfg, self.fits, {k, v}, s,
                                    self.seed)
                ens = twin_replay(twin, self.exps[v].density, self.origins, s["assim_every"])
                self.cache[key] = primary(ens, self.exps[v].density)
            vals.append(self.cache[key])
        return float(np.mean(vals))

    def save(self):
        self.path.write_text(json.dumps(self.cache) + "\n")


def select(inner: Inner, k: int, stage1: dict, max_add: int) -> tuple[dict, dict]:
    ref = inner.score(k, {})
    s1 = {name: inner.score(k, ov) for name, ov in stage1.items()}
    better = sorted((n for n in s1 if s1[n] < ref), key=s1.get)
    trace = {"reference": ref, "stage1": s1, "stage2": []}
    if not better:
        return {}, {**trace, "selected": "reference", "selected_score": ref}
    current, cur_score, names = dict(stage1[better[0]]), s1[better[0]], [better[0]]
    for name in better[1:]:
        if len(names) - 1 >= max_add:
            break
        ov = stage1[name]
        if set(ov) & set(current):  # same factor already set
            continue
        trial = {**current, **ov}
        sc = inner.score(k, trial)
        trace["stage2"].append({"add": name, "score": sc, "accepted": sc < cur_score})
        if sc < cur_score:
            current, cur_score = trial, sc
            names.append(name)
    return current, {**trace, "selected": "+".join(names), "selected_score": cur_score}


def outer_scores(sim, exps, cfg, fits, k, overrides, seed, origins) -> dict:
    s = twin_settings(cfg, overrides)
    t0 = time.perf_counter()
    twin, fs = make_twin(sim, exps, cfg, fits, {k}, s, seed)
    ens = twin_replay(twin, exps[k].density, origins, s["assim_every"])
    rng = np.random.default_rng(seed)
    frames = exps[k].density
    res = {int(o): score_forecast(e, frames[o + 1:], fs.obs_sd, exps[k].dx_um,
                                  cfg["evaluation"]["front_threshold"], rng)
           for o, e in ens.items()}
    return {"origins": res, "seconds": time.perf_counter() - t0, "settings": s}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=ROOT / "configs/track_a_protocol.yaml")
    p.add_argument("--search", type=Path, default=ROOT / "configs/phase3_twin_search.yaml")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports/experiments/phase3/twin_search")
    p.add_argument("--folds", type=int, nargs="*")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    proto = yaml.safe_load(args.protocol.read_text())
    search = yaml.safe_load(args.search.read_text())
    cfg = load_config(ROOT / proto["model_config"])
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in exps.items()}
    origins = proto["origins"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inner = Inner(args.out_dir / "inner_cache.json", sim, exps, cfg, fits, origins,
                  search["inner_seed"])
    for k in args.folds or sorted(exps):
        path = args.out_dir / f"fold_{k}.json"
        if path.exists():
            continue
        t0 = time.time()
        overrides, trace = select(inner, k, search["stage1"], search["stage2"]["max_additions"])
        inner.save()
        rec = {"experiment": k, "geometry": exps[k].geometry, "selected_overrides": overrides,
               "selection": trace, "methods": {}}
        for seed in search["outer_seeds"]:
            rec["methods"][f"twin_improved@{seed}"] = outer_scores(sim, exps, cfg, fits, k,
                                                                    overrides, seed, origins)
            for name, ov in OUTER_METHODS.items():
                rec["methods"][f"{name}@{seed}"] = outer_scores(sim, exps, cfg, fits, k, ov,
                                                                seed, origins)
        path.write_text(json.dumps(rec) + "\n")
        log.info("fold %d (%.0fs): selected %s (inner %.1f vs reference %.1f)", k,
                 time.time() - t0, trace["selected"], trace["selected_score"],
                 trace["reference"])


if __name__ == "__main__":
    main()
