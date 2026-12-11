"""Nested, cross-fitted evaluation of the discrepancy correction for a Track A forecaster.

Given held-out experiments ``held`` (the outer test experiment, or every experiment
an operator was trained without) and the remaining training experiments T:

* inner loop: each v in T is a validation experiment. Residual blocks for j in
  T ∖ {v} come from forecasts whose training-side quantities exclude
  ``held ∪ {v, j}`` (``discrepancy.crossfit_plan``); v is forecast excluding
  ``held ∪ {v}``. Candidates (no correction, pooled ridge, geometry-conditioned
  ridge, each ridge over a penalty grid) are ranked by the mean over v of the
  validation primary metric.
* outer fit: blocks for j in T exclude ``held ∪ {j}``; the test experiment is
  forecast excluding ``held``. The selected candidate, and each strategy with its own
  inner-selected penalty, are fitted once and scored once on the test experiment.

A forecaster provides ``name`` and ``run(k, exclude, origins) -> {origin: (H, ny, nx)}``
(point forecasts to the last frame); ``exclude`` always contains k. Residual blocks
can be cached on disk, keyed by forecaster, experiment, exclusion set, pixel count and
sampling seed, so outer folds that share an exclusion set reuse them and an
interrupted run can resume.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .config import fold_setup
from .discrepancy import crossfit_plan, features, fit_ridge, mean_prior
from .experiments import score_point
from .twin import DigitalTwin, ReplayStream, TwinConfig, fd_propagator

SCALE = 1.0e4  # cells mm⁻²; predictions do not depend on it (see digital_twin.discrepancy)


class OfflineForecaster:
    """Fisher–KPP from the origin frame with the mean log-parameters of non-excluded fits."""

    name = "offline"

    def __init__(self, sim, exps: dict, fits: dict):
        self.sim, self.exps, self.fits = sim, exps, fits

    def run(self, k, exclude, origins):
        if k not in exclude:
            raise ValueError("the forecast experiment must be excluded from its own prior")
        d, phi = self.exps[k].density, mean_prior(self.fits, exclude)
        return {o: np.asarray(self.sim(d[o], phi, d.shape[0] - 1 - o)) for o in origins}


class TwinForecaster:
    """Ensemble mean of the frame-insertion twin; prior, POD and noise exclude ``exclude``."""

    name = "twin"

    def __init__(self, sim, exps: dict, cfg: dict, fits: dict):
        self.sim, self.exps, self.cfg, self.fits = sim, exps, cfg, fits

    def run(self, k, exclude, origins):
        if k not in exclude:
            raise ValueError("the forecast experiment must be excluded from its own fold setup")
        tc = self.cfg["twin"]
        fs = fold_setup(self.exps, self.sim, self.cfg, set(exclude), self.fits)
        twin = DigitalTwin(fd_propagator(self.sim), fs.pod, fs.phis.mean(0),
                           np.asarray(tc["prior_sd_log"]),
                           TwinConfig(n_members=tc["n_members"], obs_sd=fs.obs_sd,
                                      inflation=tc["inflation"], param_jitter=tc["param_jitter"],
                                      seed=tc["seed"], state_update="insert"))
        frames = self.exps[k].density
        stream = ReplayStream(frames)
        twin.initialize(stream.reveal(0), 0)
        out = {}
        for o in sorted(origins):
            while twin.time < o:
                twin.advance_to(twin.time + 1)
                twin.assimilate(stream.reveal(twin.time))
            out[o] = twin.forecast_fields(frames.shape[0] - 1 - o).mean(0)
        return out


def residual_block(fc, exps, j, exclude, train_origins, *, dt, dx, pix, seed,
                   cache_dir: Path | None = None):
    """Residuals (observed − forecast) and features at sampled pixels for experiment j."""
    if j not in exclude:
        raise ValueError("cross-fitting requires the block's own experiment to be excluded")
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / (f"{fc.name}_j{j}_x{'-'.join(map(str, sorted(exclude)))}"
                                  f"_p{pix}_s{seed}.npz")
        if path.exists():
            z = np.load(path)
            return z["x"], z["y"]
    rng = np.random.default_rng([seed, j, *sorted(exclude)])
    d, xs, ys = exps[j].density, [], []
    for o, f in fc.run(j, exclude, train_origins).items():
        for h in range(f.shape[0]):
            idx = rng.choice(d[0].size, pix, replace=False)
            xs.append(features(f[h], (h + 1) * dt, dx, SCALE)[idx])
            ys.append((d[o + h + 1] - f[h]).ravel()[idx])
    x, y = np.concatenate(xs), np.concatenate(ys)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, x=x, y=y)
    return x, y


def _target(fc, exps, k, exclude, origins, dt, dx):
    d, out = exps[k].density, {}
    for o, f in fc.run(k, exclude, origins).items():
        out[o] = (f, [features(f[h], (h + 1) * dt, dx, SCALE) for h in range(f.shape[0])],
                  d[o + 1:])
    return out


def _corrected(target, model):
    out = {}
    for o, (f, xs, _) in target.items():
        out[o] = f if model is None else np.stack(
            [np.maximum(f[h] + model.predict(xs[h]).reshape(f[h].shape), 0.0)
             for h in range(f.shape[0])])
    return out


def primary_rmse(target, model) -> float:
    """Mean over origins of the mean RMSE over the remaining horizons."""
    pred = _corrected(target, model)
    return float(np.mean([np.mean(np.sqrt(np.mean((pred[o] - truth) ** 2, axis=(1, 2))))
                          for o, (_, _, truth) in target.items()]))


def _members(strategy, ids, exps, geometry):
    return [j for j in ids if strategy == "pooled" or exps[j].geometry == geometry]


def _fit(blocks, ids, lam):
    return fit_ridge(np.concatenate([blocks[j][0] for j in ids]),
                     np.concatenate([blocks[j][1] for j in ids]), lam, SCALE)


def nested_fold(fc, exps, k, held, origins, *, train_origins, lams, strategies, dt, dx, pix,
                seed, front_threshold, cache_dir=None) -> dict:
    """Nested selection and outer test of the correction for test experiment k ∈ held."""
    held = frozenset(held)
    if k not in held:
        raise ValueError("the test experiment must be held out")
    T = [j for j in sorted(exps) if j not in held]
    blk = dict(dt=dt, dx=dx, pix=pix, seed=seed, cache_dir=cache_dir)
    cands = ["none"] + [f"{s}:{lam:g}" for s in strategies for lam in lams]
    val = {}
    for v in T:
        plan = crossfit_plan(T, held | {v})
        blocks = {j: residual_block(fc, exps, j, ex, train_origins, **blk)
                  for j, ex in plan.items()}
        tgt = _target(fc, exps, v, held | {v}, origins, dt, dx)
        row = {"none": primary_rmse(tgt, None)}
        for s in strategies:
            use = _members(s, plan, exps, exps[v].geometry)
            for lam in lams:
                row[f"{s}:{lam:g}"] = primary_rmse(tgt, _fit(blocks, use, lam))
        val[v] = row
    mean_val = {c: float(np.mean([val[v][c] for v in T])) for c in cands}
    selected = min(mean_val, key=mean_val.get)
    best = {s: min((c for c in cands if c.startswith(s + ":")), key=mean_val.get)
            for s in strategies}

    plan = crossfit_plan(T, held)
    blocks = {j: residual_block(fc, exps, j, ex, train_origins, **blk) for j, ex in plan.items()}
    tgt = _target(fc, exps, k, held, origins, dt, dx)
    models = {"none": None}
    for s in strategies:
        models[s] = _fit(blocks, _members(s, plan, exps, exps[k].geometry),
                         float(best[s].split(":")[1]))
    models["selected"] = models[selected.split(":")[0]]
    scores = {}
    for m, model in models.items():
        pred = _corrected(tgt, model)
        scores[m] = {int(o): score_point(pred[o], truth, dx, front_threshold)
                     for o, (_, _, truth) in tgt.items()}
    return {"held": sorted(held), "train": T, "selected": selected, "best_lambda": best,
            "inner_mean": mean_val, "inner_per_validation": {int(v): val[v] for v in T},
            "inner_winner_counts": dict(Counter(min(val[v], key=val[v].get).split(":")[0]
                                                for v in T)),
            "scores": scores}
