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


UPDATE_MASKS = {"all": (True, True, True), "none": (False, False, False),
                "rK": (False, True, True)}


def twin_settings(cfg: dict, overrides: dict | None = None) -> dict:
    """Twin settings: configs/mdck.yaml values (frame insertion, all parameters updated,
    every frame assimilated) with ``overrides`` applied."""
    tc = cfg["twin"]
    s = {"mode": "insert", "update": "all", "obs_mult": 1.0, "jitter": tc["param_jitter"],
         "prior_mult": 1.0, "assim_every": 1, "n_members": tc["n_members"],
         "inflation": tc["inflation"], "pod_rank": tc["pod_rank"]}
    unknown = set(overrides or {}) - set(s)
    if unknown:
        raise ValueError(f"unknown twin settings {sorted(unknown)}")
    return {**s, **(overrides or {})}


def settings_key(s: dict) -> str:
    return "-".join(f"{k}={s[k]}" for k in sorted(s))


def make_twin(sim, exps, cfg, fits, exclude, s: dict, seed: int, record: bool = False):
    """Build the twin for settings ``s``; prior, POD and noise level exclude ``exclude``."""
    tc = cfg["twin"]
    fcfg = {**cfg, "twin": {**tc, "pod_rank": s["pod_rank"]}}
    fs = fold_setup(exps, sim, fcfg, set(exclude), fits)
    mask = UPDATE_MASKS[s["update"]]
    twin = DigitalTwin(fd_propagator(sim), fs.pod, fs.phis.mean(0),
                       np.asarray(tc["prior_sd_log"]) * s["prior_mult"],
                       TwinConfig(n_members=s["n_members"], obs_sd=fs.obs_sd * s["obs_mult"],
                                  inflation=s["inflation"],
                                  param_jitter=s["jitter"] if any(mask) else 0.0,
                                  seed=seed, state_update=s["mode"], update_mask=mask,
                                  record=record),
                       update_params=any(mask))
    return twin, fs


def twin_replay(twin, frames, origins, every: int = 1) -> dict:
    """Assimilate every ``every``-th frame chronologically; ensemble forecast to the last
    frame from each origin (from the last analysis if the origin is not one)."""
    stream = ReplayStream(frames)
    twin.initialize(stream.reveal(0), 0)
    out, n_t = {}, frames.shape[0]
    for o in sorted(origins):
        for k in range(twin.time + 1, o + 1):
            if k % every == 0:
                twin.advance_to(k)
                twin.assimilate(stream.reveal(k))
        gap = o - twin.time
        out[o] = twin.forecast_fields(n_t - 1 - o + gap)[:, gap:]
    return out


class TwinForecaster:
    """Ensemble mean of the twin with ``settings``; prior, POD and noise exclude ``exclude``."""

    def __init__(self, sim, exps: dict, cfg: dict, fits: dict, overrides: dict | None = None,
                 seed: int | None = None):
        self.sim, self.exps, self.cfg, self.fits = sim, exps, cfg, fits
        self.settings = twin_settings(cfg, overrides)
        self.seed = cfg["twin"]["seed"] if seed is None else seed
        # Default settings keep the Phase 2 cache name, so cached residual blocks stay valid.
        self.name = "twin" if not overrides else "twin-" + settings_key(self.settings)

    def run(self, k, exclude, origins):
        if k not in exclude:
            raise ValueError("the forecast experiment must be excluded from its own fold setup")
        twin, _ = make_twin(self.sim, self.exps, self.cfg, self.fits, exclude, self.settings,
                            self.seed)
        ens = twin_replay(twin, self.exps[k].density, origins, self.settings["assim_every"])
        return {o: e.mean(0) for o, e in ens.items()}


def _block_path(cache_dir, fc, j, exclude, pix, seed) -> Path:
    return Path(cache_dir) / (f"{fc.name}_j{j}_x{'-'.join(map(str, sorted(exclude)))}"
                              f"_p{pix}_s{seed}.npz")


def residual_block(fc, exps, j, exclude, train_origins, *, dt, dx, pix, seed,
                   cache_dir: Path | None = None, extra_seeds=()):
    """Residuals (observed − forecast) and features at sampled pixels for experiment j.

    ``extra_seeds``: also sample and cache blocks for these pixel-sampling seeds from the
    same forecasts (each seed has its own random stream, so a seed's block does not depend
    on which other seeds were generated with it).
    """
    if j not in exclude:
        raise ValueError("cross-fitting requires the block's own experiment to be excluded")
    if cache_dir is not None:
        path = _block_path(cache_dir, fc, j, exclude, pix, seed)
        if path.exists():
            z = np.load(path)
            return z["x"], z["y"]
    seeds = [seed, *[s for s in extra_seeds if s != seed]]
    rngs = {s: np.random.default_rng([s, j, *sorted(exclude)]) for s in seeds}
    d = exps[j].density
    xs, ys = {s: [] for s in seeds}, {s: [] for s in seeds}
    for o, f in fc.run(j, exclude, train_origins).items():
        for h in range(f.shape[0]):
            feat = features(f[h], (h + 1) * dt, dx, SCALE)
            res = (d[o + h + 1] - f[h]).ravel()
            for s in seeds:
                idx = rngs[s].choice(d[0].size, pix, replace=False)
                xs[s].append(feat[idx])
                ys[s].append(res[idx])
    out = {s: (np.concatenate(xs[s]), np.concatenate(ys[s])) for s in seeds}
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        for s, (x, y) in out.items():
            np.savez(_block_path(cache_dir, fc, j, exclude, pix, s), x=x, y=y)
    return out[seed]


def target_forecasts(fc, exps, k, exclude, origins, dt, dx, cache_dir=None):
    """Point forecasts of k from each origin, their features and the truth.

    Forecasts are cached on disk when ``cache_dir`` is given (keyed by forecaster,
    experiment, exclusion set and origins), so seeds and model variants reuse them.
    """
    d, out = exps[k].density, {}
    path = None if cache_dir is None else Path(cache_dir) / (
        f"{fc.name}_target_k{k}_x{'-'.join(map(str, sorted(exclude)))}"
        f"_o{'-'.join(map(str, origins))}.npz")
    if path is not None and path.exists():
        z = np.load(path)
        fcs = {o: z[f"o{o}"] for o in origins}
    else:
        fcs = fc.run(k, exclude, origins)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **{f"o{o}": f for o, f in fcs.items()})
    for o, f in fcs.items():
        out[o] = (f, [features(f[h], (h + 1) * dt, dx, SCALE) for h in range(f.shape[0])],
                  d[o + 1:])
    return out


def _corrected(target, model, idx=None):
    out = {}
    for o, (f, xs, _) in target.items():
        out[o] = f if model is None else np.stack(
            [np.maximum(f[h] + model.predict(xs[h] if idx is None else xs[h][:, idx])
                        .reshape(f[h].shape), 0.0) for h in range(f.shape[0])])
    return out


def primary_rmse(target, model, idx=None) -> float:
    """Mean over origins of the mean RMSE over the remaining horizons."""
    pred = _corrected(target, model, idx)
    return float(np.mean([np.mean(np.sqrt(np.mean((pred[o] - truth) ** 2, axis=(1, 2))))
                          for o, (_, _, truth) in target.items()]))


def strategy_members(strategy, ids, exps, geometry):
    return [j for j in ids if strategy == "pooled" or exps[j].geometry == geometry]


def fit_model(blocks, ids, lam, idx=None):
    x = np.concatenate([blocks[j][0] for j in ids])
    return fit_ridge(x if idx is None else x[:, idx],
                     np.concatenate([blocks[j][1] for j in ids]), lam, SCALE)


def model_record(model) -> dict | None:
    """Serialisable ridge model (coefficients on standardised features)."""
    if model is None:
        return None
    return {"mean": model.mean.tolist(), "std": model.std.tolist(), "coef": model.coef.tolist(),
            "intercept": model.intercept, "lam": model.lam, "scale": model.scale}


def nested_fold(fc, exps, k, held, origins, *, train_origins, lams, strategies, dt, dx, pix,
                seed, front_threshold, cache_dir=None, extra_seeds=(), feature_idx=None,
                return_models=False, return_predictions=False) -> dict:
    """Nested selection and outer test of the correction for test experiment k ∈ held.

    ``feature_idx`` restricts the correction to a subset of ``discrepancy.FEATURES``.
    """
    held = frozenset(held)
    if k not in held:
        raise ValueError("the test experiment must be held out")
    T = [j for j in sorted(exps) if j not in held]
    blk = dict(dt=dt, dx=dx, pix=pix, seed=seed, cache_dir=cache_dir, extra_seeds=extra_seeds)
    cands = ["none"] + [f"{s}:{lam:g}" for s in strategies for lam in lams]
    val = {}
    for v in T:
        plan = crossfit_plan(T, held | {v})
        blocks = {j: residual_block(fc, exps, j, ex, train_origins, **blk)
                  for j, ex in plan.items()}
        tgt = target_forecasts(fc, exps, v, held | {v}, origins, dt, dx, cache_dir)
        row = {"none": primary_rmse(tgt, None)}
        for s in strategies:
            use = strategy_members(s, plan, exps, exps[v].geometry)
            for lam in lams:
                row[f"{s}:{lam:g}"] = primary_rmse(tgt, fit_model(blocks, use, lam, feature_idx),
                                                   feature_idx)
        val[v] = row
    mean_val = {c: float(np.mean([val[v][c] for v in T])) for c in cands}
    selected = min(mean_val, key=mean_val.get)
    best = {s: min((c for c in cands if c.startswith(s + ":")), key=mean_val.get)
            for s in strategies}

    plan = crossfit_plan(T, held)
    blocks = {j: residual_block(fc, exps, j, ex, train_origins, **blk) for j, ex in plan.items()}
    tgt = target_forecasts(fc, exps, k, held, origins, dt, dx, cache_dir)
    models = {"none": None}
    for s in strategies:
        models[s] = fit_model(blocks, strategy_members(s, plan, exps, exps[k].geometry),
                         float(best[s].split(":")[1]), feature_idx)
    models["selected"] = models[selected.split(":")[0]]
    scores, preds = {}, {}
    for m, model in models.items():
        pred = _corrected(tgt, model, feature_idx)
        preds[m] = pred
        scores[m] = {int(o): score_point(pred[o], truth, dx, front_threshold)
                     for o, (_, _, truth) in tgt.items()}
    extra = {}
    if return_models:
        extra["models"] = {m: model_record(md) for m, md in models.items()}
    if return_predictions:
        extra["predictions"] = preds
        extra["truth"] = {o: truth for o, (_, _, truth) in tgt.items()}
    return {**extra, "held": sorted(held), "train": T, "selected": selected, "best_lambda": best,
            "inner_mean": mean_val, "inner_per_validation": {int(v): val[v] for v in T},
            "inner_winner_counts": dict(Counter(min(val[v], key=val[v].get).split(":")[0]
                                                for v in T)),
            "scores": scores}
