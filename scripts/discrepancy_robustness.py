"""Robustness of the nested discrepancy correction (Track A, Phase 4).

Parts (configs/phase4_discrepancy.yaml; evaluation protocol from
configs/track_a_protocol.yaml):

  seeds         nested correction for every residual-sampling seed and outer fold, with
                the widened penalty grid, for the offline model (--forecaster offline) or
                the Phase 3 twin (--forecaster twin); stores selections, models and
                per-origin/horizon scores
  features      nested correction for each feature subset (seed 0, offline)
  extrapolation the seed-0 selected correction refitted on short-horizon residual rows
                only and scored on longer test horizons (offline)
  structure     spatial/temporal correlation of residuals before and after correction,
                conditioning of the training design (seed 0; offline and twin)
  summary       tables (reports/experiments/phase4/tables.md and CSV files)

Everything a held-out experiment could influence is fitted inside its fold, as in
digital_twin.nested. Forecasts and residual blocks are cached in --cache-dir.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import yaml

from digital_twin.config import fit_experiment, load_config, setup
from digital_twin.discrepancy import FEATURES, crossfit_plan
from digital_twin.nested import (
    OfflineForecaster,
    TwinForecaster,
    fit_model,
    nested_fold,
    residual_block,
    strategy_members,
    target_forecasts,
)

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("disc_robust")


def load(args):
    proto = yaml.safe_load(args.protocol.read_text())
    p4 = yaml.safe_load(args.config.read_text())
    cfg = load_config(ROOT / proto["model_config"])
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in exps.items()}
    return proto, p4, cfg, exps, sim, fits


def forecaster(name, sim, exps, cfg, fits, k, search_dir):
    if name == "offline":
        return OfflineForecaster(sim, exps, fits)
    sel = json.loads((search_dir / f"fold_{k}.json").read_text())["selected_overrides"]
    return TwinForecaster(sim, exps, cfg, fits, overrides=sel or None)


def common(proto, exps, cfg, p4, seed, cache):
    d, e0 = proto["discrepancy"], next(iter(exps.values()))
    return dict(train_origins=d["train_origins"], lams=[float(x) for x in p4["lambdas"]],
                strategies=d["strategies"], dt=e0.dt_h, dx=e0.dx_um,
                pix=d["pixels_per_frame"], seed=seed,
                front_threshold=cfg["evaluation"]["front_threshold"], cache_dir=cache)


def strip(r):
    sc = r.pop("scores")
    r["test_scores"] = sc
    r["test_primary"] = {m: float(np.mean([np.mean(v["rmse"]) for v in s.values()]))
                         for m, s in sc.items()}
    return r


def part_seeds(args, proto, p4, cfg, exps, sim, fits):
    out = args.out_dir / f"{args.forecaster}_seeds"
    out.mkdir(parents=True, exist_ok=True)
    seeds = p4["seeds"]
    for k in sorted(exps):
        fc = forecaster(args.forecaster, sim, exps, cfg, fits, k, args.search_dir)
        for s in seeds:
            path = out / f"seed_{s}_fold_{k}.json"
            if path.exists():
                continue
            t0 = time.time()
            extra = [x for x in seeds if x != s] if s == seeds[0] else []
            r = nested_fold(fc, exps, k, {k}, proto["origins"], return_models=True,
                            extra_seeds=extra, **common(proto, exps, cfg, p4, s, args.cache_dir))
            r = strip(r)
            r.update(experiment=k, geometry=exps[k].geometry, seed=s, forecaster=fc.name)
            path.write_text(json.dumps(r) + "\n")
            log.info("%s seed %d fold %d (%.0fs): %s, none %.1f selected %.1f", args.forecaster,
                     s, k, time.time() - t0, r["selected"], r["test_primary"]["none"],
                     r["test_primary"]["selected"])


def part_features(args, proto, p4, cfg, exps, sim, fits):
    out = args.out_dir / "offline_features"
    out.mkdir(parents=True, exist_ok=True)
    fc = OfflineForecaster(sim, exps, fits)
    for name, idx in p4["feature_sets"].items():
        for k in sorted(exps):
            path = out / f"{name}_fold_{k}.json"
            if path.exists():
                continue
            r = strip(nested_fold(fc, exps, k, {k}, proto["origins"], feature_idx=idx,
                                  return_models=True,
                                  **common(proto, exps, cfg, p4, p4["seeds"][0], args.cache_dir)))
            r.update(experiment=k, geometry=exps[k].geometry, feature_set=name, features=idx)
            path.write_text(json.dumps(r) + "\n")
        log.info("feature set %s done", name)


def _outer_blocks(fc, exps, k, proto, p4, cache):
    d, e0 = proto["discrepancy"], next(iter(exps.values()))
    T = [j for j in sorted(exps) if j != k]
    return {j: residual_block(fc, exps, j, ex, d["train_origins"], dt=e0.dt_h, dx=e0.dx_um,
                              pix=d["pixels_per_frame"], seed=p4["seeds"][0], cache_dir=cache)
            for j, ex in crossfit_plan(T, {k}).items()}


def part_extrapolation(args, proto, p4, cfg, exps, sim, fits):
    fc = OfflineForecaster(sim, exps, fits)
    e0 = next(iter(exps.values()))
    cut = p4["short_horizon_h"]
    h_col = FEATURES.index("h")
    rows = []
    for k in sorted(exps):
        sel = json.loads((args.out_dir / "offline_seeds" /
                          f"seed_{p4['seeds'][0]}_fold_{k}.json").read_text())
        strategy, lam = sel["selected"].split(":") if ":" in sel["selected"] else ("none", 0)
        blocks = _outer_blocks(fc, exps, k, proto, p4, args.cache_dir)
        use = ([] if strategy == "none"
               else strategy_members(strategy, blocks, exps, exps[k].geometry))
        short = {j: (x[x[:, h_col] <= cut], y[x[:, h_col] <= cut]) for j, (x, y) in blocks.items()}
        models = {"none": None}
        if use:
            models["full_window"] = fit_model(blocks, use, float(lam))
            models["short_window"] = fit_model(short, use, float(lam))
        tgt = target_forecasts(fc, exps, k, {k}, proto["origins"], e0.dt_h, e0.dx_um,
                               args.cache_dir)
        for m, model in models.items():
            for o, (f, xs, truth) in tgt.items():
                for h in range(f.shape[0]):
                    pred = f[h] if model is None else np.maximum(
                        f[h] + model.predict(xs[h]).reshape(f[h].shape), 0.0)
                    rows.append({"experiment": k, "model": m, "origin": o,
                                 "horizon_h": (h + 1) * e0.dt_h,
                                 "rmse": float(np.sqrt(np.mean((pred - truth[h]) ** 2)))})
    pd.DataFrame(rows).to_csv(args.out_dir / "offline_extrapolation.csv", index=False)
    log.info("extrapolation done")


def _lag_corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else np.nan


def part_structure(args, proto, p4, cfg, exps, sim, fits):
    rows, cond = [], []
    for name in ("offline", "twin"):
        for k in sorted(exps):
            fc = forecaster(name, sim, exps, cfg, fits, k, args.search_dir)
            r = nested_fold(fc, exps, k, {k}, proto["origins"], return_predictions=True,
                            **common(proto, exps, cfg, p4, p4["seeds"][0], args.cache_dir))
            for m in ("none", "selected"):
                for o, pred in r["predictions"][m].items():
                    res = r["truth"][o] - pred
                    corr = r["predictions"]["selected"][o] - r["predictions"]["none"][o]
                    rows.append({
                        "forecaster": name, "experiment": k, "model": m, "origin": o,
                        "spatial_lag1": np.mean([_lag_corr(x[:, :-1], x[:, 1:]) for x in res]),
                        "temporal_lag1": _lag_corr(res[:-1], res[1:]),
                        "bias": float(res.mean()), "rms": float(np.sqrt(np.mean(res**2))),
                        "correction_rms": float(np.sqrt(np.mean(corr**2))),
                        "correction_spatial_lag1": np.mean(
                            [_lag_corr(x[:, :-1], x[:, 1:]) for x in corr]) if m == "selected"
                        else np.nan})
            blocks = _outer_blocks(fc, exps, k, proto, p4, args.cache_dir)
            x = np.concatenate([b[0] for b in blocks.values()])
            z = (x - x.mean(0)) / (x.std(0) + 1e-12)
            sv = np.linalg.svd(z, compute_uv=False)
            cond.append({"forecaster": name, "experiment": k,
                         "condition_number": float(sv[0] / sv[-1]),
                         "corr": np.corrcoef(z.T).round(3).tolist(), "rows": int(x.shape[0])})
        log.info("structure %s done", name)
    pd.DataFrame(rows).to_csv(args.out_dir / "residual_structure.csv", index=False)
    (args.out_dir / "design_conditioning.json").write_text(json.dumps(cond) + "\n")


def _md(df: pd.DataFrame) -> str:
    d = df.reset_index()
    cols = [str(c) for c in d.columns]
    fmt = [" | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r)
           for r in d.itertuples(index=False)]
    return "\n".join([f"| {' | '.join(cols)} |", "|" + "---|" * len(cols)]
                     + [f"| {r} |" for r in fmt])


def _seed_tables(folder: Path, lams, features) -> list[str]:
    recs = [json.loads(f.read_text()) for f in sorted(folder.glob("seed_*_fold_*.json"))]
    if not recs:
        return []
    rows, coef, orig, hor = [], [], [], []
    for r in recs:
        tp = r["test_primary"]
        strat, _, lam = r["selected"].partition(":")
        rows.append({"experiment": r["experiment"], "geometry": r["geometry"], "seed": r["seed"],
                     "uncorrected": tp["none"], "pooled": tp["pooled"],
                     "geometry_cond": tp["geometry"], "selected": tp["selected"],
                     "selected_strategy": strat,
                     "lambda_pooled": float(r["best_lambda"]["pooled"].split(":")[1]),
                     "lambda_geometry": float(r["best_lambda"]["geometry"].split(":")[1])})
        m = r["models"].get("selected")
        if m:
            coef.append({"experiment": r["experiment"], "seed": r["seed"],
                         **dict(zip(features, m["coef"], strict=True))})
        for o, sc in r["test_scores"]["none"].items():
            sel = r["test_scores"]["selected"][o]
            d = np.array(sel["rmse"]) - np.array(sc["rmse"])
            orig.append({"experiment": r["experiment"], "seed": r["seed"], "origin": int(o),
                         "change": float(d.mean())})
            for h, x in enumerate(d):
                hor.append({"experiment": r["experiment"], "seed": r["seed"],
                            "horizon_h": (h + 1) / 3, "change": float(x)})
    df = pd.DataFrame(rows)
    df["change"] = df["selected"] - df["uncorrected"]
    out = [f"### {folder.name}", "",
           f"{df['experiment'].nunique()} folds × {df['seed'].nunique()} residual-sampling seeds.",
           ""]
    per_fold = df.groupby(["experiment", "geometry"]).agg(
        uncorrected=("uncorrected", "mean"), selected_mean=("selected", "mean"),
        selected_sd_over_seeds=("selected", "std"), change_mean=("change", "mean"),
        change_min=("change", "min"), change_max=("change", "max"))
    out += ["Per fold (mean and spread over seeds):", "", _md(per_fold.round(2)), ""]
    seed_means = df.groupby("seed")[["uncorrected", "selected", "change"]].mean()
    out += ["Fold-mean primary RMSE for each seed:", "", _md(seed_means.round(2)), ""]
    fold_change = df.groupby("experiment")["change"].mean()
    decomp = {
        "SD over seeds of the fold-mean change": float(seed_means["change"].std()),
        "mean over folds of the within-fold SD over seeds":
            float(df.groupby("experiment")["change"].std().mean()),
        "SD over folds of the seed-mean change": float(fold_change.std()),
        "SD over origins of the mean change": float(
            pd.DataFrame(orig).groupby("origin")["change"].mean().std()),
        "folds improved / worsened (seed means)":
            f"{int((fold_change < 0).sum())} / {int((fold_change > 0).sum())}",
        "fold-seed pairs improved / worsened":
            f"{int((df['change'] < 0).sum())} / {int((df['change'] > 0).sum())}"}
    out += ["Variability of the change (selected − uncorrected, cells mm⁻²):", "",
            "\n".join(f"- {k}: {v if isinstance(v, str) else f'{v:.2f}'}"
                      for k, v in decomp.items()), ""]
    h = pd.DataFrame(hor)
    h["bin"] = pd.cut(h["horizon_h"], [0, 2, 4, 8, 12, 16, 24], right=True)
    hb = h.groupby("bin", observed=True)["change"].agg(["mean", "std", "count"])
    out += ["Change by horizon (all folds, seeds and origins):", "", _md(hb.round(2)), ""]
    sel_counts = df["selected_strategy"].value_counts().to_dict()
    lo, hi = min(lams), max(lams)
    edges = {f"{s} λ at lower edge ({lo:g})": int((df[f"lambda_{s}"] == lo).sum())
             for s in ("pooled", "geometry")}
    edges.update({f"{s} λ at upper edge ({hi:g})": int((df[f"lambda_{s}"] == hi).sum())
                  for s in ("pooled", "geometry")})
    lam_tab = pd.concat([df["lambda_pooled"].value_counts().rename("pooled"),
                         df["lambda_geometry"].value_counts().rename("geometry")], axis=1)
    out += [f"Selected strategy counts: {sel_counts}.", "",
            "Selected penalties (counts over folds × seeds):", "",
            _md(lam_tab.fillna(0).astype(int).sort_index()), "",
            "\n".join(f"- {k}: {v} of {len(df)}" for k, v in edges.items()), ""]
    if coef:
        c = pd.DataFrame(coef)
        within = c.groupby("experiment")[list(features)].std().mean()
        across = c.groupby("experiment")[list(features)].mean().std()
        mean = c[list(features)].mean()
        sign = c.groupby("experiment")[list(features)].mean().apply(
            lambda x: f"{int((x > 0).sum())}+/{int((x < 0).sum())}-")
        ct = pd.DataFrame({"mean": mean, "sd_within_fold_over_seeds": within,
                           "sd_across_folds": across, "sign_over_folds": sign})
        out += ["Coefficients of the selected model (standardised features, target in units of "
                "10⁴ cells mm⁻²):", "", _md(ct.round(4)), ""]
    df.to_csv(folder.with_suffix(".csv"), index=False)
    return out


def part_summary(args, proto, p4, cfg=None, exps=None, sim=None, fits=None):
    lams = [float(x) for x in p4["lambdas"]]
    text = ["# Phase 4 tables", "", "Primary metric as in configs/track_a_protocol.yaml. "
            "Descriptive; experiments are the independent units.", ""]
    for name in ("offline_seeds", "twin_seeds"):
        text += _seed_tables(args.out_dir / name, lams, FEATURES)
    ff = sorted((args.out_dir / "offline_features").glob("*_fold_*.json"))
    if ff:
        rows = []
        for f in ff:
            r = json.loads(f.read_text())
            rows.append({"feature_set": r["feature_set"], "experiment": r["experiment"],
                         "uncorrected": r["test_primary"]["none"],
                         "selected": r["test_primary"]["selected"], "chosen": r["selected"]})
        fdf = pd.DataFrame(rows)
        fdf["change"] = fdf["selected"] - fdf["uncorrected"]
        tab = fdf.groupby("feature_set").agg(
            selected=("selected", "mean"), change=("change", "mean"),
            improved=("change", lambda x: int((x < 0).sum())),
            worsened=("change", lambda x: int((x > 0).sum())),
            none_chosen=("chosen", lambda x: int((x == "none").sum())))
        order = list(p4["feature_sets"])
        text += ["### Feature subsets (offline, seed 0, each with its own nested selection)", "",
                 _md(tab.loc[[o for o in order if o in tab.index]].round(2)), ""]
        fdf.to_csv(args.out_dir / "offline_features.csv", index=False)
    ex = args.out_dir / "offline_extrapolation.csv"
    if ex.exists():
        e = pd.read_csv(ex)
        cut = p4["short_horizon_h"]
        e["window"] = np.where(e["horizon_h"] <= cut, f"≤ {cut:g} h", f"> {cut:g} h")
        per = e.groupby(["experiment", "model", "window"])["rmse"].mean().unstack("model")
        tab = per.groupby("window").mean()
        long = per.xs(f"> {cut:g} h", level="window")
        text += [f"### Extrapolation in time (correction refitted on residual horizons ≤ "
                 f"{cut:g} h)", "", _md(tab.round(1)), ""]
        if "short_window" in long:
            text += [f"Beyond {cut:g} h, short-window correction vs uncorrected: improved "
                     f"{int((long['short_window'] < long['none']).sum())} / worsened "
                     f"{int((long['short_window'] > long['none']).sum())} folds; vs full-window "
                     f"correction: {(long['short_window'] - long['full_window']).mean():.1f} "
                     "cells mm⁻² on average.", ""]
    st = args.out_dir / "residual_structure.csv"
    if st.exists():
        s = pd.read_csv(st)
        tab = s.groupby(["forecaster", "model"])[["spatial_lag1", "temporal_lag1", "bias", "rms",
                                                  "correction_rms",
                                                  "correction_spatial_lag1"]].mean()
        text += ["### Residual structure (outer test forecasts, seed 0; means over folds and "
                 "origins)", "", _md(tab.round(3)), ""]
        cond = json.loads((args.out_dir / "design_conditioning.json").read_text())
        cdf = pd.DataFrame(cond)
        text += ["Condition number of the standardised training design (7 features): "
                 + ", ".join(f"{f} median {g['condition_number'].median():.0f} "
                             f"(range {g['condition_number'].min():.0f}–"
                             f"{g['condition_number'].max():.0f})"
                             for f, g in cdf.groupby("forecaster")) + ".", ""]
        corr = np.mean([np.array(c["corr"]) for c in cond if c["forecaster"] == "offline"], 0)
        text += ["Mean feature correlation (offline):", "",
                 _md(pd.DataFrame(corr, index=FEATURES, columns=FEATURES).round(2)), ""]
    (args.out_dir / "tables.md").write_text("\n".join(text))
    print("\n".join(text))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True,
                   choices=["seeds", "features", "extrapolation", "structure", "summary"])
    p.add_argument("--forecaster", choices=["offline", "twin"], default="offline")
    p.add_argument("--protocol", type=Path, default=ROOT / "configs/track_a_protocol.yaml")
    p.add_argument("--config", type=Path, default=ROOT / "configs/phase4_discrepancy.yaml")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports/experiments/phase4")
    p.add_argument("--search-dir", type=Path)
    p.add_argument("--cache-dir", type=Path, help="forecast and residual-block cache")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.part == "summary":
        proto = yaml.safe_load(args.protocol.read_text())
        part_summary(args, proto, yaml.safe_load(args.config.read_text()))
        return
    proto, p4, cfg, exps, sim, fits = load(args)
    if args.search_dir is None:
        args.search_dir = ROOT / p4["twin_search_dir"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    {"seeds": part_seeds, "features": part_features, "extrapolation": part_extrapolation,
     "structure": part_structure}[args.part](args, proto, p4, cfg, exps, sim, fits)


if __name__ == "__main__":
    main()
