"""Single evaluation entry point for Track A (MDCK), Phase 2 protocol.

The protocol (origins, metrics, seeds, candidate space, operator block) is read from
configs/track_a_protocol.yaml; model settings come from configs/mdck.yaml.

  --part loo        leave-one-experiment-out over all eight experiments: persistence,
                    offline Fisher–KPP, offline + correction, EnKF variants, twin,
                    twin + correction (``--twin-corrected``; slow)
  --part operator   experiments 2 and 7 with both withheld from every method, adding the
                    physics-informed and data-only DeepONets
  --part summary    tables from the stored fold files

Each fold is written to its own JSON file as soon as it is done, so a run can be
resumed; residual blocks of the corrections are cached on disk (``--cache-dir``).
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import subprocess
import time
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import yaml

from digital_twin.config import fit_experiment, fold_setup, load_config, setup
from digital_twin.experiments import run_replay
from digital_twin.nested import OfflineForecaster, TwinForecaster, nested_fold
from digital_twin.twin import DigitalTwin, TwinConfig, fd_propagator, operator_propagator

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("track_a")
ENKF = (("enkf_state", False, False, "hybrid"), ("enkf_state_params", True, False, "hybrid"),
        ("pod_enkf_reduced", True, True, "hybrid"), ("twin_param", True, False, "insert"))
METRICS = ("rmse", "mae", "rel_l2", "front_um")


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def origins_only(res: dict) -> dict:
    return {"origins": {int(o): {m: v[m] for m in METRICS} for o, v in res["origins"].items()},
            "timing": res.get("timing")}


def baseline_methods(exps, sim, cfg, proto, fits, k, held) -> dict:
    """Persistence, offline Fisher–KPP and the EnKF variants for test experiment k."""
    ev, tc = cfg["evaluation"], cfg["twin"]
    fs = fold_setup(exps, sim, cfg, set(held), fits)
    frames, dx = exps[k].density, exps[k].dx_um
    common = dict(obs_sd=fs.obs_sd, dx=dx, front_threshold=ev["front_threshold"])
    origins = proto["origins"]
    out = {"persistence": origins_only(run_replay(frames, origins, **common)),
           "offline_pde": origins_only(run_replay(frames, origins,
                                                  point_forecast=fd_propagator(sim),
                                                  prior_mean=fs.phis.mean(0), **common))}
    for seed in proto["ensemble_seeds"]:
        for name, upd, red, mode in ENKF:
            twin = DigitalTwin(fd_propagator(sim), fs.pod, fs.phis.mean(0),
                               np.asarray(tc["prior_sd_log"]),
                               TwinConfig(n_members=tc["n_members"], obs_sd=fs.obs_sd,
                                          inflation=tc["inflation"],
                                          param_jitter=tc["param_jitter"] if upd else 0.0,
                                          seed=seed, state_update=mode),
                               update_params=upd, reduced_only=red)
            out[f"{name}@{seed}"] = origins_only(run_replay(
                frames, origins, twin=twin, assim_every=ev["assim_every"], seed=seed, **common))
    return out, {"train": list(fs.train_ids), "obs_sd": fs.obs_sd,
                 "prior_mean_physical": np.exp(fs.phis.mean(0)).tolist()}


def corrected(fc, exps, cfg, proto, k, held, cache_dir) -> tuple[dict, dict]:
    d, e0 = proto["discrepancy"], exps[k]
    r = nested_fold(fc, exps, k, held, proto["origins"], train_origins=d["train_origins"],
                    lams=[float(x) for x in d["lambdas"]], strategies=d["strategies"],
                    dt=e0.dt_h, dx=e0.dx_um,
                    pix=d["pixels_per_frame"], seed=d["sampling_seed"],
                    front_threshold=cfg["evaluation"]["front_threshold"],
                    cache_dir=cache_dir)
    scores = r.pop("scores")
    return {"origins": scores["selected"]}, {**r, "all_scores": scores}


def run_part(part, args, cfg, proto, exps, sim, fits):
    folder = args.out_dir / part
    folder.mkdir(parents=True, exist_ok=True)
    held_fixed = proto["operator_block"]["held"] if part == "operator" else None
    tests = held_fixed if part == "operator" else (args.folds or sorted(exps))
    for k in tests:
        path = folder / f"fold_{k}.json"
        rec = json.loads(path.read_text()) if path.exists() else None
        held = set(held_fixed) if held_fixed else {k}
        if rec is None:
            t0 = time.time()
            methods, setup_info = baseline_methods(exps, sim, cfg, proto, fits, k, held)
            m, diag = corrected(OfflineForecaster(sim, exps, fits), exps, cfg, proto, k, held,
                                args.cache_dir)
            methods["offline_pde_corrected"] = m
            rec = {"commit": commit(), "experiment": k, "geometry": exps[k].geometry,
                   "held": sorted(held), **setup_info, "methods": methods,
                   "nested": {"offline": diag}, "seconds": {"baselines": time.time() - t0}}
            if part == "operator":
                for name, ckpt in proto["operator_block"]["checkpoints"].items():
                    rec["methods"][name] = operator_method(ROOT / ckpt, exps, cfg, proto, k,
                                                           held, rec["obs_sd"])
            path.write_text(json.dumps(rec) + "\n")
            log.info("%s fold %d baselines done (%.0fs)", part, k, time.time() - t0)
        if args.twin_corrected and "twin_param_corrected" not in rec["methods"]:
            t0 = time.time()
            m, diag = corrected(TwinForecaster(sim, exps, cfg, fits), exps, cfg, proto, k, held,
                                args.cache_dir)
            rec["methods"]["twin_param_corrected"] = m
            rec["nested"]["twin"] = diag
            rec["seconds"]["twin_corrected"] = time.time() - t0
            rec["commit_twin_corrected"] = commit()
            path.write_text(json.dumps(rec) + "\n")
            log.info("%s fold %d twin + correction done (%.0fs)", part, k, time.time() - t0)


def operator_method(ckpt, exps, cfg, proto, k, held, obs_sd) -> dict:
    with ckpt.open("rb") as f:
        bundle = pickle.load(f)
    rec = json.loads((ROOT / "reports/experiments" /
                      f"operator_training_{ckpt.stem.removeprefix('operator_')}.json").read_text())
    fits = {int(j): v for j, v in rec["theta_fits_physical"].items()}
    if set(fits) & held or set(rec["test_experiments"]) != held:
        raise ValueError(f"{ckpt.name} was not trained with exactly {sorted(held)} withheld")
    phi = np.log(np.array(list(fits.values()))).mean(0)
    res = run_replay(exps[k].density, proto["origins"], point_forecast=operator_propagator(bundle),
                     prior_mean=phi, obs_sd=obs_sd, dx=exps[k].dx_um,
                     front_threshold=cfg["evaluation"]["front_threshold"])
    return {**origins_only(res), "checkpoint": ckpt.name}


# ---- summary -------------------------------------------------------------------------

def md(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without extra dependencies."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = [" | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r)
            for r in d.itertuples(index=False)]
    return "\n".join([f"| {' | '.join(cols)} |", "|" + "---|" * len(cols)]
                     + [f"| {r} |" for r in rows])


def fold_metric(origins: dict, metric: str) -> float:
    return float(np.mean([np.nanmean(v[metric]) for v in origins.values()]))


def collect(part_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(part_dir.glob("fold_*.json")):
        rec = json.loads(path.read_text())
        for name, res in rec["methods"].items():
            method, _, seed = name.partition("@")
            row = {"experiment": rec["experiment"], "geometry": rec["geometry"],
                   "method": method, "seed": int(seed) if seed else None}
            row.update({m: fold_metric(res["origins"], m) for m in METRICS})
            rows.append(row)
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, a: str, b: str) -> dict:
    x = df.pivot_table(index="experiment", columns="method", values="rmse")
    d = x[a] - x[b]
    return {"comparison": f"{a} − {b}", "mean_change": d.mean(),
            "relative_pct": 100 * d.mean() / x[b].mean(), "median_change": d.median(),
            "improved": int((d < 0).sum()), "worsened": int((d > 0).sum()), "folds": len(d)}


def summarize(part_dir: Path, order: list[str], refs: list[str]) -> str:
    raw = collect(part_dir)
    if raw.empty:
        return ""
    raw.to_csv(part_dir / "per_fold_per_seed.csv", index=False)
    # Seeds are averaged within a fold first; seed spread is the SD of the fold-mean
    # primary metric across seeds.
    per_fold = raw.groupby(["experiment", "geometry", "method"], as_index=False)[
        list(METRICS)].mean()
    per_fold.to_csv(part_dir / "per_fold.csv", index=False)
    seeds = raw.dropna(subset=["seed"]).groupby(["method", "seed"])["rmse"].mean()
    seed_sd = seeds.groupby("method").std()
    n_seeds = raw.groupby("method")["seed"].nunique()
    lines = ["| Model | Mean RMSE | Median fold RMSE | Folds | Seeds | Seed SD | MAE | rel. L2 "
             "| Front error (µm) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    present = [m for m in order if m in set(per_fold["method"])]
    for m in present:
        g = per_fold[per_fold["method"] == m]
        sd = seed_sd.get(m, np.nan)
        lines.append(f"| {m} | {g['rmse'].mean():.1f} | {g['rmse'].median():.1f} | {len(g)} | "
                     f"{max(int(n_seeds.get(m, 0)), 1)} | "
                     f"{'—' if np.isnan(sd) else f'{sd:.1f}'} | {g['mae'].mean():.1f} | "
                     f"{g['rel_l2'].mean():.3f} | {g['front_um'].mean():.1f} |")
    wide = per_fold.pivot_table(index=["experiment", "geometry"], columns="method",
                                values="rmse")[present]
    wide.round(1).to_csv(part_dir / "per_fold_rmse.csv")
    lines += ["", "Per-fold primary RMSE:", "", md(wide)]
    comps = [paired(per_fold, m, r) for r in refs for m in present if m != r]
    pd.DataFrame(comps).round(2).to_csv(part_dir / "paired.csv", index=False)
    lines += ["", "Paired fold-level differences in primary RMSE:", "",
              md(pd.DataFrame(comps), index=False)]
    geo = per_fold.pivot_table(index="method", columns="geometry", values="rmse").loc[present]
    lines += ["", "Mean primary RMSE by initial geometry:", "", md(geo)]
    return "\n".join(lines)


def nested_summary(part_dir: Path) -> str:
    """Inner selection per fold and each correction against its own uncorrected forecasts."""
    rows, pairs = [], []
    for path in sorted(part_dir.glob("fold_*.json")):
        rec = json.loads(path.read_text())
        for fc, diag in rec["nested"].items():
            rows.append({"experiment": rec["experiment"], "forecaster": fc,
                         "selected": diag["selected"],
                         **{f"lambda_{s}": diag["best_lambda"][s].split(":")[1]
                            for s in diag["best_lambda"]},
                         "inner_wins": ", ".join(f"{k} {v}" for k, v in
                                                 sorted(diag["inner_winner_counts"].items()))})
            sc = diag["all_scores"]
            pairs.append({"experiment": rec["experiment"], "forecaster": fc,
                          "uncorrected": fold_metric(sc["none"], "rmse"),
                          "corrected": fold_metric(sc["selected"], "rmse")})
    if not rows:
        return ""
    sel = pd.DataFrame(rows)
    pr = pd.DataFrame(pairs)
    lines = ["Inner selection (nested validation on training experiments only):", "",
             md(sel, False), "",
             "Each correction against the same forecaster's uncorrected forecasts "
             "(same seed and machinery):", "",
             "| Forecaster | Uncorrected | Corrected | Mean change | Relative | Improved | "
             "Worsened |", "|---|---:|---:|---:|---:|---:|---:|"]
    for fc, g in pr.groupby("forecaster"):
        d = g["corrected"] - g["uncorrected"]
        lines.append(f"| {fc} | {g['uncorrected'].mean():.1f} | {g['corrected'].mean():.1f} | "
                     f"{d.mean():.1f} | {100 * d.mean() / g['uncorrected'].mean():.1f} % | "
                     f"{int((d < 0).sum())} | {int((d > 0).sum())} |")
    return "\n".join(lines)


def horizon_view(part_dir: Path, order: list[str], horizons=(3, 12, 24, 48)) -> str:
    """Secondary view: RMSE at single horizons (frames), mean over the origins that reach
    each horizon (all origins for 1 and 4 h; origins 2–12 h for 8 h; 2–8 h for 16 h), then
    over seeds and folds."""
    vals = {}
    for path in sorted(part_dir.glob("fold_*.json")):
        rec = json.loads(path.read_text())
        for name, res in rec["methods"].items():
            m = name.partition("@")[0]
            for h in horizons:
                r = [v["rmse"][h - 1] for v in res["origins"].values() if len(v["rmse"]) >= h]
                vals.setdefault((m, h), []).append(np.mean(r))
    head = " | ".join(f"{h * 20 / 60:g} h" for h in horizons)
    lines = [f"| Model | {head} |", "|---|" + "---:|" * len(horizons)]
    for m in order:
        if (m, horizons[0]) in vals:
            lines.append(f"| {m} | " + " | ".join(f"{np.mean(vals[(m, h)]):.1f}"
                                                   for h in horizons) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["loo", "operator", "summary"], required=True)
    p.add_argument("--protocol", type=Path, default=ROOT / "configs/track_a_protocol.yaml")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports/experiments/phase2")
    p.add_argument("--cache-dir", type=Path, help="residual-block cache (outside the repo)")
    p.add_argument("--folds", type=int, nargs="*", help="subset of held-out experiments (loo)")
    p.add_argument("--twin-corrected", action="store_true",
                   help="also evaluate twin + nested correction (about 10 min per fold)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    proto = yaml.safe_load(args.protocol.read_text())
    if args.part == "summary":
        order = proto["methods"] + list(proto["operator_block"]["checkpoints"])
        text = ["# Track A, Phase 2 protocol: summary tables", "",
                "Primary metric: per experiment, mean over origins of the mean RMSE over the "
                "remaining horizons (cells mm⁻²); folds weighted equally. Descriptive only.", ""]
        for part, refs in (("loo", ["offline_pde", "offline_pde_corrected"]),
                           ("operator", ["offline_pde", "persistence"])):
            body = summarize(args.out_dir / part, order, refs)
            if body:
                title = ("Leave-one-experiment-out, 8 folds" if part == "loo" else
                         "Operator block: experiments 2 and 7, both withheld from every method")
                text += [f"## {title}", "", body, "", nested_summary(args.out_dir / part), ""]
                text += ["RMSE by forecast horizon (secondary view, added after the primary "
                         "results were seen; earlier reports evaluated the operators at 4 h):",
                         "", horizon_view(args.out_dir / part, order), ""]
        (args.out_dir / "tables.md").write_text("\n".join(text))
        print("\n".join(text))
        return
    cfg = load_config(ROOT / proto["model_config"])
    cfg["evaluation"]["origins"] = proto["origins"]
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in exps.items()}
    run_part(args.part, args, cfg, proto, exps, sim, fits)


if __name__ == "__main__":
    main()
