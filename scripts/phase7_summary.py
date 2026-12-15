"""Phase 7 summary tables (called by ``phase7_limited_obs.py --part summary``).

Aggregation follows configs/track_a_protocol.yaml: per experiment, mean over origins of
the mean over horizons; seeds averaged within an experiment; experiments weighted equally.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ORDER = [
    "persistence", "offline_rawframe", "offline_rawframe_corrected", "offline_static",
    "offline_static_corrected", "kf_identity", "kf_noQ", "kf_state", "kf_disc",
    "kf_disc_gated", "kf_disc_allparams", "kf_state_subspace",
    "twin_state_nested_corrected",
]
METRICS = ["rmse", "mae", "rel_l2", "front_um", "coverage90", "width90", "spread_error_corr"]


def load_json(path: Path) -> dict:
    """Read a result file, plain or gzip-compressed (*.json.gz)."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


def _rows(rec, method, origins):
    rows = []
    for o, s in origins.items():
        n = len(s["rmse"])
        for h in range(n):
            rows.append({"setting": rec["setting"], "seed": rec["seed"],
                         "experiment": rec["experiment"], "method": method, "origin": int(o),
                         "horizon_h": (h + 1) / 3,
                         **{m: (s[m][h] if m in s and s[m][h] is not None else np.nan)
                            for m in METRICS},
                         "analysis_rmse": s.get("analysis_rmse", np.nan),
                         "analysis_cov90": s.get("analysis_cov90", np.nan)})
    return rows


def collect(out_dir: Path, baseline_dir: Path | None = None
            ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, diag, rt = [], [], []
    for f in sorted((out_dir / "main").glob("*.json*")):
        rec = load_json(f)
        for m, origins in rec["methods"].items():
            rows += _rows(rec, m, origins)
            rt.append({"setting": rec["setting"], "seed": rec["seed"],
                       "experiment": rec["experiment"], "method": m,
                       "seconds": rec["runtime_s"][m]})
        for m, dg in rec.get("diagnostics", {}).items():
            diag.append({"setting": rec["setting"], "seed": rec["seed"],
                         "experiment": rec["experiment"], "method": m,
                         **{k: v for k, v in dg.items() if not isinstance(v, list)}})
    twin_corrected_dir = out_dir / "twin_corrected"
    for f in sorted(twin_corrected_dir.glob("*.json*")):
        rec = load_json(f)
        rows += _rows(rec, "twin_state_nested_corrected", rec["scores"]["selected"])
        rt.append({
            "setting": rec["setting"], "seed": rec["seed"],
            "experiment": rec["experiment"], "method": "twin_state_nested_corrected",
            "seconds": rec.get("runtime_s", {}).get(
                "twin_state_nested_corrected", rec.get("seconds", np.nan)
            ),
        })
    corrected_dir = (baseline_dir or out_dir) / "corrected"
    for f in sorted(corrected_dir.glob("*.json*")):
        rec = load_json(f)
        rows += _rows(rec, "offline_static_corrected", rec["scores"]["selected"])
        rt.append({"setting": rec["setting"], "seed": rec["seed"],
                   "experiment": rec["experiment"], "method": "offline_static_corrected",
                   "seconds": rec["seconds"]})
    rep = (baseline_dir or out_dir) / "baseline_reproduction.json"
    if rep.exists():   # Phase 2 offline + nested correction from the raw frame (full setting)
        for k, f in json.loads(rep.read_text())["folds"].items():
            rec = {"setting": "full", "seed": 0, "experiment": int(k)}
            rows += _rows(rec, "offline_rawframe_corrected",
                          {o: {"rmse": v} for o, v in f["test_rmse"]["selected"].items()})
    return pd.DataFrame(rows), pd.DataFrame(diag), pd.DataFrame(rt)


def md(df: pd.DataFrame, digits: int = 1) -> str:
    d = df.reset_index()
    cols = [str(c) for c in d.columns]
    nd = [3 if any(x in c for x in ("rel", "coverage", "cov90", "corr", "nis")) else digits
          for c in cols]

    def f(v, n):
        if isinstance(v, float | np.floating):
            return "—" if np.isnan(v) else f"{v:.{n}f}"
        return str(v)
    return "\n".join([f"| {' | '.join(cols)} |", "|" + "---|" * len(cols)]
                     + [f"| {' | '.join(f(v, n) for v, n in zip(r, nd, strict=True))} |"
                        for r in d.itertuples(index=False)])


def summarize(args) -> None:
    out_dir = args.out_dir
    p7 = yaml.safe_load(args.config.read_text())
    df, diag, rt = collect(out_dir, args.baseline_dir)
    settings = [s["name"] for s in p7["settings"]]
    methods = [m for m in ORDER if m in set(df["method"])]
    # per (setting, method, experiment, seed): mean over horizons, then origins
    o = df.groupby(["setting", "method", "experiment", "seed", "origin"]).mean(numeric_only=True)
    es = o.groupby(["setting", "method", "experiment", "seed"]).mean()
    e = es.groupby(["setting", "method", "experiment"]).mean()      # seed mean
    base_name, cand = p7["strongest_baseline"], p7["primary_candidate"]

    text = ["# Phase 7 tables", "",
            "Primary RMSE in cells mm⁻² (mean over horizons, then origins 6–48, then the 8 "
            "held-out experiments with equal weight; seeds averaged within an experiment). "
            "'better/worse' counts experiments against the strongest baseline "
            f"(`{base_name}`) in the same setting.", ""]

    main = []
    for s in settings:
        for m in methods:
            if (s, m) not in e.index.droplevel(2).unique():
                continue
            x = e.loc[(s, m)]
            row = {"setting": s, "method": m, "RMSE": x["rmse"].mean(),
                   "SD over experiments": x["rmse"].std()}
            per_seed = es.loc[(s, m)].groupby("seed")["rmse"].mean()
            row["SD over seeds"] = per_seed.std() if len(per_seed) > 1 else np.nan
            main_baseline = (
                "offline_rawframe_corrected"
                if s == "full" and (s, "offline_rawframe_corrected")
                in e.index.droplevel(2).unique()
                else base_name
            )
            if (s, main_baseline) in e.index.droplevel(2).unique() and m != main_baseline:
                b = e.loc[(s, main_baseline)]["rmse"]
                diff = (x["rmse"] - b.reindex(x.index)).dropna()
                row["baseline_method"] = main_baseline
                row["Δ vs baseline"] = diff.mean()
                row["better/worse"] = f"{int((diff < 0).sum())}/{int((diff > 0).sum())}"
            row.update({"MAE": x["mae"].mean(), "rel. L2": x["rel_l2"].mean(),
                        "front (µm)": x["front_um"].mean(),
                        "coverage90": x["coverage90"].mean(), "width90": x["width90"].mean(),
                        "spread-error corr": x["spread_error_corr"].mean(),
                        "origin RMSE": x["analysis_rmse"].mean(),
                        "origin cov90": x["analysis_cov90"].mean()})
            main.append(row)
    main = pd.DataFrame(main).set_index(["setting", "method"])
    text += ["## All methods by setting", "", md(main), ""]

    # promotion rule
    prom = []
    for s in settings:
        have = e.index.droplevel(2).unique()
        if (s, cand) not in have or (s, base_name) not in have:
            continue
        c, b = e.loc[(s, cand)]["rmse"], e.loc[(s, base_name)]["rmse"]
        diff = (c - b.reindex(c.index)).dropna()
        cs = es.loc[(s, cand)]["rmse"].groupby("seed").mean()
        bs = es.loc[(s, base_name)]["rmse"].groupby("seed").mean()
        seeds_ok = all(cs[k] < bs[k] for k in cs.index if k in bs.index)
        a = c.mean() < b.mean()
        nb = int((diff < 0).sum())
        prom.append({"setting": s, "candidate": c.mean(), "baseline": b.mean(),
                     "(a) lower mean": a,
                     f"(b) better in ≥{p7['promotion']['min_experiments_better']}/8": nb >=
                     p7["promotion"]["min_experiments_better"],
                     "experiments better": nb, "(c) every seed": seeds_ok,
                     "promoted": bool(a and nb >= p7["promotion"]["min_experiments_better"]
                                      and seeds_ok)})
    prom = pd.DataFrame(prom).set_index("setting")
    text += [f"## Promotion rule for `{cand}` against `{base_name}`", "", md(prom), ""]

    # Phase 8 extension: evaluate the identifiable-subspace method separately from
    # Phase 7's original pre-registered candidate. Baseline artifacts may be loaded
    # from an immutable prior results directory (see --baseline-dir).
    subspace_candidate = "kf_state_subspace"
    subspace_prom = []
    minimum = p7["promotion"]["min_experiments_better"]
    have = e.index.droplevel(2).unique()
    rank_by_setting = {}
    for result_file in sorted((out_dir / "main").glob("*.json*")):
        rec = load_json(result_file)
        sub = rec.get("parameter_subspace")
        if sub is not None:
            rank_by_setting.setdefault(rec["setting"], {})[int(rec["experiment"])] = int(
                sub.get("rank", 0)
            )
    for sname in settings:
        # Full observations have a stronger raw-frame correction reference.
        subspace_baseline = (
            "offline_rawframe_corrected"
            if sname == "full" and (sname, "offline_rawframe_corrected") in have
            else base_name
        )
        if (sname, subspace_candidate) not in have or (sname, subspace_baseline) not in have:
            continue
        c = e.loc[(sname, subspace_candidate)]["rmse"]
        b = e.loc[(sname, subspace_baseline)]["rmse"]
        diff = (c - b.reindex(c.index)).dropna()
        cs = es.loc[(sname, subspace_candidate)]["rmse"].groupby("seed").mean()
        bs = es.loc[(sname, subspace_baseline)]["rmse"].groupby("seed").mean()
        shared_seeds = set(cs.index) & set(bs.index)
        seeds_ok = bool(shared_seeds) and all(cs[k] < bs[k] for k in shared_seeds)
        lower_mean = bool(c.mean() < b.mean())
        better = int((diff < 0).sum())
        active_folds = sum(
            rank_by_setting.get(sname, {}).get(int(k), 0) > 0 for k in c.index
        )
        active_directions = sum(
            rank_by_setting.get(sname, {}).get(int(k), 0) for k in c.index
        )
        subspace_prom.append({
            "setting": sname, "candidate": c.mean(), "baseline": b.mean(),
            "baseline_method": subspace_baseline,
            "lower_mean": lower_mean, f"better_in_≥{minimum}_of_8": better >= minimum,
            "experiments_better": better, "every_shared_seed": seeds_ok,
            "active_parameter_folds": active_folds,
            "active_parameter_directions_sum": active_directions,
            "promoted": bool(
                active_folds >= minimum and lower_mean and better >= minimum and seeds_ok
            ),
        })
    if subspace_prom:
        subspace_prom_df = pd.DataFrame(subspace_prom).set_index("setting")
        text += [
            "## Phase 8 exploratory promotion: identifiable-subspace Twin",
            "",
            f"`{subspace_candidate}` is compared with the matched strongest baseline: "
            "`offline_rawframe_corrected` for full-frame observations and "
            f"`{base_name}` for sparse observations. Promotion additionally requires "
            f"non-zero parameter directions in at least {minimum}/8 outer folds; a "
            "rank-zero run is the state-only Twin, not a parameter-adaptive Twin. "
            "This does not revise Phase 7's pre-registered decision.",
            "", md(subspace_prom_df), "",
        ]

    # Phase 9: nested correction trained on cross-fitted state-Twin residuals.
    hybrid_candidate = "twin_state_nested_corrected"
    hybrid_prom = []
    selected_records = {}
    for result_file in sorted((out_dir / "twin_corrected").glob("*.json*")):
        rec = load_json(result_file)
        selected_records.setdefault(rec["setting"], {}).setdefault(
            int(rec["experiment"]), []
        ).append(str(rec["selected"]))
    for sname in settings:
        hybrid_baseline = (
            "offline_rawframe_corrected"
            if sname == "full" and (sname, "offline_rawframe_corrected") in have
            else base_name
        )
        if (sname, hybrid_candidate) not in have or (sname, hybrid_baseline) not in have:
            continue
        c = e.loc[(sname, hybrid_candidate)]["rmse"]
        b = e.loc[(sname, hybrid_baseline)]["rmse"]
        diff = (c - b.reindex(c.index)).dropna()
        cs = es.loc[(sname, hybrid_candidate)]["rmse"].groupby("seed").mean()
        bs = es.loc[(sname, hybrid_baseline)]["rmse"].groupby("seed").mean()
        shared_seeds = set(cs.index) & set(bs.index)
        seeds_ok = bool(shared_seeds) and all(cs[k] < bs[k] for k in shared_seeds)
        active_folds = sum(
            sum(name != "none" for name in selected_records.get(sname, {}).get(int(k), []))
            >= max(1, (len(selected_records.get(sname, {}).get(int(k), [])) + 1) // 2)
            for k in c.index
        )
        lower_mean = bool(c.mean() < b.mean())
        better = int((diff < 0).sum())
        hybrid_prom.append({
            "setting": sname, "candidate": c.mean(), "baseline": b.mean(),
            "baseline_method": hybrid_baseline, "lower_mean": lower_mean,
            f"better_in_≥{minimum}_of_8": better >= minimum,
            "experiments_better": better, "every_shared_seed": seeds_ok,
            "active_correction_folds": active_folds,
            "promoted": bool(
                active_folds >= minimum and lower_mean and better >= minimum and seeds_ok
            ),
        })
    if hybrid_prom:
        hybrid_prom_df = pd.DataFrame(hybrid_prom).set_index("setting")
        text += [
            "## Phase 9 exploratory promotion: nested state-Twin correction",
            "",
            f"`{hybrid_candidate}` is compared with the matched strongest baseline: "
            "`offline_rawframe_corrected` for full observations and "
            f"`{base_name}` for sparse observations. Promotion requires a selected "
            f"non-zero correction in at least {minimum}/8 outer folds, lower aggregate "
            "RMSE, improvement in at least six folds, and lower mean RMSE for every "
            "shared seed.",
            "", md(hybrid_prom_df), "",
        ]

    # per experiment, key methods
    key = [
        m for m in ["offline_static", base_name, "kf_state", "kf_disc", cand,
                    "kf_state_subspace", "twin_state_nested_corrected"] if m in methods
    ]
    pe = e["rmse"].unstack("method")[key]
    text += ["## Primary RMSE per held-out experiment (seed mean)", "", md(pe), ""]

    # horizon profile
    df["horizon bin (h)"] = pd.cut(df["horizon_h"], [0, 1, 2, 4, 8, 12, 16, 24])
    hb = (df.groupby(["setting", "method", "experiment", "seed", "horizon bin (h)"],
                     observed=True)["rmse"].mean()
          .groupby(["setting", "method", "horizon bin (h)"], observed=True).mean()
          .unstack("horizon bin (h)"))
    hb = hb.loc[[(s, m) for s in settings for m in key if (s, m) in hb.index]]
    text += ["## RMSE by horizon (mean over experiments, origins, seeds)", "", md(hb), ""]

    # origin profile
    ob = (o["rmse"].groupby(["setting", "method", "origin"]).mean().unstack("origin"))
    ob = ob.loc[[(s, m) for s in settings for m in key if (s, m) in ob.index]]
    text += ["## RMSE by forecast origin (frame)", "", md(ob), ""]

    if not diag.empty:
        dg = diag.groupby(["setting", "method"])[
            ["nis_mean", "nis_median", "nis_last10_mean", "innovation_rms_mean",
             "pred_sd_rms_mean", "omega_min_eig", "omega_max_eig"]].agg(
            {"nis_mean": "mean", "nis_median": "median", "nis_last10_mean": "mean",
             "innovation_rms_mean": "mean", "pred_sd_rms_mean": "mean",
             "omega_min_eig": "min", "omega_max_eig": "max"})
        text += ["## Filter diagnostics (NIS = mean squared normalised innovation per "
                 "observation; 1 = consistent)", "", md(dg, 3), ""]
    if not rt.empty:
        r = rt.groupby(["setting", "method"])["seconds"].mean().unstack("method")
        text += ["## Runtime per held-out experiment (s; 5 origins; 2-core CPU)", "",
                 md(r[[m for m in ORDER if m in r.columns]], 2), ""]
    (out_dir / "tables.md").write_text("\n".join(text))
    e.reset_index().to_csv(out_dir / "per_experiment.csv", index=False)
    print("\n".join(text))
