"""Phase 10 summary tables: synthetic recovery, real-data identifiability, leave-one-out.

    PYTHONPATH=src python scripts/phase10_summary.py [synthetic|real|loo|all]
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "reports/experiments"
OUT = EXP / "phase10"
Z90 = 1.6448536269514722
NAMES = ("D", "r", "K")
PSI = ("c", "ℓ", "K")


def read_jsonl(path):
    out = []
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                out.append(json.loads(line))
    except EOFError:
        pass
    return out


def md(df: pd.DataFrame, digits: int = 2) -> str:
    d = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    cols = [str(c) for c in d.columns]

    def f(v):
        if isinstance(v, float | np.floating):
            return "—" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    return "\n".join([f"| {' | '.join(cols)} |", "|" + "---|" * len(cols)]
                     + [f"| {' | '.join(f(v) for v in r)} |" for r in d.itertuples(index=False)])


# ------------------------------------------------------------------ synthetic

def synthetic_frame(out_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(out_dir.glob("records_shard*.jsonl.gz")):
        for r in read_jsonl(f):
            err = np.asarray(r["fit"]["phi"]) - np.asarray(r["phi_true"])
            perr = np.asarray(r["fit"]["psi"]) - np.asarray(r["psi_true"])
            row = {k: r[k] for k in ("kind", "geometry", "params", "pattern", "noise", "seed",
                                     "ic", "n_obs", "seconds")}
            row["window"] = f"{r['window'][0]}-{r['window'][1]}"
            row["max_u_over_K"] = r["max_density_frac_K"]
            for i in range(3):
                for kind in ("naive", "robust"):
                    sd = r["fit"][kind]["sd_phi"][i]
                    sq = r["fit"][kind]["sd_psi"][i]
                    row[f"z_{kind}_{NAMES[i]}"] = err[i] / sd if sd > 0 else np.inf
                    row[f"zpsi_{kind}_{PSI[i]}"] = perr[i] / sq if sq > 0 else np.inf
                row[f"err_{NAMES[i]}"] = err[i]
                row[f"err_psi_{PSI[i]}"] = perr[i]
                row[f"post_err_{NAMES[i]}"] = r["posterior_robust"]["phi"][i] - r["phi_true"][i]
                row[f"post_sd_{NAMES[i]}"] = r["posterior_robust"]["sd_phi"][i]
            row["corr_Dr_robust"] = r["fit"]["robust"]["corr_phi"][0][1]
            row["corr_cl_robust"] = r["fit"]["robust"]["corr_psi"][0][1]
            row["cond_phi"] = r["fit"]["robust"]["cond_info_phi"]
            row["cond_psi"] = r["fit"]["robust"]["cond_info_psi"]
            row["rank_robust"] = r["posterior_robust"]["rank"]
            row["rank_naive"] = r["posterior_naive"]["rank"]
            row["jac_rank"] = r["fit"]["jacobian_rank"]
            row["multistart_spread"] = float(np.ptp(np.asarray(r["fit"]["multistart_phi"]),
                                                    axis=0).max())
            rows.append(row)
    return pd.DataFrame(rows)


def _agg(g):
    out = {"n": len(g)}
    for p in NAMES:
        out[f"bias log{p}"] = g[f"err_{p}"].mean()
        out[f"RMSE log{p}"] = np.sqrt((g[f"err_{p}"] ** 2).mean())
    for p in NAMES:
        out[f"cov90 naive {p}"] = (g[f"z_naive_{p}"].abs() <= Z90).mean()
        out[f"cov90 robust {p}"] = (g[f"z_robust_{p}"].abs() <= Z90).mean()
    out["informed rank (mean)"] = g["rank_robust"].mean()
    out["naive-information rank (mean)"] = g["rank_naive"].mean()
    out["corr(logD,logr)"] = g["corr_Dr_robust"].mean()
    out["corr(logc,logℓ)"] = g["corr_cl_robust"].mean()
    out["cond φ / cond ψ (median)"] = (g["cond_phi"] / g["cond_psi"]).median()
    out["multistart spread max"] = g["multistart_spread"].max()
    return pd.Series(out)


def synthetic_summary(out_dir: Path = OUT / "synthetic") -> str:
    df = synthetic_frame(out_dir)
    if df.empty:
        return "no synthetic records"
    df.to_csv(out_dir / "records.csv", index=False)
    main = df[df.kind == "main"]
    text = ["# Phase 10 synthetic parameter recovery", "",
            f"{len(df)} fits ({', '.join(f'{k}: {v}' for k, v in df.kind.value_counts().items())}). "  # noqa: E501
            "Errors are estimate − truth in log units; coverage of central 90 % intervals "
            "from the naive (independent-pixel) and cluster-robust covariances. 'Informed "
            "rank' counts prior-whitened directions where the robust information is at least "
            "the prior's (prior SD 0.5 in each log-parameter).", ""]
    for keys, title in ((["pattern"], "Main grid by observation pattern"),
                        (["pattern", "window"], "Main grid by pattern and window"),
                        (["noise"], "Main grid by observation noise"),
                        (["params"], "Main grid by true parameter set")):
        t = main.groupby(keys).apply(_agg, include_groups=False)
        text += [f"## {title}", "", md(t), ""]
    for kind, title in (("exact_ic", "Exact initial state (no state error), medium noise"),
                        ("geometry", "Initial geometries, window 0–36, medium noise"),
                        ("k_unidentifiable", "Deliberately unidentifiable K (8 % of K, 2 h)"),
                        ("misspecified", "Misspecified truth: r(t) falls 0.45 → 0.15 h⁻¹")):
        sub = df[df.kind == kind]
        if sub.empty:
            continue
        keys = ["geometry", "pattern"] if kind == "geometry" else ["pattern", "window"]
        text += [f"## {title}", "", md(sub.groupby(keys).apply(_agg, include_groups=False)), ""]
    # gated posterior accuracy vs truth (robust gate), main grid
    post = main.groupby("pattern").apply(lambda g: pd.Series({
        **{f"|post err| log{p}": g[f"post_err_{p}"].abs().mean() for p in NAMES},
        **{f"cov90 post {p}": (g[f"post_err_{p}"].abs() <= Z90 * g[f"post_sd_{p}"]).mean()
           for p in NAMES}}), include_groups=False)
    text += ["## Gated posterior (robust information, prior SD 0.5) against the truth", "",
             md(post), ""]
    ic = []
    for f in sorted(out_dir.glob("ic_shard*.jsonl.gz")):
        ic += read_jsonl(f)
    if ic:
        rows = []
        for r in ic:
            e = np.asarray(r["phi_hat"]) - np.asarray(r["phi_true"])
            sd = np.asarray(r["sd_total_phi"])
            pe = np.asarray(r["posterior_phi"]) - np.asarray(r["phi_true"])
            ps = np.asarray(r["posterior_sd_phi"])
            rows.append({"pattern": r["pattern"], "window": f"{r['window'][0]}-{r['window'][1]}",
                         **{f"cov90 total {p}": abs(e[i]) <= Z90 * sd[i]
                            for i, p in enumerate(NAMES)},
                         **{f"sd_IC {p}": r["sd_ic_phi"][i] for i, p in enumerate(NAMES)},
                         **{f"cov90 post {p}": abs(pe[i]) <= Z90 * ps[i]
                            for i, p in enumerate(NAMES)},
                         **{f"|post err| {p}": abs(pe[i]) for i, p in enumerate(NAMES)},
                         "rank_total": r["rank_total"]})
        icdf = pd.DataFrame(rows)
        icdf.to_csv(out_dir / "initial_state_check.csv", index=False)
        t = icdf.groupby("pattern").mean(numeric_only=True)
        t.insert(0, "n", icdf.groupby("pattern").size())
        text += ["## Amendment A1 check: robust + initial-state uncertainty (medium noise)", "",
                 md(t), ""]
    (out_dir / "tables.md").write_text("\n".join(text))
    return "\n".join(text)


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("synthetic", "all"):
        print(synthetic_summary())
    if what in ("real", "all"):
        print(real_summary())
    if what in ("loo", "all"):
        print(loo_summary())


def real_summary() -> str:          # defined below
    return _real_summary()


def loo_summary() -> str:
    return _loo_summary()


def _ci_width(grid, delta, thr=1.92):
    """Width of {ψ : Δcost ≤ thr} on the profile grid (linear interpolation); inf if open."""
    g, d = np.asarray(grid), np.asarray(delta)
    inside = d <= thr
    if not inside.any():          # profile never returns to the optimum (refit failure)
        return np.nan
    if inside[0] or inside[-1]:
        return np.inf
    i0, i1 = np.flatnonzero(inside)[[0, -1]]
    lo = np.interp(thr, [d[i0], d[i0 - 1]], [g[i0], g[i0 - 1]])
    hi = np.interp(thr, [d[i1], d[i1 + 1]], [g[i1], g[i1 + 1]])
    return float(hi - lo)


def _real_summary() -> str:
    from scipy.stats import chi2  # noqa: PLC0415
    rd = OUT / "real"
    w = json.loads((rd / "windows.json").read_text())
    text = ["# Phase 10 identifiability on the real MDCK experiments", "",
            "Each fit uses one experiment's recorded frames only, from the recorded frame at "
            "the window start, with noise SD from second temporal differences. Front "
            "coordinates: c = 2√(Dr), ℓ = √(D/r).", ""]
    rows = []
    for k, e in w["experiments"].items():
        for win, r in e["windows"].items():
            rows.append({"experiment": int(k), "geometry": e["geometry"], "window": win,
                         "kind": r["kind"], **{f"log{n}": r["phi"][i] for i, n in enumerate(NAMES)},
                         **{f"log{n}_psi": r["psi"][i] for i, n in enumerate(PSI)},
                         **{f"naive sd log{n}": r["naive"]["sd_phi"][i] for i, n in enumerate(NAMES)},  # noqa: E501
                         **{f"robust sd log{n}": r["robust"]["sd_phi"][i] for i, n in enumerate(NAMES)},  # noqa: E501
                         **{f"robust sd log{n}_psi": r["robust"]["sd_psi"][i]
                            for i, n in enumerate(PSI)},
                         "robust/naive sd (median)": float(np.median(r["robust_over_naive_sd_phi"])),  # noqa: E501
                         "corr(logD,logr) naive": r["naive"]["corr_phi"][0][1],
                         "corr(logD,logr) robust": r["robust"]["corr_phi"][0][1],
                         "corr(logc,logℓ) robust": r["robust"]["corr_psi"][0][1],
                         "cond φ (robust)": r["robust"]["cond_info_phi"],
                         "cond ψ (robust)": r["robust"]["cond_info_psi"],
                         "jacobian rank": r["jacobian_rank"],
                         "informed rank (prior sd 0.5)": r["informed_rank_vs_sd0.5"],
                         "multistart spread": float(np.ptp(np.asarray(r["multistart_phi"]), 0).max()),  # noqa: E501
                         "u_max/K": np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(rd / "windows.csv", index=False)
    g = df[df.kind == "growing_windows"]
    cols = ["robust/naive sd (median)", "corr(logD,logr) naive", "corr(logD,logr) robust",
            "corr(logc,logℓ) robust", "cond φ (robust)", "cond ψ (robust)", "jacobian rank",
            "informed rank (prior sd 0.5)", "multistart spread"]
    text += ["## Growing windows: information and conditioning (median over 8 experiments)", "",
             md(g.groupby("window", sort=False)[cols].median()), ""]
    text += ["## Growing windows: estimates (mean ± SD over experiments)", "",
             md(g.groupby("window", sort=False)[[f"log{n}" for n in NAMES]
                                                + [f"log{n}_psi" for n in PSI]]
                .agg(lambda x: f"{x.mean():.2f} ± {x.std():.2f}")), ""]
    # drift across sliding windows
    sl = df[df.kind == "sliding_windows"]
    drows = []
    for k, gk in sl.groupby("experiment"):
        for coord, sdcol in [(f"log{n}", f"robust sd log{n}") for n in NAMES] + \
                            [(f"log{n}_psi", f"robust sd log{n}_psi") for n in PSI]:
            x, s_ = gk[coord].to_numpy(), gk[sdcol].to_numpy()
            wgt = 1 / s_**2
            xbar = (wgt * x).sum() / wgt.sum()
            c2 = float(((x - xbar) ** 2 * wgt).sum())
            drows.append({"experiment": k, "coordinate": coord, "range": float(np.ptp(x)),
                          "first": x[0], "last": x[-1], "last - first": x[-1] - x[0],
                          "chi2/df": c2 / (len(x) - 1),
                          "p": float(chi2.sf(c2, len(x) - 1)),
                          "median robust sd": float(np.median(s_))})
    dd = pd.DataFrame(drows)
    dd.to_csv(rd / "drift.csv", index=False)
    text += ["## Drift across sliding 4-h windows (0–12, …, 60–76): constant-parameter test "
             "with robust SDs", "",
             md(dd.groupby("coordinate", sort=False).agg(
                 range_median=("range", "median"),
                 last_minus_first_mean=("last - first", "mean"),
                 chi2_df_median=("chi2/df", "median"),
                 experiments_p_below_0_01=("p", lambda p: int((p < 0.01).sum())),
                 robust_sd_median=("median robust sd", "median"))), "",
             "Per-experiment values in drift.csv. A constant parameter gives χ²/df ≈ 1.",
             ""]
    # hierarchical structure, full window
    full = df[df.window == "0-76"]
    hrows = []
    for coord, sdcol in [(f"log{n}", f"robust sd log{n}") for n in NAMES] + \
                        [(f"log{n}_psi", f"robust sd log{n}_psi") for n in PSI]:
        between = full[coord].std(ddof=1)
        within = full[sdcol].median()
        hrows.append({"coordinate": coord, "between-experiment SD": between,
                      "median within-experiment robust SD": within,
                      "shrinkage to population": within**2 / (within**2 + between**2),
                      "circular mean": full[full.geometry == "circular"][coord].mean(),
                      "triangular mean": full[full.geometry == "triangular"][coord].mean()})
    text += ["## Hierarchical structure (0–76 window, 8 experiments)", "",
             md(pd.DataFrame(hrows).set_index("coordinate"), 3), ""]
    bp = rd / "bootstrap.json"
    if bp.exists():
        b = json.loads(bp.read_text())
        brows = []
        for k, r in b["experiments"].items():
            for i, n in enumerate(NAMES):
                brows.append({"experiment": k, "parameter": f"log{n}",
                              "naive sd": r["naive_sd_phi"][i], "robust sd": r["robust_sd_phi"][i],
                              "block-bootstrap sd": r["bootstrap_sd_phi"][i]})
            for i, n in enumerate(PSI):
                brows.append({"experiment": k, "parameter": f"log{n} (front)",
                              "naive sd": r["naive_sd_psi"][i], "robust sd": r["robust_sd_psi"][i],
                              "block-bootstrap sd": r["bootstrap_sd_psi"][i]})
        text += [f"## Moving-block bootstrap check (window {b['config']['window']}, "
                 f"{b['config']['replicates']} replicates, blocks of "
                 f"{b['config']['block_frames']} frames)", "",
                 md(pd.DataFrame(brows).set_index(["experiment", "parameter"]), 4), ""]
    pp = rd / "profiles.json"
    if pp.exists():
        pr = json.loads(pp.read_text())
        prow = []
        for k, wins in pr["experiments"].items():
            for win, r in wins.items():
                for i, n in enumerate(PSI):
                    pf = r["profiles"][str(i)]
                    # cost is 0.5·Σ((pred − y)/noise_sd)²; Δ(−log L) rescales by the
                    # fitted residual variance (same scaling as the naive information)
                    delta = (np.asarray(pf["cost"]) - min(np.min(pf["cost"]), r["cost_hat"])
                             ) * (r["noise_sd"] / r["sigma_hat"]) ** 2
                    adj = (r["naive_sd_psi"][i] / r["robust_sd_psi"][i]) ** 2
                    prow.append({"experiment": k, "window": win, "coordinate": f"log{n}",
                                 "max Δcost on ±1": float(delta.max()),
                                 "95% width naive": _ci_width(pf["grid"], delta),
                                 "95% width adjusted": _ci_width(pf["grid"], delta * adj)})
        pdf = pd.DataFrame(prow)
        pdf.to_csv(rd / "profiles.csv", index=False)
        text += ["## Profile likelihoods in front coordinates (median over experiments)", "",
                 "Δcost = ½Σr²/σ² above its minimum; 95 % intervals use Δ ≤ 1.92. 'Adjusted' "
                 "rescales Δ by (naive/robust SD)², the information lost to residual "
                 "correlation; inf = the interval leaves the ±1 grid.", "",
                 md(pdf.groupby(["window", "coordinate"])[["max Δcost on ±1", "95% width naive",
                                                           "95% width adjusted"]].median(), 3), ""]
    (rd / "tables.md").write_text("\n".join(text))
    return "\n".join(text)


LOO_METHODS = ("kf_state", "twin_pop_future", "twin_param_all", "twin_param_window",
               "twin_param_hier")
METRICS = ("rmse", "mae", "rel_l2", "front_um", "coverage90", "width90", "spread_error_corr")
HORIZON_BINS = [(0, 4), (4, 8), (8, 16), (16, 24)]


def _load(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


def loo_frames(loo_dir: Path):
    """Long tables: per-horizon scores, and per-origin parameter records."""
    rows, prow = [], []
    for f in sorted(loo_dir.glob("*_fold_*.json*")):
        rec = _load(f)
        key = {"setting": rec["setting"], "seed": rec["seed"], "experiment": rec["experiment"]}
        for m, origins in rec["methods"].items():
            for o, s in origins.items():
                for h in range(len(s["rmse"])):
                    rows.append({**key, "method": m, "origin": int(o), "horizon_h": (h + 1) / 3,
                                 **{k: (s[k][h] if s.get(k) is not None and s[k][h] is not None
                                        else np.nan) for k in METRICS},
                                 "param_var_share": s.get("param_var_share", np.nan)})
        for o, p in rec["params"].items():
            own = np.asarray(p["own_future_psi_for_scoring"])
            base = {**key, "origin": int(o), "gated_rank": p["gated_rank"],
                    "n_informed_psi": int(np.sum(p["informed_psi"])),
                    **{f"informed_{PSI[i]}": bool(p["informed_psi"][i]) for i in range(3)},
                    **{f"beta_{PSI[i]}": p["hier"]["beta"][i] for i in range(3)},
                    **{f"lam{i}": p["gated_lambda"][i] for i in range(3)},
                    **{f"robust_sd_{PSI[i]}": p["fit"]["robust"]["sd_psi"][i] for i in range(3)},
                    **{f"total_sd_{PSI[i]}": p["total_sd_psi"][i] for i in range(3)}}
            for m in LOO_METHODS:
                est, sd = np.asarray(p["psi"][m]), np.asarray(p["sd_psi"][m])
                prow.append({**base, "method": m,
                             **{f"err_{PSI[i]}": est[i] - own[i] for i in range(3)},
                             **{f"z_{PSI[i]}": (est[i] - own[i]) / sd[i] if sd[i] > 0 else np.nan
                                for i in range(3)}})
    return pd.DataFrame(rows), pd.DataFrame(prow)


def _protocol_mean(df: pd.DataFrame, by=("setting", "method")):
    """Track A protocol: mean over horizons, then origins; seeds within experiment."""
    by = list(by)
    o = df.groupby(by + ["experiment", "seed", "origin"]).mean(numeric_only=True)
    es = o.groupby(by + ["experiment", "seed"]).mean()
    e = es.groupby(by + ["experiment"]).mean()
    return es, e


def _external_baselines() -> pd.DataFrame:
    """Per-experiment primary metric of the historical Phase 7 and Phase 9 artifacts."""
    p9 = pd.read_csv(EXP / "phase9_artifact/per_experiment.csv")
    keep = ["offline_static", "offline_static_corrected", "offline_rawframe_corrected",
            "twin_state_nested_corrected", "kf_state", "kf_state_subspace", "persistence"]
    p9 = p9[p9.method.isin(keep)].copy()
    p9["method"] = "hist:" + p9["method"]
    return p9.set_index(["setting", "method", "experiment"])


def _loo_summary() -> str:  # noqa: PLR0915
    import yaml  # noqa: PLC0415
    loo_dir = OUT / "loo"
    df, par = loo_frames(loo_dir)
    if df.empty:
        return "no leave-one-out records"
    cfg = yaml.safe_load((ROOT / "configs/phase10_parameter_estimation.yaml").read_text())
    p7 = yaml.safe_load((ROOT / "configs/phase7_limited_obs.yaml").read_text())
    settings = [s["name"] for s in p7["settings"] if s["name"] in set(df.setting)]
    min_folds = cfg["promotion"]["min_folds"]
    es, e = _protocol_mean(df)
    ext = _external_baselines()
    have = e.index.droplevel(2).unique()
    n_rec = df.groupby(["setting"]).apply(
        lambda g: g[["experiment", "seed"]].drop_duplicates().shape[0], include_groups=False)

    text = ["# Phase 10 leave-one-experiment-out evaluation", "",
            "Primary RMSE in cells mm⁻²: mean over horizons, then origins 6, 12, 24, 36, 48, "
            "then the 8 held-out experiments with equal weight (seeds averaged within an "
            "experiment), as in Phase 7. All five Phase 10 methods start every forecast from "
            "the same Kalman-twin analysis (`kf_state`, Phase 10 solver) and differ only in "
            "the parameters used after the origin. `hist:` rows are the immutable Phase 7 "
            "and Phase 9 artifacts (Phase 9 artifact per-experiment table; previous solver, "
            "which changes these numbers by at most 0.3 %, see the report).", "",
            "Records per setting (experiment × seed): "
            + ", ".join(f"{s} {int(n_rec[s])}" for s in settings), ""]

    # --- main table
    main = []
    for s in settings:
        base = e.loc[(s, "kf_state")]["rmse"] if (s, "kf_state") in have else None
        for m in LOO_METHODS:
            if (s, m) not in have:
                continue
            x = e.loc[(s, m)]
            per_seed = es.loc[(s, m)].groupby("seed")["rmse"].mean()
            row = {"setting": s, "method": m, "RMSE": x["rmse"].mean(),
                   "SD over exps": x["rmse"].std(),
                   "SD over seeds": per_seed.std() if len(per_seed) > 1 else np.nan}
            if base is not None and m != "kf_state":
                d = (x["rmse"] - base.reindex(x.index)).dropna()
                row["Δ vs kf_state"] = d.mean()
                row["better/worse"] = f"{int((d < 0).sum())}/{int((d > 0).sum())}"
            row.update({"front (µm)": x["front_um"].mean(), "cov90": x["coverage90"].mean(),
                        "width90": x["width90"].mean(),
                        "spread-err corr": x["spread_error_corr"].mean(),
                        "param var share": x["param_var_share"].mean()})
            main.append(row)
        for hm in ("hist:persistence", "hist:offline_static", "hist:kf_state_subspace",
                   "hist:offline_static_corrected", "hist:offline_rawframe_corrected",
                   "hist:twin_state_nested_corrected"):
            if (s, hm) in ext.index.droplevel(2).unique():
                x = ext.loc[(s, hm)]
                main.append({"setting": s, "method": hm, "RMSE": x["rmse"].mean(),
                             "SD over exps": x["rmse"].std(), "front (µm)": x["front_um"].mean(),
                             "cov90": x["coverage90"].mean(), "width90": x["width90"].mean(),
                             "spread-err corr": x["spread_error_corr"].mean()})
    main = pd.DataFrame(main).set_index(["setting", "method"])
    main.to_csv(loo_dir / "main_table.csv")
    text += ["## All methods by setting", "", md(main, 2), ""]

    # --- per experiment
    pe = e["rmse"].unstack("experiment")
    pe.to_csv(loo_dir / "per_experiment.csv")
    hist = ext["rmse"].unstack("experiment")
    hist = hist[hist.index.get_level_values(1).isin(
        ["hist:offline_static_corrected", "hist:offline_rawframe_corrected",
         "hist:twin_state_nested_corrected"])]
    pe_all = pd.concat([pe, hist]).sort_index()
    pe_all = pe_all[pe_all.index.get_level_values(0).isin(settings)]
    text += ["## Per held-out experiment (primary RMSE)", "", md(pe_all, 1), ""]

    # --- per horizon
    df["hbin"] = pd.cut(df["horizon_h"], [b[0] for b in HORIZON_BINS] + [HORIZON_BINS[-1][1]],
                        labels=[f"{a}–{b} h" for a, b in HORIZON_BINS], include_lowest=True)
    hrows = []
    for (s, m, hb), g in df.groupby(["setting", "method", "hbin"], observed=True):
        _, eh = _protocol_mean(g.drop(columns=["hbin"]))
        hrows.append({"setting": s, "method": m, "horizon": hb,
                      "RMSE": eh["rmse"].mean(), "cov90": eh["coverage90"].mean()})
    hz = pd.DataFrame(hrows)
    hz.to_csv(loo_dir / "per_horizon.csv", index=False)
    hp = hz.pivot_table(index=["setting", "method"], columns="horizon", values="RMSE",
                        observed=True)
    hlabels = [f"{a}–{b} h" for a, b in HORIZON_BINS]
    hp = hp[[c for c in hlabels if c in hp.columns]]
    text += ["## Primary RMSE by forecast horizon", "", md(hp, 1), ""]
    hc = hz.pivot_table(index=["setting", "method"], columns="horizon", values="cov90",
                        observed=True)
    hc = hc[[c for c in hlabels if c in hc.columns]]
    text += ["## Nominal-90 % interval coverage by horizon", "", md(hc, 3), ""]

    # --- per origin (does adaptation help later, with more data?)
    o = df.groupby(["setting", "method", "experiment", "seed", "origin"]).mean(
        numeric_only=True).groupby(["setting", "method", "origin"])["rmse"].mean()
    text += ["## Primary RMSE by forecast origin (frame index)", "",
             md(o.unstack("origin"), 1), ""]

    # --- identifiability statistics
    p1 = par[par.method == "twin_param_hier"]
    ident = p1.groupby(["setting", "origin"]).agg(
        gated_rank=("gated_rank", "mean"), rank_pos=("gated_rank", lambda x: (x > 0).mean()),
        informed_c=("informed_c", "mean"), informed_l=("informed_ℓ", "mean"),
        informed_K=("informed_K", "mean"), lam_max=("lam0", "median"),
        robust_sd_c=("robust_sd_c", "median"), robust_sd_l=("robust_sd_ℓ", "median"),
        total_sd_c=("total_sd_c", "median"), total_sd_l=("total_sd_ℓ", "median"),
        beta_c=("beta_c", "mean"), beta_l=("beta_ℓ", "mean"), beta_K=("beta_K", "mean"))
    ident.to_csv(loo_dir / "identifiability_by_origin.csv")
    text += ["## Gated identifiability of past-window estimates (all experiments and seeds)",
             "", "`rank_pos`: share of (experiment, seed) with informed rank > 0; "
             "`informed_*`: share where that front coordinate's data variance is below its "
             "training-population variance; `beta_*`: past→future regression slope of the "
             "hierarchical predictor (shrunk correlation × SD ratio).", "", md(ident, 2), ""]

    # --- parameter prediction error vs the held-out experiment's own future-window fit
    perr = par.groupby(["setting", "method"]).agg(
        **{f"|err| {q}": (f"err_{q}", lambda x: np.nanmean(np.abs(x))) for q in PSI},
        **{f"cov90 {q}": (f"z_{q}", lambda x: np.nanmean(np.abs(x) <= Z90)) for q in PSI})
    perr.to_csv(loo_dir / "parameter_prediction.csv")
    text += ["## Future-parameter prediction error (log units) vs the held-out experiment's "
             "own future-window fit (scoring only)", "", md(perr, 3), ""]

    # --- promotion
    prom = []
    cand = "twin_param_hier"
    for s in settings:
        if (s, cand) not in have:
            continue
        c, b = e.loc[(s, cand)]["rmse"], e.loc[(s, "kf_state")]["rmse"]
        d = (c - b.reindex(c.index)).dropna()
        cs = es.loc[(s, cand)]["rmse"].groupby("seed").mean()
        bs = es.loc[(s, "kf_state")]["rmse"].groupby("seed").mean()
        ps = p1[p1.setting == s]
        # fold passes (a) if, averaged over seeds, rank > 0 at >= half the origins
        frac = ps.groupby(["experiment", "seed"])["gated_rank"].apply(
            lambda x: (x > 0).mean()).groupby("experiment").mean()
        folds_a = int((frac >= 0.5).sum())
        a = folds_a >= min_folds
        nb = int((d < 0).sum())
        seeds_ok = all(cs[k] < bs[k] for k in cs.index)
        bcrit = bool(c.mean() < b.mean() and nb >= min_folds and seeds_ok)
        row = {"setting": s, "folds with rank>0 at ≥½ origins": folds_a, "(a)": a,
               "candidate": c.mean(), "kf_state": b.mean(), "exps better": nb,
               "every seed": seeds_ok, "(b)": bcrit, "adaptation claimed": bool(a and bcrit)}
        matched = ("hist:offline_rawframe_corrected" if s == "full"
                   else "hist:offline_static_corrected")
        for lab, hm in (("matched corrected baseline", matched),
                        ("Phase 9 nested", "hist:twin_state_nested_corrected")):
            if (s, hm) in ext.index.droplevel(2).unique():
                h = ext.loc[(s, hm)]["rmse"]
                dd = (c - h.reindex(c.index)).dropna()
                row[f"Δ vs {lab}"] = dd.mean()
                row[f"better vs {lab}"] = int((dd < 0).sum())
        prom.append(row)
    prom = pd.DataFrame(prom).set_index("setting")
    prom.to_csv(loo_dir / "promotion.csv")
    n_b = int(prom["(b)"].sum()) if len(prom) else 0
    verdict = "run" if n_b >= 2 else "not run (pre-registered: needs ≥ 2)"
    text += ["## Pre-registered promotion rule for `twin_param_hier`", "", md(prom, 1), "",
             f"Criterion (b) holds in {n_b} setting(s); the nested correction on top of "
             f"`twin_param_hier` is {verdict}.",
             ""]
    out = "\n".join(text)
    (loo_dir / "tables.md").write_text(out)
    return out


if __name__ == "__main__":
    main()
