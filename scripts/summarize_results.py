"""Tables and figures from reports/experiments/*.json (Track A).

Writes CSV summaries to reports/experiments/ and PNG figures to reports/figures/.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FRAME_H = 1.0 / 3.0
LABELS = {"persistence": "Persistence", "offline_pde": "Fisher–KPP, no assimilation",
          "enkf_state": "EnKF, state only", "enkf_state_params": "EnKF, state + parameters",
          "pod_enkf_reduced": "POD-EnKF, reduced state",
          "twin_param": "Twin: frame insertion + parameter EnKF"}
COLORS = {"persistence": "#9e9e9e", "offline_pde": "#4c72b0", "enkf_state": "#8fb3d9",
          "enkf_state_params": "#c44e52", "pod_enkf_reduced": "#dd8452",
          "twin_param": "#2a9d8f"}


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})


def twin_tables(res: dict, out_csv: Path) -> dict:
    folds = res["folds"]
    methods = [m for m in LABELS if m in next(iter(folds.values()))]
    origins = sorted(int(o) for o in next(iter(folds.values()))[methods[0]]["origins"])
    rows, curves = [], {}
    for m in methods:
        for o in origins:
            per = np.array([f[m]["origins"][str(o)]["rmse"] for f in folds.values()])  # (E, H)
            fr = np.array([f[m]["origins"][str(o)]["front_um"] for f in folds.values()])
            cov = [f[m]["origins"][str(o)]["coverage90"] for f in folds.values()]
            cov = np.array(cov) if cov[0] else None
            curves[(m, o)] = per
            for h in range(per.shape[1]):
                rows.append({"method": m, "origin_h": round(o * FRAME_H, 2),
                             "horizon_h": round((h + 1) * FRAME_H, 2),
                             "rmse_mean": per[:, h].mean(), "rmse_sd": per[:, h].std(ddof=1),
                             "front_um_mean": np.nanmean(fr[:, h]),
                             "coverage90_mean": cov[:, h].mean() if cov is not None else "",
                             "n_experiments": per.shape[0]})
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {"methods": methods, "origins": origins, "curves": curves}


def fig_twin(res: dict, tab: dict, path: Path, panel_origins=(12, 36)):
    # Methods:
    # 1. Leave-one-experiment-out over the 8 MDCK experiments (50 x 50 block averages).
    # 2. Each method forecasts from the stated origin to the last frame using frames <= origin.
    # 3. RMSE of the ensemble mean (or point forecast) against the held-out frames, density units.
    # 4. Lines: mean over experiments; band: +/- 1 SD across experiments.
    fig, axes = plt.subplots(1, len(panel_origins), figsize=(7.2, 2.7), sharey=True)
    for ax, o in zip(axes, panel_origins, strict=True):
        for m in tab["methods"]:
            per = tab["curves"][(m, o)]
            h = np.arange(1, per.shape[1] + 1) * FRAME_H
            mu, sd = per.mean(0), per.std(0, ddof=1)
            ax.plot(h, mu, color=COLORS[m], lw=2.0 if m == "twin_param" else 1.3,
                    label=LABELS[m])
            ax.fill_between(h, mu - sd, mu + sd, color=COLORS[m], alpha=0.12, lw=0)
        ax.set_xlabel("Forecast horizon (h)")
        ax.set_title(f"Forecast issued at {o * FRAME_H:.0f} h")
        ax.margins(x=0.02)
    axes[0].set_ylabel("RMSE (density units)")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(path)
    plt.close(fig)


def fig_params(res: dict, path: Path):
    # Methods:
    # 1. Twin (frame insertion + parameter EnKF) assimilating every frame of each experiment.
    # 2. Line: ensemble mean of each physical parameter after each analysis; band: ensemble 5-95 %
    #    range approximated as mean log +/- 1.645 SD in log space.
    # 3. Prior mean is the average log-parameter of the other seven experiments' fits.
    names = [("D", "Diffusivity D (µm² h⁻¹)"), ("r", "Growth rate r (h⁻¹)"),
             ("K", "Carrying capacity K")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for k, f in res["folds"].items():
        p = f["twin_param"]["params"]
        t = np.array([q["frame"] for q in p]) * FRAME_H
        mlog = np.array([q["mean_log"] for q in p])
        slog = np.array([q["sd_log"] for q in p])
        circ = int(k) in (1, 2, 5, 6)
        c = "#4c72b0" if circ else "#dd8452"
        for i, ax in enumerate(axes):
            ax.plot(t, np.exp(mlog[:, i]), color=c, lw=1.0)
            ax.fill_between(t, np.exp(mlog[:, i] - 1.645 * slog[:, i]),
                            np.exp(mlog[:, i] + 1.645 * slog[:, i]), color=c, alpha=0.08, lw=0)
    for ax, (_, lab) in zip(axes, names, strict=True):
        ax.set_xlabel("Time assimilated (h)")
        ax.set_title(lab)
    axes[0].plot([], [], color="#4c72b0", label="circular")
    axes[0].plot([], [], color="#dd8452", label="triangular")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def active_tables(res: dict, out_csv: Path) -> list[dict]:
    runs = res["runs"]
    rows = []
    for b in sorted({r["budget"] for r in runs}):
        for s in ("uniform", "random", "uncertainty", "identifiability"):
            sel = [r for r in runs if r["budget"] == b and r["strategy"] == s]
            if not sel:
                continue
            # average random seeds within an experiment first
            exps = sorted({r["experiment"] for r in sel})
            rm = [np.mean([np.mean(r["scores"]["rmse"]) for r in sel if r["experiment"] == e])
                  for e in exps]
            sd = np.array([np.mean([r["final_param"]["sd_log"] for r in sel
                                    if r["experiment"] == e], axis=0) for e in exps])
            cov = [np.mean([np.mean(r["scores"]["coverage90"]) for r in sel
                            if r["experiment"] == e]) for e in exps]
            rows.append({"budget": b, "strategy": s, "rmse_mean": np.mean(rm),
                         "rmse_sd": np.std(rm, ddof=1), "sd_logD": sd[:, 0].mean(),
                         "sd_logr": sd[:, 1].mean(), "sd_logK": sd[:, 2].mean(),
                         "coverage90": np.mean(cov), "n_experiments": len(exps)})
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def fig_active(rows: list[dict], path: Path):
    # Methods:
    # 1. Each strategy assimilates B frames chosen in 0-16 h (plus the first frame) per experiment.
    # 2. After 16 h the ensemble forecasts to the last frame (25.3 h); RMSE averaged over them.
    # 3. Random schedules: mean of three seeds per experiment; points: mean over experiments.
    # 4. Right: posterior SD of log D after the last assimilated frame, mean over experiments.
    col = {"uniform": "#4c72b0", "random": "#9e9e9e", "uncertainty": "#55a868",
           "identifiability": "#c44e52"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for s, c in col.items():
        sel = [r for r in rows if r["strategy"] == s]
        if not sel:
            continue
        b = [r["budget"] for r in sel]
        axes[0].plot(b, [r["rmse_mean"] for r in sel], "o-", color=c, label=s, ms=4)
        axes[1].plot(b, [r["sd_logD"] for r in sel], "o-", color=c, ms=4)
    axes[0].set_ylabel("Forecast RMSE, 16–25 h")
    axes[1].set_ylabel("Posterior SD of log D")
    for ax in axes:
        ax.set_xlabel("Observation budget (frames)")
        ax.set_xticks(sorted({r["budget"] for r in rows}))
        ax.margins(0.08)
    axes[0].set_title("Forecast error under equal budgets")
    axes[1].set_title("Diffusivity uncertainty")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_spheroids(res: dict, path: Path):
    # Methods:
    # 1. MV3 spheroids in 2.4 mg/mL collagen, hourly bright-field frames (4TU dataset).
    # 2. Effective radius sqrt(area/pi) of the connected texture-segmented region, / frame 0.
    # 3. Grey dashed: series excluded by the radius check (drop > 15 % of R0 between frames).
    # 4. Right: mean absolute forecast error to the last frame / R0 over accepted spheroids,
    #    priors from the other spheroids of the same condition (leave one out).
    col = {"control": "#4c72b0", "mmp_inhibitor": "#dd8452", "tgf_beta": "#55a868"}
    lines = [("persistence", "persistence", "constant", "#9e9e9e", "-"),
             ("linear", "linear", "constant", "#8172b3", "-"),
             ("twin", "twin, constant speed", "constant", "#c44e52", "--"),
             ("offline", "prior, decelerating", "decelerating", "#4c72b0", "-"),
             ("offline", "prior, diffusive", "diffusive", "#55a868", "-"),
             ("twin", "twin, decelerating", "decelerating", "#c44e52", "-")]
    block = res["observables"]["effective"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for key, q in block["qc"].items():
        cond = key.split("/")[0]
        r = np.array(q["radius_px"])
        style = dict(color=col[cond], lw=1.0) if q["accepted"] else dict(color="#bdbdbd", lw=0.8,
                                                                          ls="--")
        axes[0].plot(np.arange(len(r)), r / r[0], **style)
    for cond, c in col.items():
        axes[0].plot([], [], color=c, label=cond.replace("_", " "))
    axes[0].plot([], [], color="#bdbdbd", ls="--", label="excluded (QC)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=7)
    axes[0].set_xlabel("Time (h)")
    axes[0].set_ylabel("Effective radius / R₀")
    axes[0].set_title("Projected invasion")
    origins = res["origins_frames"]
    for ax, cond in zip(axes[1:], ("control", "mmp_inhibitor"), strict=True):
        n = 0
        for method, label, model, c, ls in lines:
            runs = block["models"][model]
            keys = [k for k in runs if k.startswith(cond + "/")]
            n = len(keys)
            v = [np.mean([np.mean(runs[k]["origins"][str(o)][method]) for k in keys])
                 for o in origins]
            ax.plot(origins, v, marker="o", ms=3, color=c, ls=ls, label=label)
        ax.set_xlabel("Forecast origin (h)")
        ax.set_title(f"{cond.replace('_', ' ')} (n = {n})")
        ax.set_yscale("log")
        ax.set_yticks([0.03, 0.1, 0.3])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.margins(0.08)
    axes[1].set_ylabel("Mean |error| / R₀")
    axes[2].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def seed_table(paths: list[Path], out_csv: Path) -> list[dict]:
    """Mean RMSE over folds and horizons per method and origin, across filter seeds."""
    runs = [json.loads(p.read_text())["folds"] for p in paths]
    methods = [m for m in LABELS if m in next(iter(runs[0].values()))]
    origins = sorted(int(o) for o in next(iter(runs[0].values()))[methods[0]]["origins"])
    rows = []
    for m in methods:
        for o in origins:
            per_seed = [np.mean([np.mean(f[m]["origins"][str(o)]["rmse"]) for f in r.values()])
                        for r in runs]
            rows.append({"method": m, "origin_h": round(o * FRAME_H, 2), "n_seeds": len(runs),
                         "rmse_mean": np.mean(per_seed), "rmse_sd_across_seeds":
                         np.std(per_seed, ddof=1) if len(runs) > 1 else 0.0})
    wins = [sum(np.mean(f["twin_param"]["origins"][o]["rmse"])
                < np.mean(f["offline_pde"]["origins"][o]["rmse"])
                for f in r.values() for o in f["twin_param"]["origins"]) for r in runs]
    rows.append({"method": "twin_param_wins_vs_offline_of_40", "origin_h": "", "n_seeds": len(runs),
                 "rmse_mean": np.mean(wins), "rmse_sd_across_seeds": np.std(wins, ddof=1)
                 if len(runs) > 1 else 0.0})
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def gbm_summary(res: dict, out_csv: Path, fig_path: Path) -> list[dict]:
    # Methods:
    # 1. PREDICT-GBM patients streamed in archive order; patients without necrotic or enhancing
    #    recurrence, or that failed to load, are left out (count in the CSV).
    # 2. Coverage = fraction of necrotic + enhancing recurrence voxels inside each plan; all plans
    #    have the volume of the standard plan.
    # 3. "fkpp" is this project's heterogeneous Fisher-KPP plan fitted to the pre-op scan only.
    # 4. Points: patients; bar: median.
    pts = {k: v for k, v in res["patients"].items() if "coverage" in v
           and v["recurrence_voxels"] > 0}
    from scipy.stats import wilcoxon

    plans = list(dict.fromkeys(p for v in pts.values() for p in v["coverage"]))
    rows = []
    for pl in plans:
        cov = np.array([v["coverage"].get(pl, np.nan) for v in pts.values()], dtype=float)
        std = np.array([v["coverage"]["standard"] for v in pts.values()], dtype=float)
        ok = np.isfinite(cov) & np.isfinite(std)
        diff = cov[ok] - std[ok]
        p_val = (float(wilcoxon(diff).pvalue) if pl != "standard" and np.any(diff != 0)
                 else float("nan"))
        rows.append({"plan": pl, "n": int(ok.sum()), "mean": float(cov[ok].mean()),
                     "median": float(np.median(cov[ok])),
                     "share_full_coverage": float(np.mean(cov[ok] >= 0.999)),
                     "better_than_standard": int((cov[ok] > std[ok] + 1e-9).sum()),
                     "worse_than_standard": int((cov[ok] < std[ok] - 1e-9).sum()),
                     "wilcoxon_p_vs_standard": p_val,
                     "excluded_patients": len(res["patients"]) - len(pts)})
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    rng = np.random.default_rng(0)
    for i, pl in enumerate(plans):
        cov = np.array([v["coverage"].get(pl, np.nan) for v in pts.values()], dtype=float)
        cov = cov[np.isfinite(cov)]
        c = "#c44e52" if pl == "fkpp" else "#4c72b0" if pl == "standard" else "#9e9e9e"
        ax.scatter(i + rng.uniform(-0.15, 0.15, cov.size), cov, s=6, color=c, alpha=0.5, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(cov)] * 2, color="black", lw=1.5)
    ax.set_xticks(range(len(plans)))
    ax.set_xticklabels(["this work (F-KPP)" if p == "fkpp" else p for p in plans])
    ax.set_ylabel("Recurrence covered")
    ax.set_title(f"Iso-volumetric plans, first {len(res['patients'])} PREDICT-GBM patients "
                 f"(n = {len(pts)} with recurrence)")
    ax.margins(y=0.04)
    fig.savefig(fig_path)
    plt.close(fig)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=ROOT / "reports/experiments")
    p.add_argument("--figdir", type=Path, default=ROOT / "reports/figures")
    args = p.parse_args()
    style()
    args.figdir.mkdir(parents=True, exist_ok=True)
    twin = args.dir / "twin_fd_loo.json"
    if twin.exists():
        res = json.loads(twin.read_text())
        tab = twin_tables(res, args.dir / "twin_fd_loo_summary.csv")
        fig_twin(res, tab, args.figdir / "forecast_rmse_by_horizon.png")
        fig_params(res, args.figdir / "parameter_trajectories.png")
    seeds = sorted(args.dir.glob("twin_fd_loo_seed*.json"))
    if twin.exists() and seeds:
        seed_table([twin, *seeds], args.dir / "twin_seed_robustness.csv")
    sph = args.dir / "spheroid_twin.json"
    if sph.exists():
        fig_spheroids(json.loads(sph.read_text()), args.figdir / "spheroid_twin.png")
    gb = args.dir / "gbm_benchmark.json"
    if gb.exists():
        gbm_summary(json.loads(gb.read_text()), args.dir / "gbm_benchmark_summary.csv",
                    args.figdir / "gbm_coverage.png")
    act = args.dir / "active_sensing.json"
    if act.exists():
        rows = active_tables(json.loads(act.read_text()), args.dir / "active_sensing_summary.csv")
        fig_active(rows, args.figdir / "active_sensing.png")


if __name__ == "__main__":
    main()
