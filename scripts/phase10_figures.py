"""Phase 10 figures (reads only the saved Phase 10 results, plus MDCK frames for fig. 6).

    PYTHONPATH=src python scripts/phase10_figures.py [--out reports/figures/phase10]

Figures (7.2 in wide, 400 dpi PNG):
  fig1_synthetic_recovery     estimated vs true log D, log r, log K, log c, log ℓ
  fig2_correlations           posterior correlation of (log D, log r) vs (log c, log ℓ)
  fig3_information_spectrum   prior-whitened information eigenvalues and leading
                              directions, real growing windows
  fig4_parameter_trajectories sliding-window estimates through time, real experiments
  fig5_profiles               least-squares profiles over front coordinates, real data
  fig6_fields                 observed vs forecast density fields, one held-out case
  fig7_error_by_horizon       leave-one-out primary RMSE by forecast horizon
  fig8_coverage               interval coverage: forecasts by horizon; synthetic parameters
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
P10 = ROOT / "reports/experiments/phase10"
A_PSI = np.array([[0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.0, 1.0]])
B_PSI = np.array([np.log(2.0), 0.0, 0.0])
GREY = "#7f7f7f"
METHOD_STYLE = {   # colour, label
    "kf_state": ("#1b9e77", "state twin, fixed prior parameters"),
    "twin_pop_future": ("#7570b3", "population future parameters"),
    "twin_param_all": ("#e6ab02", "window estimate, ungated"),
    "twin_param_window": ("#a6761d", "window posterior, gated"),
    "twin_param_hier": ("#d95f02", "hierarchical adaptive (primary)"),
    "nested": ("#444444", "Phase 9 nested twin + correction"),
}


def style() -> None:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight"})


def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10,
            va="bottom", ha="left")


def _load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


# ----------------------------------------------------------------- 1 synthetic
def fig1(out):
    cfg = yaml.safe_load((ROOT / "configs/phase10_parameter_estimation.yaml").read_text())
    truth = {k: np.log(v) for k, v in cfg["synthetic"]["parameters"].items()}
    df = pd.read_csv(P10 / "synthetic/records.csv")
    df = df[df.kind.isin(["main", "exact_ic"])].copy()
    phi_t = np.stack(df["params"].map(truth).to_numpy())
    psi_t = phi_t @ A_PSI.T + B_PSI
    cols = [("D", "err_D", phi_t[:, 0], "log D (µm² h⁻¹)"),
            ("r", "err_r", phi_t[:, 1], "log r (h⁻¹)"),
            ("K", "err_K", phi_t[:, 2], "log K (cells mm⁻²)"),
            ("c", "err_psi_c", psi_t[:, 0], "log c, c = 2√(Dr)"),
            ("ℓ", "err_psi_ℓ", psi_t[:, 1], "log ℓ, ℓ = √(D/r)")]
    groups = [("exact initial state", df.kind.eq("exact_ic"), "#d95f02", 14),
              ("perturbed, full obs.", df.kind.eq("main") & df.pattern.eq("full"),
               "#1b9e77", 6),
              ("perturbed, sparse obs.", df.kind.eq("main") & ~df.pattern.eq("full"),
               "#9ecae1", 4)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    rng = np.random.default_rng(0)
    for k, (_name, ecol, t, lab) in enumerate(cols):
        ax = axes.flat[k]
        lo, hi = t.min() - 1.0, t.max() + 1.0
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, zorder=0)
        for gl, m, c, s in reversed(groups):
            x = t[m.to_numpy()] + rng.normal(0, 0.04, m.sum())
            ax.scatter(x, t[m.to_numpy()] + df.loc[m, ecol], s=s, color=c, alpha=0.6,
                       lw=0, label=gl)
        ax.set_xlabel(f"true {lab}")
        ax.set_ylabel("estimate")
        ax.set_xlim(lo, hi)
        letter(ax, "abcde"[k])
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="lower center", ncol=3, markerscale=1.8,
               bbox_to_anchor=(0.5, -0.04))
    ax = axes.flat[5]
    mm = df[df.kind == "main"]
    pats = ["full", "rand10", "rand10_hourly", "rand02", "rows10"]
    rm = [[np.sqrt((mm.loc[mm.pattern == p, f"err_{q}"] ** 2).mean()) for p in pats]
          for q in ("D", "r", "psi_c", "psi_ℓ")]
    x = np.arange(len(pats))
    for i, (lab, c) in enumerate(zip(["log D", "log r", "log c", "log ℓ"],
                                     ["#7570b3", "#e7298a", "#d95f02", "#66a61e"],
                                     strict=True)):
        ax.plot(x, rm[i], marker="o", ms=3, color=c, label=lab)
    ax.set_xticks(x, ["full", "rand10", "hourly", "rand02", "rows10"], rotation=30)
    ax.set_ylabel("RMSE, perturbed state (log)")
    ends = np.array([r[-1] for r in rm])
    ypos = ends.copy()
    order = np.argsort(ends)
    for a, b in zip(order[:-1], order[1:], strict=True):     # keep labels apart
        ypos[b] = max(ypos[b], ypos[a] + 0.12)
    for i, (lab, c) in enumerate(zip(["log D", "log r", "log c", "log ℓ"],
                                     ["#7570b3", "#e7298a", "#d95f02", "#66a61e"],
                                     strict=True)):
        ax.text(x[-1] + 0.15, ypos[i], lab, color=c, fontsize=8, va="center")
    ax.set_xlim(-0.3, len(pats) + 0.6)
    letter(ax, "f")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig1_synthetic_recovery.png")
    return fig


# ----------------------------------------------------------------- 2 correlations
def fig2(out):
    df = pd.read_csv(P10 / "synthetic/records.csv")
    mm = df[df.kind == "main"]
    w = json.loads((P10 / "real/windows.json").read_text())
    real = [(r["robust"]["corr_phi"][0][1], r["robust"]["corr_psi"][0][1])
            for e in w["experiments"].values() for r in e["windows"].values()]
    real = np.array(real)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    bins = np.linspace(-1, 1, 21)
    for ax, data, title in ((axes[0], (mm["corr_Dr_robust"], mm["corr_cl_robust"]),
                             f"Synthetic windows (n = {len(mm)})"),
                            (axes[1], (real[:, 0], real[:, 1]),
                             f"Real MDCK windows (n = {len(real)})")):
        ax.hist(data[0], bins=bins, color="#7570b3", alpha=0.7, label="corr(log D, log r)")
        ax.hist(data[1], bins=bins, color="#d95f02", alpha=0.7, label="corr(log c, log ℓ)")
        ax.set_xlabel("robust posterior correlation")
        ax.set_ylabel("windows")
        ax.set_title(title)
    axes[0].legend(loc="upper right")
    letter(axes[0], "a")
    letter(axes[1], "b")
    fig.tight_layout()
    fig.savefig(out / "fig2_correlations.png")
    return fig


# ----------------------------------------------------------------- 3 spectrum
def fig3(out):
    w = json.loads((P10 / "real/windows.json").read_text())
    wins = ["0-12", "0-24", "0-48", "0-76"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    load = []
    for k, e in w["experiments"].items():
        lam = []
        for wn in wins:
            cov = np.asarray(e["windows"][wn]["cov_robust_phi"])
            info_psi = np.linalg.inv(A_PSI @ cov @ A_PSI.T)
            ev, vec = np.linalg.eigh(0.25 * info_psi)      # whitened by prior SD 0.5
            lam.append(ev[::-1])
            if wn == "0-76":
                load.append(np.abs(vec[:, ::-1]))
        lam = np.array(lam)
        for j, c in enumerate(["#d95f02", "#1b9e77", "#7570b3"]):
            ax.plot([12, 24, 48, 76], lam[:, j], color=c, lw=0.8, alpha=0.7, marker="o",
                    ms=2, label=f"λ{j + 1}" if k == "1" else None)
    ax.axhline(1.0, color=GREY, ls="--", lw=0.8)
    ax.text(11, 1.15, "data = prior", fontsize=7, color=GREY, ha="left", va="bottom")
    ax.set_yscale("log")
    ax.set_xlabel("window length (frames from 0)")
    ax.set_ylabel("whitened information eigenvalue")
    ax.set_title("Robust information, 8 experiments")
    ax.legend(loc="lower right")
    letter(ax, "a")
    ax = axes[1]
    load = np.mean(load, axis=0)          # |loading| on (log c, log ℓ, log K)
    im = ax.imshow(load, vmin=0, vmax=1, cmap="Greys")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{load[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if load[i, j] > 0.6 else "black")
    ax.set_xticks(range(3), ["v1 (largest)", "v2", "v3 (smallest)"])
    ax.set_yticks(range(3), ["log c", "log ℓ", "log K"])
    ax.set_title("Mean |loading|, window 0–76")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|loading|")
    letter(ax, "b")
    fig.tight_layout()
    fig.savefig(out / "fig3_information_spectrum.png")
    return fig


# ----------------------------------------------------------------- 4 trajectories
def fig4(out):
    w = json.loads((P10 / "real/windows.json").read_text())
    wins = ["0-12", "12-24", "24-36", "36-48", "48-60", "60-76"]
    mids = np.array([6, 18, 30, 42, 54, 68]) / 3.0
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for k, e in w["experiments"].items():
        c = cmap((int(k) - 1) / 7)
        for i, ax in enumerate(axes):
            v = np.array([e["windows"][x]["psi"][i] for x in wins])
            s = np.array([e["windows"][x]["robust"]["sd_psi"][i] for x in wins])
            ax.errorbar(mids + (int(k) - 4.5) * 0.12, v, yerr=s, color=c, lw=0.8, ms=2,
                        marker="o", capsize=0, elinewidth=0.6, label=f"exp {k}")
    for i, (ax, lab) in enumerate(zip(axes, ["log c (µm h⁻¹)", "log ℓ (µm)",
                                             "log K (cells mm⁻²)"], strict=True)):
        ax.set_xlabel("window centre (h)")
        ax.set_ylabel(lab)
        letter(ax, "abc"[i])
    axes[0].set_title("Front speed")
    axes[1].set_title("Front width")
    axes[2].set_title("Capacity")
    axes[2].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1)
    fig.tight_layout()
    fig.savefig(out / "fig4_parameter_trajectories.png")
    return fig


# ----------------------------------------------------------------- 5 profiles
def fig5(out):
    p = json.loads((P10 / "real/profiles.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey="row", layout="constrained")
    cmap = plt.get_cmap("viridis")
    for r, wn in enumerate(["0-24", "0-76"]):
        for k, e in p["experiments"].items():
            if wn not in e:
                continue
            r0 = e[wn]
            for i in range(3):
                g = np.asarray(r0["profiles"][str(i)]["grid"])
                cst = np.asarray(r0["profiles"][str(i)]["cost"])
                # Δ(−log L) with fitted residual variance, then robust adjustment
                # (naive/robust variance ratio of that coordinate)
                d = ((cst - min(cst.min(), r0["cost_hat"]))
                     * (r0["noise_sd"] / r0["sigma_hat"]) ** 2
                     * (r0["naive_sd_psi"][i] / r0["robust_sd_psi"][i]) ** 2)
                axes[r, i].plot(g - g[len(g) // 2], d, color=cmap((int(k) - 1) / 7), lw=0.8)
        for i in range(3):
            ax = axes[r, i]
            ax.axhline(1.92, color=GREY, ls="--", lw=0.8)
            ax.set_yscale("symlog", linthresh=10)
            ax.set_ylim(bottom=0)
            ax.set_xlabel(f"Δ{['log c', 'log ℓ', 'log K'][i]} from estimate")
            letter(ax, "abcdef"[3 * r + i])
        axes[r, 0].set_ylabel(f"adjusted Δ, window {wn}")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0.5, 8.5))
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.02, ticks=range(1, 9))
    cb.set_label("experiment")
    fig.savefig(out / "fig5_profiles.png")
    return fig


# ----------------------------------------------------------------- 6 fields
def fig6(out, exp=3, origin=24, setting="full"):
    from digital_twin import config as dtc  # noqa: PLC0415
    p10 = yaml.safe_load((ROOT / "configs/phase10_parameter_estimation.yaml").read_text())
    cfg = dtc.load_config(ROOT / p10["model_config"])
    exps, sim = dtc.setup(cfg, ROOT)
    rec = _load(P10 / f"loo/{setting}_s0_fold_{exp}.json.gz")
    par = rec["params"][str(origin)]
    frames = exps[exp].density
    u0 = np.asarray(frames[origin])
    hs = [24, 48]
    preds = {}
    for m in ("kf_state", "twin_param_hier"):
        psi = np.asarray(par["psi"][m])
        phi = np.linalg.solve(A_PSI, psi - B_PSI)
        preds[m] = np.asarray(sim(u0, phi, max(hs)))
    vmax = float(np.percentile(frames[origin + max(hs)], 99.5))
    fig, axes = plt.subplots(len(hs), 4, figsize=(7.2, 4.4), layout="constrained")
    for r, h in enumerate(hs):
        obs = np.asarray(frames[origin + h])
        tiles = [(obs, "observed"), (preds["kf_state"][h - 1], "fixed parameters"),
                 (preds["twin_param_hier"][h - 1], "adaptive (hier.)")]
        for c, (img, title) in enumerate(tiles):
            ax = axes[r, c]
            im = ax.imshow(img, vmin=0, vmax=vmax, cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(f"+{h / 3:.0f} h")
        diff = preds["twin_param_hier"][h - 1] - preds["kf_state"][h - 1]
        lim = float(np.abs(diff).max()) or 1.0
        ax = axes[r, 3]
        im2 = ax.imshow(diff, vmin=-lim, vmax=lim, cmap="RdBu_r")
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title("adaptive − fixed")
        fig.colorbar(im2, ax=ax, shrink=0.8, label="cells mm⁻²")
    fig.colorbar(im, ax=axes[:, :3], location="bottom", shrink=0.5, label="cells mm⁻²")
    fig.savefig(out / "fig6_fields.png")
    return fig


# ----------------------------------------------------------------- 7 horizon
def _nested_by_horizon():
    rows = []
    for f in sorted((ROOT / "reports/experiments/phase9_artifact/twin_corrected").glob("*.gz")):
        r = _load(f)
        for o, s in r["scores"]["selected"].items():
            for h, v in enumerate(s["rmse"]):
                rows.append({"setting": r["setting"], "seed": r["seed"],
                             "experiment": r["experiment"], "origin": int(o),
                             "horizon_h": (h + 1) / 3, "rmse": v})
    return pd.DataFrame(rows)


def _curve(df):
    g = df.groupby(["experiment", "seed", "horizon_h"])["rmse"].mean()
    return g.groupby(["experiment", "horizon_h"]).mean().groupby("horizon_h").mean()


def fig7(out, settings=("full", "rand10", "rand02", "rows10")):
    from phase10_summary import loo_frames  # noqa: PLC0415
    df, _ = loo_frames(P10 / "loo")
    nest = _nested_by_horizon()
    fig, axes = plt.subplots(1, len(settings), figsize=(7.2, 2.6), sharey=True)
    for ax, s in zip(axes, settings, strict=True):
        for m in ("kf_state", "twin_pop_future", "twin_param_window", "twin_param_hier"):
            d = df[(df.setting == s) & (df.method == m)]
            if d.empty:
                continue
            cv = _curve(d)
            ax.plot(cv.index, cv.values, color=METHOD_STYLE[m][0],
                    lw=1.6 if m == "twin_param_hier" else 0.9, label=METHOD_STYLE[m][1])
        d = nest[nest.setting == s]
        if not d.empty:
            cv = _curve(d)
            ax.plot(cv.index, cv.values, color=METHOD_STYLE["nested"][0], ls="--", lw=0.9,
                    label=METHOD_STYLE["nested"][1])
        ax.set_title(s)
        ax.set_xlabel("horizon (h)")
    axes[0].set_ylabel("RMSE (cells mm⁻²)")
    for i, ax in enumerate(axes):
        letter(ax, "abcd"[i])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(out / "fig7_error_by_horizon.png")
    return fig


# ----------------------------------------------------------------- 8 coverage
def fig8(out):
    from phase10_summary import loo_frames  # noqa: PLC0415
    df, _ = loo_frames(P10 / "loo")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    d = df[df.setting == "rand10"]
    for m in ("kf_state", "twin_param_all", "twin_param_hier"):
        g = d[d.method == m].groupby(["experiment", "seed", "horizon_h"])["coverage90"].mean()
        cv = g.groupby("horizon_h").mean()
        ax.plot(cv.index, cv.values, color=METHOD_STYLE[m][0], label=METHOD_STYLE[m][1])
    ax.axhline(0.9, color=GREY, ls="--", lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("horizon (h)")
    ax.set_ylabel("pixel coverage of 90 % interval")
    ax.set_title("Forecast intervals, rand10")
    ax.legend(loc="lower left")
    letter(ax, "a")
    ax = axes[1]
    s = pd.read_csv(P10 / "synthetic/records.csv")
    s = s[s.kind == "main"]
    pats = ["full", "rand10", "rand10_hourly", "rand02", "rows10"]
    z = 1.6448536
    x = np.arange(len(pats))
    for j, (col, lab, c, mk) in enumerate([("z_naive_D", "log D, independent pixels",
                                            "#7570b3", "o"),
                                           ("z_robust_D", "log D, cluster-robust",
                                            "#7570b3", "s"),
                                           ("zpsi_naive_c", "log c, independent pixels",
                                            "#d95f02", "o"),
                                           ("zpsi_robust_c", "log c, cluster-robust",
                                            "#d95f02", "s")]):
        cov = [np.mean(np.abs(s.loc[s.pattern == p, col]) <= z) for p in pats]
        ax.plot(x + (j - 1.5) * 0.08, cov, marker=mk, ms=4, ls="none", color=c,
                mfc="none" if "naive" in col else c, label=lab)
    ax.axhline(0.9, color=GREY, ls="--", lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_xticks(x, ["full", "rand10", "hourly", "rand02", "rows10"], rotation=30)
    ax.set_ylabel("coverage of 90 % interval")
    ax.set_title("Synthetic parameter intervals")
    ax.legend(loc="upper left", fontsize=7)
    letter(ax, "b")
    fig.tight_layout()
    fig.savefig(out / "fig8_coverage.png")
    return fig


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7,
        "8": fig8}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "reports/figures/phase10")
    p.add_argument("--only", nargs="*", default=list(FIGS))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    for k in a.only:
        plt.close(FIGS[k](a.out))


if __name__ == "__main__":
    main()
