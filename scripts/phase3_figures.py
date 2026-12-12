"""Figures for reports/PHASE3_TWIN_ROBUSTNESS.md from the Phase 3 result files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "reports/experiments/phase3"
FIG = ROOT / "reports/figures"
NAMES = ("D", "r", "K")
FRAME_H = 1 / 3
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def diagnostics_figure():
    d = json.loads((EXP / "twin_diagnostics.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7), layout="constrained")
    for i, name in enumerate(NAMES):
        ax = axes[i]
        for k, e in d["experiments"].items():
            own = np.log(d["own_fits_physical"][k][i])
            for data, style, color in (("real", "-", "#1f5fa6"), ("synthetic", "--", "#999999")):
                a = e[f"{data}/twin_param"]["analyses"]
                t = np.array([x["time"] for x in a]) * FRAME_H
                ax.plot(t, np.array([x["phi_mean"][i] for x in a]) - own, style, color=color,
                        lw=0.8, alpha=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"log {name}: twin − own fit", loc="left")
        ax.set_xlabel("Time (h)")
    h1 = axes[0].plot([], [], "-", color="#1f5fa6", label="twin on real data")[0]
    h2 = axes[0].plot([], [], "--", color="#999999",
                      label="twin on synthetic data (truth = own fit)")[0]
    ax = axes[3]
    for key, color in (("twin_param", "#1f5fa6"), ("enkf_state_params", "#c0392b")):
        for data, style in (("real", "-"), ("synthetic", "--")):
            nis = np.array([[x["nis"] for x in e[f"{data}/{key}"]["analyses"]]
                            for e in d["experiments"].values()])
            ax.plot(np.arange(1, nis.shape[1] + 1) * FRAME_H, np.median(nis, 0), style,
                    color=color, lw=0.9, label=f"{key.replace('_', ' ')}, {data}")
    ax.axhline(1, color="k", lw=0.5)
    ax.set_yscale("log")
    ax.set_title("Median NIS (1 = consistent)", loc="left")
    ax.set_xlabel("Time (h)")
    handles = [h1, h2] + ax.get_lines()[:4]
    labels = [h.get_label() for h in handles]
    labels[2:] = ["NIS: twin, real", "NIS: twin, synthetic", "NIS: state + param EnKF, real",
                  "NIS: state + param EnKF, synthetic"]
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "phase3_twin_diagnostics.png")
    plt.close(fig)


def identifiability_figure():
    d = json.loads((EXP / "identifiability.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.3), layout="constrained")
    for i, name in enumerate(NAMES):
        ax = axes[0, i]
        for e in d["experiments"].values():
            w = sorted(e["windows"], key=int)
            color = "#1f5fa6" if e["geometry"] == "circular" else "#e08a1e"
            ax.plot([int(x) * FRAME_H for x in w], [e["windows"][x]["physical"][i] for x in w],
                    "o-", ms=2.5, lw=0.8, color=color)
        unit = {"D": "µm² h⁻¹", "r": "h⁻¹", "K": "cells mm⁻²"}[name]
        ax.set_title(f"Fitted {name} ({unit}) vs window", loc="left")
        ax.set_xlabel("Frames used (h)")
        ax = axes[1, i]
        for e in d["experiments"].values():
            pf = e["profiles"][name]
            g = np.array(pf["grid"]) - pf["grid"][len(pf["grid"]) // 2]
            ax.plot(g, 100 * np.array(pf["relative_cost_increase"]), "-", lw=0.8,
                    color="#555555")
        ax.axhline(1, color="#c0392b", lw=0.6, ls=":")
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(0, None)
        ax.set_title(f"Profile of log {name}", loc="left")
        ax.set_xlabel(f"Offset in log {name}")
    hc = axes[0, 0].plot([], [], "o-", color="#1f5fa6", label="circular experiments")[0]
    ht = axes[0, 0].plot([], [], "o-", color="#e08a1e", label="triangular experiments")[0]
    hr = axes[1, 0].plot([], [], ":", color="#c0392b", label="1 % cost increase")[0]
    fig.legend([hc, ht, hr], [h.get_label() for h in (hc, ht, hr)], loc="outside lower center",
               ncol=3)
    axes[1, 0].set_ylabel("Cost increase (%)")
    fig.savefig(FIG / "phase3_identifiability.png")
    plt.close(fig)


def comparison_figure():
    folds = sorted((EXP / "twin_search").glob("fold_*.json"))
    if not folds:
        return
    p2 = ROOT / "reports/experiments/phase2/loo"
    methods = [("persistence", "phase2"), ("offline_pde", "phase2"),
               ("offline_pde_corrected", "phase2"), ("enkf_state", "p3"),
               ("enkf_state_params", "p3"), ("twin_reference", "p3"), ("twin_improved", "p3")]
    if (EXP / "twin_corrected").exists():
        methods.append(("twin_improved_corrected", "p3c"))
    vals = {m: [] for m, _ in methods}
    for f in folds:
        rec = json.loads(f.read_text())
        k = rec["experiment"]
        ph2 = json.loads((p2 / f"fold_{k}.json").read_text())
        for m, src in methods:
            if src == "phase2":
                o = ph2["methods"][m]["origins"]
                vals[m].append(np.mean([np.mean(v["rmse"]) for v in o.values()]))
            elif src == "p3":
                runs = [v for n, v in rec["methods"].items() if n.split("@")[0] == m]
                vals[m].append(np.mean([np.mean([np.mean(o["rmse"]) for o in r["origins"].values()])
                                        for r in runs]))
            else:
                c = json.loads((EXP / "twin_corrected" / f"fold_{k}.json").read_text())
                vals[m].append(c["test_primary"]["selected"])
    fig, ax = plt.subplots(figsize=(7.2, 2.6), constrained_layout=True)
    for j, (m, _) in enumerate(methods):
        y = np.array(vals[m])
        ax.scatter(np.full(y.size, j) + np.linspace(-0.15, 0.15, y.size), y, s=10,
                   color="#555555", zorder=2)
        ax.plot([j - 0.25, j + 0.25], [np.median(y)] * 2, color="#1f5fa6", lw=2, zorder=3)
    ax.set_xticks(range(len(methods)), [m.replace("_", "\n") for m, _ in methods])
    ax.set_ylabel("Primary RMSE (cells mm⁻²)")
    ax.set_title("Per-experiment primary RMSE, leave-one-experiment-out (bar: median)",
                 loc="left")
    fig.savefig(FIG / "phase3_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    diagnostics_figure()
    identifiability_figure()
    comparison_figure()
