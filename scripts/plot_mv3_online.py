"""Draw from saved ledgers and scores. No estimator runs in this module."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from digital_twin.mv3_frames import UNITS

COLORS = {
    "online": "#087d78",
    "repo_decelerating": "#ba4a22",
    "persistence": "#7f8792",
    "frozen": "#6c4a9b",
}
LABELS = {
    "online": "Adaptive",
    "repo_decelerating": "Decelerating",
    "persistence": "Persistence",
    "frozen": "Fixed profile",
}


def draw(run: Path, out: Path) -> None:
    root = out / "loso"
    df = pd.read_csv(run / "loso.csv")
    horizon = pd.read_csv(root / "radius_horizon.csv")
    arm = pd.read_csv(root / "radius_condition.csv")
    per = pd.read_csv(root / "radius_spheroid.csv")
    n = per.uid.nunique()
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "font.size": 9,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.axisbelow": True,
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained")
    fig.suptitle(
        f"MV3  /  Held-out core radius     •     {n} spheroids, four forecast origins",
        fontweight="bold",
    )
    for j, (m, c) in enumerate(COLORS.items()):
        h = horizon[horizon.model == m]
        a = arm[arm.model == m]
        ax[0, 0].plot(h.h, h.rmse, label=LABELS[m], color=c)
        ax[0, 1].bar(np.arange(len(a)) + 0.18 * (j - 1.5), a.rmse, 0.17, color=c)
        if m in ("online", "repo_decelerating"):
            ax[1, 0].plot(h.h, h.coverage, color=c)
            ax[1, 1].plot(h.h, h.width, color=c)
    ax[0, 0].legend(frameon=False, ncol=2, fontsize=8)
    ax[0, 1].set_xticks(
        range(len(a)), [f"{k}  (n={v})" for k, v in zip(a.condition, a.spheroids, strict=True)]
    )
    ax[1, 0].axhline(0.9, ls="--", color="black", lw=1)
    ax[1, 0].set_ylim(0, 1.05)
    for panel, title in zip(
        ax.flat,
        (
            "Mean spheroid RMSE (R₀)",
            "RMSE by condition (R₀)",
            "Empirical coverage  /  nominal 90%",
            "Mean interval width (R₀)",
        ),
        strict=True,
    ):
        panel.set_title(title)
        if panel != ax[0, 1]:
            panel.set_xlabel("Hours ahead")
            panel.set_xticks([1, 3, 6, 9, 12, 15, 18, 21])
    fig.savefig(out / "comparison.png", dpi=145)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    for m, c in COLORS.items():
        p = per[per.model == m].sort_values("uid")
        ax.scatter(p.uid, p.rmse, label=LABELS[m], color=c, s=32, alpha=0.86)
    ax.tick_params(axis="x", labelrotation=40)
    ax.set_ylabel("Core radius RMSE (R₀)")
    ax.legend(frameon=False, ncol=2)
    ax.set_title(f"Individual errors  /  {n} held-out spheroids")
    fig.savefig(out / "individual.png", dpi=145)
    plt.close(fig)
    uid = "tgf_beta/S2"
    states = json.loads((run / "loso" / uid / "states.json").read_text())
    t = np.array([s["time"] for s in states])
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle(
        f"Historical replay  /  {uid}     •     issued at hour 8, n = 1", fontweight="bold"
    )
    for panel, key in zip(
        axs.flat, ["radius", "integrity", "extent", "speed", "dispersed"], strict=False
    ):
        a = df[(df.uid == uid) & (df.origin == 8) & (df.channel == key)]
        series = [s["observed"][key] for s in states]
        panel.plot(t[:9], series[:9], "o-", ms=3, c="#233447", label="Observed")
        panel.plot(t[8:], series[8:], ".:", c="#233447", label="Revealed later")
        for m in ("online", "repo_decelerating"):
            g = a[a.model == m]
            if len(g):
                panel.plot(g.target, g.value, c=COLORS[m], label=LABELS[m])
                if m == "online":
                    panel.fill_between(g.target, g.lo, g.hi, color=COLORS[m], alpha=0.14)
        panel.axvline(8, c="#888888", lw=0.8)
        panel.set_title(f"{key.capitalize()}  ({UNITS[key]})")
        panel.set_xlabel("Time (h)")
    axs[0, 0].legend(frameon=False, ncol=2, fontsize=7)
    axs[0, 1].axhline(0.25, ls="--", color="#888888")
    p = pd.DataFrame([s["filtered"]["radius"] for s in states])
    panel = axs[2, 1]
    panel.errorbar(t, p.slope, yerr=p.slope_sd, fmt=".", color=COLORS["online"], label="± local SD")
    frozen = p.status == "frozen"
    panel.scatter(t[frozen], p.slope[frozen], marker="x", color="#ba4a22", label="Frozen", zorder=4)
    panel.set_title("Residual slope as frames arrive (px/h)")
    panel.set_xlabel("Time (h)")
    panel.legend(frameon=False)
    fig.savefig(out / "replay.png", dpi=145)
    plt.close(fig)

    # Diagnostic image contours stay with the local run rather than the Git tree.
    from digital_twin.data import spheroids as sp

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.8), layout="constrained")
    raw = Path(__file__).resolve().parents[1] / "data/raw/a549_mv3/MV3_collagen_2.4"
    for j, condition in enumerate(("control", "tgf_beta")):
        series = sp.load_series(raw, condition, "S2")
        for panel, i in zip(axes[j], (0, 12, 25), strict=True):
            image = series.frames[i]
            panel.imshow(image, cmap="gray")
            panel.contour(sp.occupied_mask(image), levels=[0.5], colors="orange", linewidths=0.7)
            panel.set_title(f"{condition} S2  /  {i} h")
            panel.axis("off")
    fig.suptitle("Connected mask • 4TU 10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c · CC BY 4.0")
    fig.savefig(run / "overlay.png", dpi=135)
    plt.close(fig)
