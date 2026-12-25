"""Generate scientific figures. Use --images to include raw plate 21 outlines."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from PIL import Image

from digital_twin.data.plate21 import masks
from digital_twin.growth_validation import per_unit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/growth"
DATA = ROOT / "data/external/growth"
INK = "#142e46"
TEAL = "#007c73"
RUST = "#ba552a"
MUTED = "#587188"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.edgecolor": "#9faebb",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "figure.dpi": 125,
    }
)


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def outline_panel(d):
    import hashlib

    fig, axes = plt.subplots(2, 4, figsize=(10, 4.2), layout="constrained")
    for row, uid in enumerate(["FaDu/07B", "SAS/02B"]):
        for col, t in enumerate([0, 7, 12, 17]):
            item = d[(d.uid == uid) & (d.time == t)].iloc[0]
            p = ROOT / "data/raw/plate21" / item.file
            if hashlib.sha256(p.read_bytes()).hexdigest() != item.sha256:
                raise ValueError(f"source mismatch: {p}")
            with Image.open(p) as im:
                gray = np.asarray(im)
            mask = next(masks(gray))[1]
            assert mask.sum() == item.area_px2
            ax = axes[row, col]
            ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
            ax.contour(mask, levels=[0.5], colors=["#f5aa46"], linewidths=1.2)
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            ax.text(
                0.96,
                0.055,
                f"{2 * item.radius_px:.0f} px",
                ha="right",
                color="white",
                transform=ax.transAxes,
                bbox=dict(facecolor=INK, alpha=0.88, edgecolor="none", pad=3),
            )
            if row == 0:
                ax.set_title(f"Day {t}")
            if col == 0:
                ax.set_ylabel(uid, weight="bold")
    save(fig, "outlines")


def forecasts(obs, p):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.55), sharey=True, layout="constrained")
    for ax, (_line, group) in zip(axes, p.groupby("group"), strict=True):
        errors = per_unit(group, "twin").sort_values()
        uid = errors.index[(len(errors) - 1) // 2]
        whole = obs[obs.uid == uid]
        before = whole[whole.time <= 7]
        part = group[group.uid == uid].sort_values("target")
        ax.plot(before.time, 2 * before.radius_px, "o-", color=INK, label="Available", ms=5)
        ax.axvline(7, ls=":", color=MUTED)
        ax.fill_between(
            part.target, 2 * part.lo, 2 * part.hi, color=TEAL, alpha=0.18, label="90% band"
        )
        ax.plot(
            [7, *part.target],
            2 * np.r_[part.anchor.iloc[0], part.twin],
            "o-",
            color=TEAL,
            label="Forecast",
            ms=4,
        )
        ax.plot(part.target, 2 * part.actual, "x", color=RUST, label="Later image", ms=9, mew=2)
        ax.set_title(
            f"{uid}   ·   diameter MAE {2 * (part.actual - part.twin).abs().mean():.1f} px",
            fontsize=11,
            loc="left",
        )
        ax.set(xlabel="Observation day", xticks=whole.time)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Equivalent diameter (px)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    save(fig, "forecasts")


def comparison(d):
    labels = {
        "twin": "Adaptive twin",
        "anchored": "Anchored",
        "group_mean": "Line mean",
        "day_zero": "Day 0 only",
        "proportional": "Proportional",
        "trend": "Linear trend",
        "persistence": "Last value",
        "gompertz": "Gompertz",
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    q = d[(d.study == "plate21") & (d.group == "all") & (d.origin == "7")].sort_values("rmse_px")
    for i, r in enumerate(q.itertuples()):
        color = TEAL if r.method == "twin" else (RUST if r.method == "anchored" else MUTED)
        a.barh(i, r.rmse_px, height=0.56, color=color)
        a.text(r.rmse_px + q.rmse_px.max() * 0.02, i, f"{r.rmse_px:.2f}", va="center", fontsize=9)
    a.set_yticks(range(len(q)), q.method.map(labels))
    a.invert_yaxis()
    a.set_xlim(0, q.rmse_px.max() * 1.23)
    a.set_xlabel("Mean well RMSE in radius (px)")
    a.set_title("Day 7 forecasts  /  60 wells", loc="left", fontsize=11)
    for model, color, marker in [
        ("twin", TEAL, "o"),
        ("anchored", RUST, "s"),
        ("group_mean", MUTED, "^"),
    ]:
        z = d[
            (d.study == "plate21") & (d.group == "all") & (d.origin != "all") & (d.method == model)
        ].copy()
        z["day"] = z.origin.astype(int)
        z = z.sort_values("day")
        b.plot(z.day, z.rmse_px, marker=marker, color=color, label=labels[model])
    b.set(xlabel="Last observed day", ylabel="Mean well RMSE in radius (px)", xticks=[5, 7, 10, 12])
    b.set_ylim(bottom=0)
    b.yaxis.set_major_locator(MaxNLocator(6))
    b.set_title("Remaining visits at each origin", loc="left", fontsize=11)
    b.grid(axis="y", alpha=0.23)
    b.legend(fontsize=8, frameon=False)
    save(fig, "comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true")
    args = parser.parse_args()
    d = pd.read_csv(DATA / "plate21.csv")
    p = pd.read_csv(OUT / "plate21_predictions.csv")
    if args.images:
        outline_panel(d)
    forecasts(d, p[p.origin == 7])
    comparison(pd.read_csv(OUT / "summary.csv"))


if __name__ == "__main__":
    main()
