"""Phase 7 figure: forecast error by observation setting and by horizon.

    python scripts/phase7_figures.py      (after phase7_limited_obs.py --part summary)

Writes reports/figures/phase7_limited_obs.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase7_summary import load_json  # noqa: E402

OUT = ROOT / "reports/experiments/phase7"
SETTINGS = ["full", "rand30_hourly", "rand10", "rand10_hourly", "rand10_noisy", "rows10",
            "rand02"]
METHODS = [("offline_static", "offline (static reconstruction)", "#7f7f7f", "o"),
           ("offline_static_corrected", "offline + nested correction", "#000000", "s"),
           ("kf_state", "Kalman twin, state only", "#1f77b4", "D"),
           ("kf_disc_gated", "Kalman twin + discrepancy state (primary)", "#d95f02", "^")]


def main() -> None:
    e = pd.read_csv(OUT / "per_experiment.csv")
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.6, 1]})
    off = np.linspace(-0.27, 0.27, len(METHODS))
    for (m, label, col, mk), dx in zip(METHODS, off, strict=True):
        for i, s in enumerate(SETTINGS):
            v = e[(e.setting == s) & (e.method == m)]["rmse"].to_numpy()
            if v.size == 0:
                continue
            a.scatter(np.full(v.size, i + dx), v, s=6, color=col, alpha=0.35, lw=0)
            a.plot(i + dx, v.mean(), marker=mk, color=col, ms=5, ls="none",
                   label=label if i == 0 else None)
    raw = e[(e.setting == "full") & (e.method == "offline_rawframe_corrected")]["rmse"].mean()
    a.axhline(raw, color="#000000", lw=0.8, ls=":")
    a.text(len(SETTINGS) - 0.5, raw - 8, "full frame + correction (Phase 2)", ha="right",
           va="top", fontsize=7)
    a.set_xticks(range(len(SETTINGS)), [s.replace("_", "\n") for s in SETTINGS])
    a.set_ylabel("Primary RMSE (cells mm⁻²)")
    a.set_title("Forecast error by observation setting (8 held-out experiments)")
    a.set_ylim(0, None)
    a.text(-0.12, 1.04, "a", transform=a.transAxes, fontweight="bold", fontsize=10)

    rows = []
    for f in sorted((OUT / "main").glob("rand10_s*_fold_*.json*")):
        rec = load_json(f)
        for m, orig in rec["methods"].items():
            for o, sc in orig.items():
                for h, v in enumerate(sc["rmse"]):
                    rows.append((m, rec["experiment"], rec["seed"], int(o), (h + 1) / 3, v))
    for f in sorted((OUT / "corrected").glob("rand10_s*_fold_*.json*")):
        rec = load_json(f)
        for o, sc in rec["scores"]["selected"].items():
            for h, v in enumerate(sc["rmse"]):
                rows.append(("offline_static_corrected", rec["experiment"], rec["seed"], int(o),
                             (h + 1) / 3, v))
    h = pd.DataFrame(rows, columns=["method", "exp", "seed", "origin", "h", "rmse"])
    h["hb"] = np.ceil(h["h"] * 1.0)
    for m, label, col, mk in METHODS:
        g = h[h.method == m].groupby("hb")["rmse"].mean()
        b.plot(g.index, g.values, color=col, lw=1.4, marker=mk, ms=2.5, label=label)
    b.set_xlabel("Hours ahead of the origin")
    b.set_ylabel("RMSE (cells mm⁻²)")
    b.set_title("Random 10 % of pixels every 20 min")
    b.set_ylim(0, None)
    b.text(-0.18, 1.04, "b", transform=b.transAxes, fontweight="bold", fontsize=10)
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    out = ROOT / "reports/figures/phase7_limited_obs.png"
    fig.savefig(out, dpi=300)
    print(out)


if __name__ == "__main__":
    main()
