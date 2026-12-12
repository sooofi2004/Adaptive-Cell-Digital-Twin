"""Phase 5 figure: operator rollouts and validation curves.

    python scripts/phase5_figures.py

Writes reports/figures/phase5_operator_validation.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [("PI-DeepONet", "pi_s", "#7f7f7f"), ("data-only DeepONet", "data_s", "#bcbd22"),
          ("residual PI-DeepONet", "res_pi_s", "#1f77b4"),
          ("residual data-only", "res_data_s", "#17becf")]


def main() -> None:
    v = json.loads((ROOT / "reports/experiments/phase5/operator_validation.json").read_text())
    held = ["2", "7"]
    t = np.arange(1, 49) / 3
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)
    for name, key, col in (("Fisher–KPP solver", "solver", "black"),
                           ("persistence", "persistence", "#d62728")):
        y = np.mean([v[key][k]["origins"]["6"]["rmse"][:48] for k in held], 0)
        a.plot(t, y, color=col, lw=1.6, ls="--" if key == "persistence" else "-", label=name)
    for label, prefix, col in GROUPS:
        runs = [r for n, r in v["runs"].items() if n.startswith(prefix) and ":" not in n
                and not n.startswith(prefix + "val")]
        ys = np.array([np.mean([r["held_out"][k]["ar1_rmse"] for k in held], 0) for r in runs])
        for y in ys:
            a.plot(t, y, color=col, lw=0.6, alpha=0.4)
        a.plot(t, ys.mean(0), color=col, lw=1.6, label=f"{label} (n = {len(ys)})")
    a.set_xlabel("Hours ahead of frame 6")
    a.set_ylabel("RMSE (cells mm⁻²)")
    a.set_title("Single-frame rollouts drift; solver stays lowest")
    a.set_ylim(0, None)
    a.margins(x=0.02)
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=3,
               fontsize=8)
    a.text(-0.14, 1.04, "a", transform=a.transAxes, fontweight="bold", fontsize=10)

    for tag, label, col in (("pi_val6_s0", "PI-DeepONet", "#7f7f7f"),
                            ("res_pi_val6_s0", "residual PI-DeepONet", "#1f77b4")):
        h = json.loads((ROOT / f"reports/experiments/operator_training_fold_2_7_{tag}.json")
                       .read_text())["history"]
        s, y = np.array(h["val_step"]), np.array(h["val_rmse"])
        b.plot(s[1:], y[1:], color=col, lw=1.4, marker="o", ms=2.5, label=label)
        best = int(np.argmin(y))
        b.plot(s[best], y[best], marker="*", ms=9, color=col, mec="black", mew=0.5)
    b.set_xlabel("Training step")
    b.set_ylabel("Validation RMSE, exp. 6 (cells mm⁻²)")
    b.set_title("Checkpoint selection changes little")
    b.set_ylim(0, None)
    b.legend(loc="lower left")
    b.text(-0.14, 1.04, "b", transform=b.transAxes, fontweight="bold", fontsize=10)
    out = ROOT / "reports/figures/phase5_operator_validation.png"
    fig.savefig(out, dpi=300)
    print(out)


if __name__ == "__main__":
    main()
