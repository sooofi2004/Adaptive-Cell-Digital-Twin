"""Phase 3 comparison tables (Track A, protocol v2).

Collects the outer-test scores of every Track A forecaster that Phase 3 compares:

- from Phase 2 (``reports/experiments/phase2/loo``): persistence, offline Fisher–KPP,
  offline + nested correction, reference twin + correction;
- from the Phase 3 search (``reports/experiments/phase3/twin_search``): reference twin,
  state EnKF, state + parameter EnKF and the improved twin, each with seeds 0–2;
- from ``reports/experiments/phase3/twin_corrected``: improved twin + nested correction.

Every metric is first averaged over horizons, then over the five forecast origins of
an experiment, then over the eight experiments with equal weight (the protocol's
primary aggregation). Seeds are averaged within an experiment; the spread over seeds
is reported separately. Coverage and width are the raw ensemble 90 % intervals
(uncalibrated; the calibrated intervals are in Phase 2).

    python scripts/phase3_compare.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("rmse", "mae", "rel_l2", "front_um", "coverage90", "width90")
LABELS = {
    "persistence": "persistence",
    "offline_pde": "offline Fisher–KPP",
    "offline_pde_corrected": "offline + correction",
    "twin_reference": "reference twin (Phase 2 twin_param)",
    "twin_param_corrected": "reference twin + correction",
    "enkf_state": "state EnKF (POD state, fixed parameters)",
    "enkf_state_params": "state + parameter EnKF",
    "twin_improved": "improved twin (nested selection)",
    "twin_improved_corrected": "improved twin + correction",
}


def _per_origin(origins: dict) -> list[dict]:
    rows = []
    for o, sc in origins.items():
        n = len(sc["rmse"])
        for h in range(n):
            rows.append({"origin": int(o), "horizon": h + 1,
                         **{m: (np.nan if sc.get(m) is None else float(sc[m][h]))
                            for m in METRICS if m in sc}})
    return rows


def collect(phase2: Path, search: Path, corrected: Path) -> pd.DataFrame:
    rows = []

    def add(exp, method, seed, origins):
        for r in _per_origin(origins):
            rows.append({"experiment": exp, "method": method, "seed": seed, **r})

    for f in sorted(phase2.glob("fold_*.json")):
        d = json.loads(f.read_text())
        for m in ("persistence", "offline_pde", "offline_pde_corrected",
                  "twin_param_corrected"):
            if m in d["methods"]:
                add(d["experiment"], m, 0, d["methods"][m]["origins"])
    for f in sorted(search.glob("fold_*.json")):
        d = json.loads(f.read_text())
        for key, v in d["methods"].items():
            m, _, s = key.partition("@")
            add(d["experiment"], m, int(s), v["origins"])
    for f in sorted(corrected.glob("fold_*.json")):
        d = json.loads(f.read_text())
        add(d["experiment"], "twin_improved_corrected", 0, d["scores"]["selected"])
    return pd.DataFrame(rows)


def per_experiment(df: pd.DataFrame) -> pd.DataFrame:
    """Metric per (method, experiment, seed): mean over horizons, then over origins."""
    o = df.groupby(["method", "experiment", "seed", "origin"])[list(METRICS)].mean()
    return o.groupby(["method", "experiment", "seed"]).mean()


def md(df: pd.DataFrame, digits: int = 1) -> str:
    d = df.reset_index()
    cols = [str(c) for c in d.columns]
    nd = [3 if ("rel" in c or "coverage" in c) else digits for c in cols]

    def f(v, n):
        if isinstance(v, float):
            return "—" if np.isnan(v) else f"{v:.{n}f}"
        return str(v)
    return "\n".join([f"| {' | '.join(cols)} |", "|" + "---|" * len(cols)]
                     + [f"| {' | '.join(f(v, n) for v, n in zip(r, nd, strict=True))} |"
                        for r in d.itertuples(index=False)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    exp_dir = ROOT / "reports/experiments"
    p.add_argument("--phase2", type=Path, default=exp_dir / "phase2/loo")
    p.add_argument("--search", type=Path, default=exp_dir / "phase3/twin_search")
    p.add_argument("--corrected", type=Path, default=exp_dir / "phase3/twin_corrected")
    p.add_argument("--out", type=Path, default=exp_dir / "phase3/comparison.md")
    args = p.parse_args()

    df = collect(args.phase2, args.search, args.corrected)
    folds = sorted(json.loads(f.read_text())["experiment"]
                   for f in args.search.glob("fold_*.json"))
    df = df[df["experiment"].isin(folds)]
    order = [m for m in LABELS if m in set(df["method"])]
    pe = per_experiment(df)
    exp_mean = pe.groupby(["method", "experiment"]).mean()          # mean over seeds
    seed_fold_mean = pe.groupby(["method", "seed"]).mean()          # fold mean per seed

    ref = exp_mean.xs("offline_pde", level="method")["rmse"]
    tab = []
    for m in order:
        e = exp_mean.xs(m, level="method")
        sd = seed_fold_mean.xs(m, level="method")["rmse"]
        diff = e["rmse"] - ref.loc[e.index]
        tab.append({"method": LABELS[m], "seeds": int(pe.xs(m, level="method")
                                                      .index.get_level_values("seed")
                                                      .nunique()),
                    "RMSE": e["rmse"].mean(),
                    "SD over seeds": sd.std() if len(sd) > 1 else np.nan,
                    "SD over experiments": e["rmse"].std(),
                    "vs offline": diff.mean(),
                    "better / worse than offline": f"{int((diff < 0).sum())} / "
                                                   f"{int((diff > 0).sum())}",
                    "MAE": e["mae"].mean(), "rel. L2": e["rel_l2"].mean(),
                    "front error (µm)": e["front_um"].mean(),
                    "coverage90": e["coverage90"].mean(), "width90": e["width90"].mean()})
    main_tab = pd.DataFrame(tab).set_index("method")

    by_exp = exp_mean["rmse"].unstack("method")[order].rename(columns=LABELS)
    geo = {}
    for f in args.search.glob("fold_*.json"):
        d = json.loads(f.read_text())
        geo[d["experiment"]] = d["geometry"]
    by_exp.insert(0, "geometry", [geo[k] for k in by_exp.index])

    by_origin = (df.groupby(["method", "experiment", "seed", "origin"])["rmse"].mean()
                 .groupby(["method", "origin"]).mean().unstack("origin").loc[order]
                 .rename(index=LABELS))
    df["horizon_h"] = df["horizon"] / 3          # frames are 20 min apart
    df["horizon bin (h)"] = pd.cut(df["horizon_h"], [0, 1, 2, 4, 8, 12, 16, 24], right=True)
    by_h = (df.groupby(["method", "experiment", "seed", "horizon bin (h)"], observed=True)
            ["rmse"].mean().groupby(["method", "horizon bin (h)"], observed=True).mean()
            .unstack("horizon bin (h)").loc[order].rename(index=LABELS))
    cov_h = (df[df["method"].isin(["twin_reference", "twin_improved", "enkf_state",
                                   "enkf_state_params"])]
             .groupby(["method", "experiment", "seed", "horizon bin (h)"], observed=True)
             ["coverage90"].mean().groupby(["method", "horizon bin (h)"], observed=True)
             .mean().unstack("horizon bin (h)").rename(index=LABELS))

    sel_rows = []
    for f in sorted(args.search.glob("fold_*.json")):
        d = json.loads(f.read_text())
        s = d["selection"]
        ranked = sorted(s["stage1"].items(), key=lambda kv: kv[1])
        sel_rows.append({"experiment": d["experiment"],
                         "selected": s["selected"],
                         "inner reference": s["reference"],
                         "inner selected": s["selected_score"],
                         "stage-1 runner-up": f"{ranked[1][0]} ({ranked[1][1]:.1f})",
                         "stage-2 additions tried / accepted":
                             f"{len(s['stage2'])} / "
                             f"{sum(bool(t['accepted']) for t in s['stage2'])}"})
    sel = pd.DataFrame(sel_rows).set_index("experiment")

    text = ["# Phase 3 comparison (Track A, protocol v2)", "",
            f"Folds: {folds}. Primary metric: RMSE in cells mm⁻², averaged over horizons, "
            "then origins (6, 12, 24, 36, 48), then experiments with equal weight. "
            "Stochastic methods: mean over seeds within an experiment; "
            "'SD over seeds' is the SD of the eight-fold mean across seeds.", "",
            "## Overall", "", md(main_tab), "",
            "## Primary RMSE by held-out experiment (mean over seeds)", "", md(by_exp), "",
            "## RMSE by forecast origin (frame index; mean over experiments)", "",
            md(by_origin), "",
            "## RMSE by horizon (hours; mean over experiments, origins and seeds)", "",
            md(by_h), "",
            "## Raw ensemble 90 % coverage by horizon", "", md(cov_h, 3), "",
            "## Twin settings selected on the inner folds", "", md(sel), ""]
    args.out.write_text("\n".join(text))
    main_tab.to_csv(args.out.with_suffix(".csv"))
    by_exp.to_csv(args.out.with_name("comparison_by_experiment.csv"))
    print("\n".join(text))


if __name__ == "__main__":
    main()
