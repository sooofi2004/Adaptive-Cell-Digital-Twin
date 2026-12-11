"""Tables comparing historical (pre-v2) and protocol-v2 Track A results.

Reads the result JSON files and writes CSV tables to reports/experiments/v2/.
The primary metric for one held-out experiment is the mean over the forecast
origins of its mean RMSE over the remaining horizons; experiments are weighted
equally. Fold counts are descriptive; no significance test is made with eight
experiments.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "reports/experiments"
V2 = EXP / "v2"


def primary(per_origin) -> float:
    return float(np.mean([np.mean(v) for v in per_origin.values()]))


def paired(a: pd.Series, b: pd.Series) -> dict:
    d = a - b
    return {"mean_diff": d.mean(), "rel_pct": 100 * d.mean() / b.mean(), "median_diff": d.median(),
            "improved": int((d < 0).sum()), "worsened": int((d > 0).sum()), "folds": len(d)}


def discrepancy() -> pd.DataFrame:
    v2 = json.loads((V2 / "discrepancy_nested.json").read_text())
    v1p = json.loads((EXP / "discrepancy.json").read_text())
    v1g = json.loads((EXP / "discrepancy_by_geometry.json").read_text())
    rows = []
    for k, f in v2["folds"].items():
        o1, g1 = v1p["folds"][k]["origins"], v1g["folds"][k]["origins"]
        tp = f["test_primary"]
        rows.append({
            "experiment": int(k), "geometry": f["geometry"],
            "v1_uncorrected": primary({o: r["pde_rmse"] for o, r in o1.items()}),
            "v1_pooled": primary({o: r["corrected_rmse"] for o, r in o1.items()}),
            "v1_geometry": primary({o: r["corrected_rmse"] for o, r in g1.items()}),
            "v2_uncorrected": tp["none"], "v2_pooled": tp["pooled"],
            "v2_geometry": tp["geometry"], "v2_selected": tp["selected"],
            "v2_selected_candidate": f["selected"],
            "v2_lambda_pooled": float(f["best_lambda"]["pooled"].split(":")[1]),
            "v2_lambda_geometry": float(f["best_lambda"]["geometry"].split(":")[1]),
            "inner_geometry_wins_of_7": f["inner_winner_counts"].get("geometry", 0)})
    return pd.DataFrame(rows).set_index("experiment")


def twin(path: Path) -> pd.DataFrame:
    res = json.loads(path.read_text())["folds"]
    methods = [m for m in next(iter(res.values())) if isinstance(next(iter(res.values()))[m], dict)
               and "origins" in next(iter(res.values()))[m]]
    rows = []
    for k, f in res.items():
        for m in methods:
            og = f[m]["origins"]
            rows.append({"experiment": int(k), "method": m,
                         "rmse": primary({o: v["rmse"] for o, v in og.items()}),
                         "front_um": float(np.nanmean([np.nanmean(v["front_um"])
                                                       for v in og.values()]))})
    return pd.DataFrame(rows)


def conformal() -> pd.DataFrame:
    res = json.loads((V2 / "conformal_twin.json").read_text())["results"]
    rows = []
    for key, rs in res.items():
        o, h = (int(x) for x in key.split("_"))
        row = {"origin_h": o / 3, "horizon_h": h / 3, "folds": len(rs),
               "n_calibration": rs[0]["n_calibration_experiments"],
               "raw_coverage": np.mean([r["raw_coverage"] for r in rs]),
               "pixel_pooled_coverage": np.mean([r["pixel_pooled_pre_v2"]["coverage"] for r in rs]),
               "pixel_pooled_width": np.mean([r["pixel_pooled_pre_v2"]["width"] for r in rs])}
        for name in ("fraction@0.875", "max@0.875", "fraction@0.75"):
            xs = [r[name] for r in rs]
            # With q the r-th largest of the other n scores, the event fails by construction
            # for the experiments whose own score ranks above it: this count is not evidence.
            row[f"{name}_event_folds"] = sum(x["event_holds"] for x in xs)
            missed = [r["experiment"] for r, x in zip(rs, xs, strict=True) if not x["event_holds"]]
            row[f"{name}_missed_by"] = ",".join(map(str, missed))
            row[f"{name}_coverage"] = np.mean([x["coverage"] for x in xs])
            row[f"{name}_width"] = np.mean([x["width"] for x in xs])
        row["level_0.9_supported"] = any(r["fraction@0.9"]["supported"] for r in rs)
        rows.append(row)
    return pd.DataFrame(rows)


def operator() -> pd.DataFrame:
    rows = []
    for tag, label in (("fold_2_7", "v1"), ("fold_2_7_v2", "v2")):
        path = EXP / f"operator_eval_{tag}.json"
        if not path.exists():
            continue
        ev = json.loads(path.read_text())
        H = ev["horizon_frames"]
        for k, e in ev["experiments"].items():
            for o in ("12", "24", "36"):
                r = e[o]
                rows.append({"protocol": label, "experiment": int(k), "origin_frame": int(o),
                             "operator_rmse_4h": r["direct_rmse"][H - 1],
                             "fd_rmse_4h": r["fd_rmse"][H - 1],
                             "persistence_rmse_4h": r["persistence_rmse"][H - 1]})
    return pd.DataFrame(rows)


def main() -> None:
    V2.mkdir(parents=True, exist_ok=True)
    d = discrepancy()
    d.round(2).to_csv(V2 / "discrepancy_nested_summary.csv")
    print("Discrepancy, primary RMSE (cells mm^-2), per experiment\n", d.round(1).to_string())
    print("mean\n", d.filter(like="v").select_dtypes("number").mean().round(1).to_string())
    for a, b in (("v2_pooled", "v2_uncorrected"), ("v2_geometry", "v2_uncorrected"),
                 ("v2_selected", "v2_uncorrected"), ("v2_geometry", "v2_pooled")):
        print(a, "-", b, {k: round(v, 2) for k, v in paired(d[a], d[b]).items()})

    tables = {}
    for label, path in (("v1", EXP / "twin_fd_loo.json"), ("v2", V2 / "twin_fd_loo.json"),
                        ("v1_operator", EXP / "twin_operator_loo.json"),
                        ("v2_exclusion_v1_operator", V2 / "twin_operator_loo_v1checkpoint.json"),
                        ("v2_operator", V2 / "twin_operator_loo.json")):
        if path.exists():
            tables[label] = twin(path).assign(protocol=label)
    t = pd.concat(tables.values())
    t.to_csv(V2 / "twin_per_fold.csv", index=False)
    piv = t.pivot_table(index="method", columns="protocol", values=["rmse", "front_um"],
                        aggfunc="mean")
    piv.round(1).to_csv(V2 / "twin_summary.csv")
    print("\nTwin, fold-mean primary RMSE and front error\n", piv.round(1).to_string())

    if (V2 / "conformal_twin.json").exists():
        c = conformal()
        c.round(3).to_csv(V2 / "conformal_summary.csv", index=False)
        print("\nCalibration by stratum\n", c.round(3).to_string())
    op = operator()
    if len(op):
        op.round(1).to_csv(V2 / "operator_eval_summary.csv", index=False)
        print("\nOperator at 4 h, origins 4/8/12 h\n",
              op.groupby(["protocol", "experiment"]).agg(["min", "max"]).round(0).to_string())


if __name__ == "__main__":
    main()
