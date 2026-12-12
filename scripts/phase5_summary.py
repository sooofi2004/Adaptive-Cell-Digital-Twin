"""Phase 5 summary tables from operator_validation.json and the training records.

    python scripts/phase5_summary.py

Writes reports/experiments/phase5/tables.md. All numbers are on the withheld
experiments 2 and 7 (configs/phase5_operator.yaml), in cells mm⁻² unless stated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"PI-DeepONet": "pi_s", "data-only DeepONet": "data_s",
          "residual PI-DeepONet": "res_pi_s", "residual data-only": "res_data_s"}


def md(df: pd.DataFrame, digits: int = 1) -> str:
    d = df.reset_index()
    cols = [str(c) for c in d.columns]

    def f(v):
        if isinstance(v, float):
            return "—" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    return "\n".join([f"| {' | '.join(cols)} |", "|" + "---|" * len(cols)]
                     + [f"| {' | '.join(f(v) for v in r)} |" for r in d.itertuples(index=False)])


def main() -> None:
    out_dir = ROOT / "reports/experiments/phase5"
    v = json.loads((out_dir / "operator_validation.json").read_text())
    pcfg = yaml.safe_load((ROOT / "configs/phase5_operator.yaml").read_text())
    held = [str(k) for k in pcfg["evaluation"]["held"]]
    H = pcfg["evaluation"]["sensitivity_horizon_frames"]

    def ref(name):
        rec = v[name]
        o = {k: rec[k]["origins"] for k in held}
        return {"primary": np.mean([rec[k]["primary"] for k in held]),
                "direct_h1": np.mean([np.mean([s["rmse"][0] for s in o[k].values()])
                                      for k in held]),
                "direct_h12": np.mean([np.mean([s["rmse"][H - 1] for s in o[k].values()])
                                       for k in held]),
                "rollout_48": np.mean([np.mean(o[k]["6"]["rmse"][:48]) for k in held]),
                "rollout_48_last": np.mean([o[k]["6"]["rmse"][47] for k in held])}

    rows = {"Fisher–KPP solver (pooled prior)": ref("solver"),
            "persistence": ref("persistence")}
    per_run = {}
    for name, r in v["runs"].items():
        ho = r["held_out"]
        per_run[name] = {
            "primary": np.mean([ho[k]["primary"] for k in held]),
            **{m: np.mean([ho[k][m] for k in held])
               for m in ("direct_h0", "direct_h1", "direct_h12", "input_noise_response")},
            "rollout_48": np.mean([np.mean(ho[k]["ar1_rmse"]) for k in held]),
            "rollout_48_last": np.mean([ho[k]["ar1_rmse"][-1] for k in held]),
            **{f"sens corr {p}": np.nanmean(r["sensitivity"][p]["corr"]) for p in "DrK"},
            **{f"sens norm ratio {p}": np.mean(r["sensitivity"][p]["norm_ratio"])
               for p in "DrK"}}
    runs = pd.DataFrame(per_run).T
    runs.index.name = "run"

    grp = []
    for label, prefix in GROUPS.items():
        sel = runs[[i.startswith(prefix) and ":" not in i for i in runs.index]]
        if sel.empty:
            continue
        row = {"model": label, "seeds": len(sel)}
        for m in ("primary", "direct_h0", "direct_h1", "direct_h12", "rollout_48"):
            row[m] = sel[m].mean()
            row[f"{m} SD"] = sel[m].std() if len(sel) > 1 else np.nan
        grp.append(row)
    grp = pd.DataFrame(grp).set_index("model")
    refs = pd.DataFrame(rows).T
    refs.index.name = "model"

    sens = runs[[c for c in runs.columns if c.startswith("sens")]]
    acc = runs[["primary", "direct_h0", "direct_h1", "direct_h12", "rollout_48",
                "rollout_48_last", "input_noise_response"]]

    tr_rows = []
    for f in sorted((ROOT / "reports/experiments").glob("operator_training_fold_2_7*.json")):
        t = json.loads(f.read_text())
        h = t["history"]
        row = {"record": f.stem.replace("operator_training_", ""),
               "residual": bool(t.get("residual", False)),
               "w_pde": t["config"]["w_pde"], "seconds": h.get("seconds", np.nan),
               "final data loss": h["data"][-1], "final PDE loss": h["pde"][-1]}
        if h.get("grad_norms"):
            g = np.array(h["grad_norms"], dtype=float)        # checks × terms × (all, br, tr)
            row["|∇ data| median"] = float(np.median(g[:, 0, 0]))
            row["|∇ PDE| median"] = float(np.median(g[:, 2, 0]))
            row["PDE/data gradient ratio"] = float(np.median(g[:, 2, 0] / g[:, 0, 0]))
        if h.get("val_rmse"):
            row["best val step"] = h.get("best_val_step")
            row["val RMSE best"] = float(np.min(h["val_rmse"]))
            row["val RMSE final"] = float(h["val_rmse"][-1])
        tr_rows.append(row)
    tr = pd.DataFrame(tr_rows).set_index("record")

    text = ["# Phase 5 tables", "",
            f"Withheld experiments {held}. 'primary': protocol-v2 primary RMSE (origins "
            "6–48, chained 4 h blocks). 'direct_hN': RMSE of a single operator call N frames "
            "ahead, mean over origins. 'rollout_48': mean RMSE of a 48-step rollout of "
            "single-frame calls from frame 6 (solver and persistence: their own 1–48 frame "
            "forecasts from frame 6). Seed SD is over training seeds.", "",
            "## Model groups (mean over seeds)", "", md(grp), "",
            "## Reference forecasters", "", md(refs), "",
            "## Every run", "", md(acc), "",
            "## Parameter sensitivity against the solver (4 h ahead; correlation and norm "
            "ratio of finite-difference sensitivity fields, mean over 2 experiments × 2 "
            "origins)", "", md(sens, 2), "",
            "## Training records", "", md(tr, 4), ""]
    (out_dir / "tables.md").write_text("\n".join(text))
    runs.to_csv(out_dir / "runs.csv")
    print("\n".join(text))


if __name__ == "__main__":
    main()
