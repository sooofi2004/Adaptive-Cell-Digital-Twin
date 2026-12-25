"""Reproduce the growth study offline, without images, JAX or an internet connection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from digital_twin.growth_validation import METHODS, evaluate, paired, summarize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/growth"
DATA = ROOT / "data/external/growth"


def write(d, label):
    d.to_csv(OUT / f"{label}.csv", index=False, float_format="%.9g")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    plate = pd.read_csv(DATA / "plate21.csv")
    mv3 = pd.read_csv(DATA / "mv3.csv")
    rows, pairs, horizons, folds = [], [], [], {}
    for study, df, col in [
        ("plate21", plate, "radius_px"),
        ("original", plate, "original_px"),
        ("original_low", plate, "original_low_px"),
        ("original_high", plate, "original_high_px"),
        ("low", plate, "low_px"),
        ("high", plate, "high_px"),
        ("transfer", plate, "radius_px"),
        ("mv3", mv3, "radius_px"),
    ]:
        is_mv3 = study == "mv3"
        origins = (4, 8, 12, 16) if is_mv3 else (5, 7, 10, 12)
        s, states, keys = evaluate(df, origins, col, study == "transfer")
        if len(s) != (900 if is_mv3 else 840):
            raise ValueError(f"{study}: incomplete prediction ledger")
        folds[study] = keys
        if study in ("plate21", "mv3", "transfer", "original"):
            write(s, f"{study}_predictions")
            if study not in ("transfer", "original"):
                write(states, f"{study}_states")
        primary = s if is_mv3 else s.loc[s.origin == 7]
        for name, part in [("all", s)] + list(s.groupby("group")):
            for origin, q in [("all", part)] + list(part.groupby("origin")):
                for method in METHODS:
                    rows.append(
                        dict(study=study, group=name, origin=origin, **summarize(q, method))
                    )
        for (start, t), q in s.groupby(["origin", "target"]):
            for method in METHODS:
                horizons.append(dict(study=study, origin=start, target=t, **summarize(q, method)))
        for method in METHODS[1:]:
            pairs.append(
                dict(study=study, unit="R0" if is_mv3 else "px", **paired(primary, method, is_mv3))
            )
    results = pd.DataFrame(rows)
    write(results, "summary")
    write(pd.DataFrame(horizons), "horizons")
    write(pd.DataFrame(pairs), "paired")
    (OUT / "folds.json").write_text(
        json.dumps({k: folds[k] for k in ("plate21", "transfer", "mv3")}, sort_keys=True, indent=1)
        + "\n"
    )
    print(
        results[(results.group == "all") & (results.origin == 7) & (results.study == "plate21")]
        .round(4)
        .to_string(index=False)
    )
    print(pd.DataFrame(pairs).query("study=='plate21'").round(4).to_string(index=False))
    print("All checks complete. See", OUT)


if __name__ == "__main__":
    main()
