"""Second study. Predict an archive-recorded spheroid event from pre-day-7 data."""

from __future__ import annotations

import argparse
import io

import numpy as np
import pandas as pd
from evaluate_growth import write
from prepare_growth import RAW, obtain

from digital_twin.regrowth import TIMES, auc, columns, score_batch

SHA = "5f2adb9a6a83d80739a3409a8e74329b4af5306ba2c399227438aea41acb0573"
ARM = ["line", "temperature", "time", "dose (Gy)"]


def load(download):
    RAW.mkdir(exist_ok=True, parents=True)
    data = obtain("Short_Range.csv", SHA, download)
    fields = [key for day in TIMES for key in columns(day)]
    d = pd.read_csv(
        io.BytesIO(data),
        usecols=[
            "well",
            "plate",
            "dose (Gy)",
            "time",
            "temperature",
            "diagnosis",
            "DaysofRelapse",
            *fields,
        ],
    )
    if len(d) != 5042 or not d.well.is_unique or d.duplicated(fields).any():
        raise ValueError("unexpected archive or duplicated well prefix")
    d["line"] = d.well.str.extract("_(FaDu|SAS)_plate", expand=False)
    d["batch"] = d.well.str.extract("(2019[0-9]{4})", expand=False)
    if d[["line", "batch"]].isna().any().any():
        raise ValueError("unknown experiment")
    event = d.DaysofRelapse.notna()
    if (d.loc[event, "DaysofRelapse"] < 7).any() or (d.loc[event, "diagnosis"] != 0).any():
        raise ValueError("event semantics changed")
    d["event"] = event.astype(int)
    return d.loc[(d.plate != 21) & (event | (d.diagnosis == 1))].copy()


def stats(g, method):
    groups = [q for _, q in g.groupby(ARM) if q.event.nunique() == 2]
    within = np.mean([auc(q.event, q[method]) for q in groups])
    return dict(
        method=method,
        n=len(g),
        events=g.event.sum(),
        observed=g.event.mean(),
        predicted=g[method].mean(),
        auc=auc(g.event, g[method]),
        brier=((g.event - g[method]) ** 2).mean(),
        mixed_arms=len(groups),
        within_arm_auc=within,
    )


def main(download):
    d = load(download)
    predictions = []
    for _, q in d.groupby("line"):
        train = q[q.batch == "20190315"]
        later = q[q.batch == "20190617"]
        scores = score_batch(train, later.drop(columns=["diagnosis", "DaysofRelapse", "event"]))
        scores["event"] = later.event
        predictions.append(scores)
    p = pd.concat(predictions)
    table = []
    for line, g in [("all", p)] + list(p.groupby("line")):
        for m in ["prevalence", "protocol", "day0", "day3", "day5"]:
            table.append(dict(line=line, **stats(g, m)))
    summary = pd.DataFrame(table)
    print(d.groupby(["batch", "line"]).event.agg(["size", "sum"]))
    print(summary.round(4).to_string(index=False))
    delta = (p.protocol - p.event) ** 2 - (p.day5 - p.event) ** 2
    blocks = delta.groupby(p.plate).agg(["sum", "size"]).values
    samples = np.random.default_rng(42).integers(len(blocks), size=(10000, len(blocks)))
    pairs = blocks[samples].sum(axis=1)
    lo, hi = np.quantile(pairs[:, 0] / pairs[:, 1], [0.025, 0.975])
    print("Brier gain versus protocol", delta.mean(), lo, hi)
    write(
        pd.DataFrame([dict(n_plates=len(blocks), gain=delta.mean(), low=lo, high=hi)]),
        "regrowth_gain",
    )
    write(summary, "regrowth_summary")
    write(p, "regrowth_predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    main(parser.parse_args().download)
