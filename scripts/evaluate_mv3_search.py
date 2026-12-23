"""Reproduce the MV3 retrieval study or score a disjoint hourly feature cohort."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from digital_twin.mv3_comparison import compare
from digital_twin.mv3_external import prepare_external
from digital_twin.mv3_folds import SCHEDULE, condition, fit_prior, split
from digital_twin.mv3_frames import eligibility
from digital_twin.mv3_online import OnlineTwin, digest, encode, replay
from digital_twin.mv3_search import MODELS, VERSION

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/mv3_search"
REPORT = ROOT / "reports/experiments/mv3_online/search"


def check_external(data, targets):
    """Require distinct IDs and decoded images. Provenance still needs independent review."""
    seen = {o["source"] for rows in data.values() for o in rows}
    if not targets or set(data).intersection(targets):
        raise ValueError("empty cohort or overlapping IDs")
    for uid, series in targets.items():
        if not re.fullmatch(r"[a-z_]+/[A-Za-z0-9_-]+", uid):
            raise ValueError("expected condition/sample identifier")
        if condition(uid) not in {condition(k) for k in data}:
            raise ValueError("unknown condition")
        if [o["t"] for o in series] != list(range(26)) or any(o["uid"] != uid for o in series):
            raise ValueError("expected complete hourly series")
        hashes = {o["source"] for o in series}
        if len(hashes) != len(series):
            raise ValueError("repeated source image within a series")
        if seen.intersection(hashes):
            raise ValueError("overlapping source images")
        seen.update(hashes)


def run_fold(training, uid, series, mode, out):
    prior = fit_prior(training, uid, mode == "loco", search=True)
    twin = OnlineTwin(uid, prior)
    replay(twin, series[:9], SCHEDULE)
    restored = OnlineTwin.load_checkpoint(twin.checkpoint(), through=8)
    for engine in (twin, restored):
        replay(engine, series[9:], SCHEDULE)
    if twin.checkpoint() != restored.checkpoint() or len(twin.scores) != 60:
        raise RuntimeError("incomplete or inconsistent replay")
    (out / (uid.replace("/", "_") + ".json")).write_text(twin.checkpoint())
    results = []
    by_hash = {digest(f): f for f in twin.ledger}
    for score in twin.scores:
        f = by_hash[score["issue_hash"]]
        s = f["search"]
        y = score["actual"]["radius"]
        lo, hi = s["band"]
        r0 = twin.get_state()["r0"]
        np.testing.assert_allclose(s["candidates"]["decelerating"], f["baseline"], atol=1e-10)
        np.testing.assert_allclose(s["candidates"]["profile"], f["frozen"]["radius"], atol=1e-10)
        if score["error"]["selected_radius"] != s["radius"] - y:
            raise RuntimeError("incorrect delayed score")
        results.append(
            dict(
                uid=uid,
                arm=condition(uid),
                origin=f["origin"],
                lead=f["horizon"],
                target=f["target"],
                winner=s["model"],
                nearest=s["matches"][0]["uid"],
                r0=r0,
                actual=y,
                selected=s["radius"],
                **s["candidates"],
                adaptive=f["prediction"]["radius"],
                covered=lo <= y <= hi,
                width=(hi - lo) / r0,
                interval_score=(hi - lo + 20 * max(0, lo - y, y - hi)) / r0,
            )
        )
    return results


def summarize(df, name, key):
    row = dict(group=name, level=key, n=len(df), spheroids=df.uid.nunique())
    for method in (*MODELS, "adaptive", "selected"):
        error = (df[method] - df.actual) / df.r0
        row[method] = np.sqrt((error**2).groupby(df.uid).mean()).mean()
    return dict(
        **row,
        coverage=df.covered.mean(),
        width=df.width.mean(),
        interval_score=df.interval_score.mean(),
    )


def evaluate(data, targets, mode, report, run):
    out = run / mode
    out.mkdir(exist_ok=True, parents=True)
    report.mkdir(exist_ok=True, parents=True)
    records = []
    audit = {}
    for uid, series in sorted(targets.items()):
        if mode == "external" and not eligibility(series[:5]).usable_for_twin:
            audit[uid] = "excluded at hour 4"
            continue
        training = split(data, uid, mode == "loco")
        audit[uid] = dict(
            adaptive_calibration=sorted(training),
            search=sorted(k for k in training if mode == "loco" or condition(k) == condition(uid)),
        )
        records.extend(run_fold(training, uid, series, mode, out))
        print(mode, uid, len(records), flush=True)
    manifest = dict(
        version=VERSION, mode=mode, training=digest(data), targets=digest(targets), folds=audit
    )
    (report / f"{mode}_manifest.json").write_text(encode(manifest) + "\n")
    if not records:
        raise ValueError("no eligible targets")
    df = pd.DataFrame(records)
    df.to_csv(out / "predictions.csv", index=False)
    summary = [summarize(df, "all", "all")]
    for col in ("arm", "origin", "lead", "uid"):
        summary.extend(summarize(rows, col, key) for key, rows in df.groupby(col))
    table = pd.DataFrame(summary)
    table.to_csv(report / f"{mode}.csv", index=False, float_format="%.9g")
    units = table[table.group == "uid"]
    if len(units) < 2:
        print(table.head(4).to_string(index=False))
        print("Single specimen. No resampling inference.")
        return
    rng = np.random.default_rng(42)
    pairs = []
    for method in (*MODELS, "adaptive"):
        diff = (units[method] - units.selected).to_numpy()
        boot = rng.choice(diff, (10000, len(diff))).mean(axis=1)
        low, high = np.quantile(boot, [0.025, 0.975])
        pairs.append(
            dict(
                method=method, reduction=diff.mean(), wins=int((diff > 0).sum()), low=low, high=high
            )
        )
    pd.DataFrame(pairs).to_csv(report / f"{mode}_paired.csv", index=False, float_format="%.9g")
    summary, sensitivity = compare(df)
    profile = next(p for p in pairs if p["method"] == "profile")
    summary["paired_95"] = [profile["low"], profile["high"]]
    summary["positive_lower_bound"] = bool(profile["low"] > 0)
    (report / f"{mode}_comparison.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    sensitivity.to_csv(report / f"{mode}_sensitivity.csv", index=False, float_format="%.9g")
    print(table.head(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--images", type=Path, help="Independent study CSV with raw frame paths")
    source.add_argument("--external", type=Path, help="Disjoint MV3 feature JSON, same schema")
    args = parser.parse_args()
    cache = json.loads((ROOT / "data/processed/mv3_online.json").read_text())
    cohort = cache["series"]
    if args.external or args.images:
        source_data = (
            prepare_external(args.images, ROOT / "data/raw/a549_mv3/MV3_collagen_2.4", cache)
            if args.images
            else json.loads(args.external.read_text())
        )
        other = source_data["series"]
        check_external(cohort, other)
        run = RUN / "external" / digest({"training": cohort, "targets": other})
        run.mkdir(parents=True, exist_ok=True)
        (run / "input.json").write_text(encode(source_data))
        evaluate(cohort, other, "external", run / "external", run)
        print(run / "external")
    else:
        for mode in ("loso", "loco"):
            evaluate(cohort, cohort, mode, REPORT, RUN)
