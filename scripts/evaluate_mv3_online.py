"""Reproduce the registered comparison and the independent online MV3 replay."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from evaluate_cancer_spheroid_twin import run_real_evaluation
from prepare_mv3 import CACHE, ROOT, prepare

from digital_twin.mv3_folds import SCHEDULE, condition, fit_prior, split
from digital_twin.mv3_frames import UNITS
from digital_twin.mv3_online import VERSION, OnlineTwin, digest, encode

OUT = ROOT / "reports/experiments/mv3_online"
RUN = ROOT / "runs/mv3_online"
BASE = "repo_decelerating"


def fold(data: dict, uid: str, transfer: bool, folder: Path) -> tuple:
    prior = fit_prior(split(data, uid, transfer), uid, transfer)
    twin = OnlineTwin(uid, prior)
    states = []
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "ledger.jsonl").open("w") as ledger:
        for i, o in enumerate(data[uid]):
            twin.observe(o)
            state = twin.get_state()
            states.append(state)
            if i in SCHEDULE:
                issued = twin.forecast(SCHEDULE[i])
                for record in issued:
                    print(encode(record), file=ledger)
                ledger.flush()
            if i == 8:
                path = folder / "hour8.json"
                twin.save_checkpoint(path)
                resumed = OnlineTwin.load_checkpoint(path, through=i)
                if twin.forecast([1, 3, 6]) != resumed.forecast([1, 3, 6]):
                    raise ValueError("checkpoint failed")
                twin = resumed
    (folder / "states.json").write_text(encode(states))
    (folder / "scores.json").write_text(encode(twin.scores))
    scores = {s["issue_hash"]: s for s in twin.scores}
    rows = []
    for f in twin.ledger:
        s = scores[digest(f)]
        for model, points in (
            ("online", f["prediction"]),
            ("frozen", f["frozen"]),
            (BASE, {"radius": f["baseline"]}),
            ("persistence", states[int(f["origin"])]["observed"]),
        ):
            for k, v in points.items():
                actual = s["actual"][k]
                if v is None or actual is None:
                    continue
                bounds = (
                    f["interval90"].get("baseline" if model == BASE else k)
                    if model in ("online", BASE)
                    else None
                )
                lo, hi = bounds if bounds else (np.nan, np.nan)
                rows.append(
                    dict(
                        uid=uid,
                        condition=condition(uid),
                        model=model,
                        origin=int(f["origin"]),
                        h=f["horizon"],
                        target=int(f["target"]),
                        channel=k,
                        value=v,
                        actual=actual,
                        r0=state["r0"],
                        lo=lo,
                        hi=hi,
                        censored="edge" in s["flags"] or "core_border" in s["flags"],
                    )
                )
    return rows, prior


def aggregate(df: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Average within spheroids first. Report empirical interval scores in native units."""
    by = list(dict.fromkeys([*groups, "uid"]))
    per = df.groupby(by).agg(
        mse=("sq", "mean"),
        mae=("ae", "mean"),
        coverage=("cover", "mean"),
        width=("width", "mean"),
        interval_score=("score", "mean"),
        n=("sq", "size"),
    )
    per["rmse"] = np.sqrt(per.pop("mse"))
    per = per.reset_index()
    result = (
        per.groupby(groups)
        .agg(
            rmse=("rmse", "mean"),
            mae=("mae", "mean"),
            coverage=("coverage", "mean"),
            width=("width", "mean"),
            interval_score=("interval_score", "mean"),
            n=("n", "sum"),
            spheroids=("uid", "size"),
        )
        .reset_index()
    )
    result["coverage_gap"] = result.coverage - 0.9
    return result


def events(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (uid, m), g in df[df.origin == 8].groupby(["uid", "model"]):

        def crossing(series, g=g):
            a = g.sort_values("target")
            low = (a[series] / a.r0) ** 2 < 0.25
            times = a.target[low & low.shift(-1, fill_value=False)]
            return int(times.iloc[0]) if len(times) else None

        records.append(
            dict(uid=uid, model=m, observed_h=crossing("actual"), predicted_h=crossing("value"))
        )
    return pd.DataFrame(records)


def paired(df: pd.DataFrame) -> pd.DataFrame:
    by = df.groupby(["uid", "model"]).sq.mean().pow(0.5).unstack()
    rng = np.random.default_rng(42)
    rows = []
    for key in by.columns.drop("online"):
        diff = by[key] - by.online
        low, high = np.quantile(rng.choice(diff, (10000, len(diff))).mean(axis=1), [0.025, 0.975])
        rows.append(
            dict(
                comparator=key,
                reduction=diff.mean(),
                low=low,
                high=high,
                wins=(diff > 0).sum(),
                n=len(diff),
                min_leave_one_out=(diff.sum() - diff.max()) / (len(diff) - 1),
            )
        )
    return pd.DataFrame(rows)


def score(df: pd.DataFrame, directory: Path, ref: Path | None) -> None:
    df["ae"] = (df.value - df.actual).abs()
    df["sq"] = df.ae**2
    df["cover"] = np.where(df.lo.isna(), np.nan, df.actual.between(df.lo, df.hi).astype(float))
    df["width"] = df.hi - df.lo
    df["score"] = df.width + 20 * (
        (df.lo - df.actual).clip(lower=0) + (df.actual - df.hi).clip(lower=0)
    )

    def save(table, name):
        table.to_csv(directory / f"{name}.csv", index=False, float_format="%.9g")

    df.loc[df.channel.str.startswith("sector_"), "channel"] = "sector"
    for groups, suffix in [
        ([], "overall"),
        (["condition"], "condition"),
        (["h"], "horizon"),
        (["uid"], "spheroid"),
        (["condition", "h"], "joint"),
    ]:
        save(aggregate(df, ["channel", "model", *groups]), "native_" + suffix)
    radius = df[df.channel == "radius"].copy()
    event_rows = events(radius)
    save(event_rows, "events")
    event_metrics = []
    for model, group in event_rows.groupby("model"):
        observed = group.observed_h.notna()
        predicted = group.predicted_h.notna()
        tp = observed & predicted
        event_metrics.append(
            dict(
                model=model,
                n=len(group),
                tp=tp.sum(),
                fp=(~observed & predicted).sum(),
                fn=(observed & ~predicted).sum(),
                tn=(~observed & ~predicted).sum(),
                sensitivity=predicted[observed].mean(),
                specificity=(~predicted[~observed]).mean(),
                precision=observed[predicted].mean(),
                timing_mae_h=(group.predicted_h - group.observed_h).abs()[tp].mean(),
            )
        )
    save(pd.DataFrame(event_metrics), "event_metrics")
    radius["ae"] /= radius.r0
    radius["sq"] /= radius.r0**2
    radius["score"] /= radius.r0
    radius["width"] /= radius.r0
    idx = ["uid", "origin", "h", "model"]
    if ref:
        historic = pd.read_csv(ref / "real_evaluation_rows.csv")
        historic["uid"] = historic.condition + "/" + historic.spheroid
        historic = historic.rename(
            columns=dict(
                method="model",
                origin_frame="origin",
                horizon_h="h",
                abs_err_rho="ae",
                sq_err_rho="sq",
            )
        )
        for model, g in historic.groupby("model"):
            a = g.set_index(idx[:3]).sort_index()
            b = radius[radius.model == BASE].set_index(idx[:3]).sort_index()
            if not a.index.equals(b.index):
                raise ValueError(f"{model} used different folds, origins or horizons")
            if model == BASE:
                np.testing.assert_allclose(a.ae, b.ae, atol=1e-8)
        extra = historic[~historic.model.isin(radius.model.unique())].copy()
        radius = pd.concat([radius, extra], ignore_index=True)
    save(paired(radius), "paired")
    excluded = []
    for origin in SCHEDULE:
        block = radius[radius.origin != origin]
        means = block.groupby(["model", "uid"]).sq.mean().pow(0.5).groupby("model").mean()
        excluded.append(dict(drop_origin_h=origin, **means.to_dict()))
    save(pd.DataFrame(excluded), "leave_origin_out")
    for groups, suffix in [
        ([], "overall"),
        (["condition"], "condition"),
        (["h"], "horizon"),
        (["uid"], "spheroid"),
        (["origin"], "origin"),
        (["condition", "h"], "joint"),
    ]:
        save(aggregate(radius, ["model", *groups]), "radius_" + suffix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", action="store_true", help="reuse verified frame cache")
    parser.add_argument("--reference", type=Path, help="reuse Phase 13 real evaluation directory")
    args = parser.parse_args()
    if not args.prepared:
        prepare()
    payload = json.loads(CACHE.read_text())
    data = payload.pop("series")
    RUN.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/phase13_final_twin.yaml").read_text())
    ref = args.reference or RUN / "reference"
    if not args.reference:
        # Force the historical benchmark down its raw-image route.
        cfg["protocol"]["raw_obs_cache"] = str(RUN / "unused.json")
        if Path(cfg["protocol"]["raw_obs_cache"]).exists():
            raise ValueError("unexpected legacy cache")
        run_real_evaluation(cfg, ref)
    for mode in ("loso", "loco"):
        records, folds = [], {}
        for uid in sorted(data):
            print(mode, uid, flush=True)
            rows, prior = fold(data, uid, mode == "loco", RUN / mode / uid)
            records.extend(rows)
            folds[uid] = prior
        directory = OUT / mode
        directory.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(records)
        df.to_csv(RUN / f"{mode}.csv", index=False)
        score(df, directory, ref if mode == "loso" else None)
        (RUN / f"{mode}_folds.json").write_text(encode(folds))
        manifest = dict(
            archive=payload["archive"],
            frames_sha256=digest(payload["sha256"]),
            audit=payload["audit"],
            seed=42,
            reference_seed=0,
            engine=VERSION,
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            origins=SCHEDULE,
            units=UNITS,
            cache_hash=digest(data),
            folds={
                k: {
                    field: v[field]
                    for field in (
                        "training",
                        "calibration",
                        "inner_training",
                        "settings",
                        "training_digest",
                    )
                }
                for k, v in folds.items()
            },
        )
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    from plot_mv3_online import draw

    draw(RUN, OUT)
    final = []
    for uid, series in data.items():
        obs = series[-1]
        if "spatial_edge" not in obs["flags"]:
            final.append(
                dict(
                    condition=condition(uid),
                    uid=uid,
                    burden=obs["burden"],
                    dispersed_px2=obs["values"]["dispersed"],
                )
            )
    pd.DataFrame(final).to_csv(OUT / "last_uncensored.csv", index=False)
    summary = pd.read_csv(OUT / "loso/radius_overall.csv").set_index("model")
    pair = pd.read_csv(OUT / "loso/paired.csv").set_index("comparator").loc[BASE]
    a = summary.loc["online"]
    counts = {
        flag: sum(flag in o["flags"] for rows in data.values() for o in rows)
        for flag in ("edge", "spatial_edge", "extent_censored", "core_border", "weak_denominator")
    }
    lines = [
        "# Evaluation summary",
        "",
        f"{len(data)} held-out spheroids, {int(a.n)} scored radius targets. "
        f"Adaptive RMSE {a.rmse:.4f} R₀, decelerating RMSE {summary.loc[BASE, 'rmse']:.4f} R₀. "
        f"Paired difference {pair.reduction:.4f} R₀ (95% interval "
        f"{pair.low:.4f} to {pair.high:.4f}). "
        f"Adaptive coverage {a.coverage:.1%}, mean width {a.width:.4f} R₀.",
        "",
        "## Frame flags",
        "",
        "| Flag | Frames |",
        "|---|---:|",
        *[f"| {k} | {v} |" for k, v in counts.items()],
        "",
        "See [the protocol](protocol.md) for definitions and [the implementation report]"
        "(../../MV3_ONLINE.md) for interpretation.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
