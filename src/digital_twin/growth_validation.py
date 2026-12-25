"""Blocked holdouts, cross-fitted widths and strictly forward scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .growth import Archive, baselines

METHODS = (
    "twin",
    "anchored",
    "proportional",
    "group_mean",
    "day_zero",
    "persistence",
    "trend",
    "gompertz",
)


def matrices(df, column="radius_px"):
    if (
        df.pixels_sha256.isna().any()
        or df.pixels_sha256.duplicated().any()
        or df.groupby("uid")[["group", "block"]].nunique().ne(1).any().any()
    ):
        raise ValueError("unverified, duplicated or ambiguous source data")
    meta = df.drop_duplicates("uid").set_index("uid")[["group", "block"]]
    radii = df.pivot(index="uid", columns="time", values=column).sort_index(axis=1)
    if not np.isfinite(radii.values).all() or (radii.values <= 0).any():
        raise ValueError("incomplete or invalid series")
    return meta, radii


def references(meta, uid, transfer=False):
    row = meta.loc[uid]
    mask = (
        meta.group != row.group
        if transfer
        else ((meta.group == row.group) & (meta.block != row.block))
    )
    return sorted(meta.index[mask])


def fit(radii, keys):
    return Archive.fit(radii.columns.to_numpy(), {k: radii.loc[k].values for k in keys})


def calibration(meta, radii, keys, origins):
    """Empirical error percentiles by origin and target, with inner block exclusion.

    Only training wells are available here. No finite-sample guarantee is implied.
    """
    residuals = {}
    for _, group in meta.loc[keys].groupby("block"):
        sub = fit(radii, sorted(set(keys) - set(group.index)))
        for uid in group.index:
            twin = sub.start(uid)
            for t, y in radii.loc[uid].items():
                for due in twin.observe(t, y):
                    pair = (due["origin"], due["target"])
                    residuals.setdefault(pair, []).append(abs(due["error"]))
                if t in origins:
                    twin.forecast()
    return {pair: float(np.quantile(v, 0.9, method="higher")) for pair, v in residuals.items()}


def outcomes(radius, anchor, elapsed):
    """All three outputs are transformations of the same predicted size."""
    if (
        anchor <= 0
        or elapsed <= 0
        or radius < 0
        or not np.isfinite([radius, anchor, elapsed]).all()
    ):
        raise ValueError("invalid radius, anchor or lead")
    return dict(
        diameter_px=2 * radius,
        diameter_change_pct=100 * (radius / anchor - 1),
        area_change_pct=100 * ((radius / anchor) ** 2 - 1),
        radial_speed_px_per_time=(radius - anchor) / elapsed,
    )


def run_fold(bank, uid, series, origins, widths):
    """Scores are settled at observation time. No future target slice enters a fit."""
    twin = bank.start(uid)
    pending, states, scored, prefix = {}, [], [], []
    for t, y in series.items():
        for due in twin.observe(t, y):
            row = pending.pop((due["origin"], t))
            if due["prediction"] != row["twin"]:
                raise RuntimeError("issued forecast changed")
            row["actual"] = y
            scored.append(row)
        prefix.append(y)
        states.append(twin.state())
        if t == 0:
            initial = twin.mean.copy()
        if t not in origins:
            continue
        base = baselines(bank.observations, bank.times, prefix)
        for k, r in enumerate(twin.forecast()):
            target = r["target"]
            w = widths[t, target]
            pending[t, target] = dict(
                uid=uid,
                origin=t,
                target=target,
                lead=target - t,
                r0=prefix[0],
                anchor=y,
                twin=r["prediction"],
                lo=max(0.0, r["prediction"] - w),
                hi=r["prediction"] + w,
                day_zero=max(0.0, initial[len(prefix) + k]),
                **{name: v[k] for name, v in base.items()},
            )
    if pending:
        raise ValueError("unscored forecasts")
    return scored, states


def evaluate(df, origins, column="radius_px", transfer=False):
    meta, radii = matrices(df, column)
    if not set(origins).issubset(radii.columns[2:-1]):
        raise ValueError("each origin needs three observations and a future target")
    cache, records, states, folds = {}, {}, [], {}
    for uid in sorted(meta.index):
        keys = references(meta, uid, transfer)
        token = tuple(keys)
        if token not in cache:
            training = radii.loc[keys]
            cache[token] = (
                fit(training, keys),
                calibration(meta.loc[keys], training, keys, origins),
            )
        bank, widths = cache[token]
        rows, updates = run_fold(bank, uid, radii.loc[uid], origins, widths)
        folds[uid] = keys
        records[uid] = rows
        states.extend(updates)
    scores = pd.DataFrame([r for rows in records.values() for r in rows]).join(meta, on="uid")
    scores["covered"] = scores.actual.between(scores.lo, scores.hi)
    return scores, pd.DataFrame(states), folds


def per_unit(d, method):
    error = d[method] - d.actual
    return error.pow(2).groupby(d.uid).mean() ** 0.5


def summarize(d, method):
    err = d[method] - d.actual
    metrics = dict(
        method=method,
        n=d.uid.nunique(),
        issues=len(d),
        rmse_px=per_unit(d, method).mean(),
        rmse_r0=(per_unit(d, method) / d.groupby("uid").r0.first()).mean(),
        mae_px=err.abs().mean(),
        diameter_mae_px=2 * err.abs().mean(),
        diameter_mape_pct=100 * (err / d.actual).abs().mean(),
        diameter_change_mae_pp=100 * (err / d.anchor).abs().mean(),
        area_change_mae_pp=100 * ((d[method] ** 2 - d.actual**2) / d.anchor**2).abs().mean(),
        radial_speed_mae=(err / d.lead).abs().mean(),
    )
    if method == "twin":
        metrics.update(coverage=d.covered.mean(), width_px=(d.hi - d.lo).mean())
    return metrics


def paired(d, method, normalized=False):
    """Resample whole held-out blocks within line/arm, preserving paired scores."""
    gain = per_unit(d, method) - per_unit(d, "twin")
    if normalized:
        gain = gain / d.groupby("uid").r0.first()
    units = d.drop_duplicates("uid").set_index("uid")[["group", "block"]].assign(gain=gain)
    rng = np.random.default_rng(42)
    boot = np.zeros(10000)
    for _, rows in units.groupby("group"):
        scores = rows.groupby("block").gain.mean().values
        boot += rng.choice(scores, (len(boot), len(scores))).mean(axis=1) * len(rows) / len(units)
    low, high = np.quantile(boot, [0.025, 0.975])
    return dict(
        method=method,
        mean_gain=gain.mean(),
        wins=(gain > 0).sum(),
        n=len(gain),
        lower=low,
        upper=high,
    )
