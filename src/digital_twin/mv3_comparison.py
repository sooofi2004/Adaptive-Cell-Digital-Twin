"""Paired sensitivity diagnostics on complete hourly forecasts, one unit per spheroid."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .mv3_folds import SCHEDULE, condition


def _paired_rmse(df: pd.DataFrame, comparator: str) -> pd.DataFrame:
    residuals = df[[comparator, "selected"]].sub(df["actual"], axis=0).div(df["r0"], axis=0)
    return np.sqrt(residuals.pow(2).groupby(df.uid).mean())


def _check(df, comparator):
    if df.empty or df.duplicated(["uid", "origin", "lead"]).any():
        raise ValueError("expected unique forecast pairs")
    keys = ["origin", "target", "lead", "r0", "actual", "selected", comparator]
    if not np.isfinite(df[keys].to_numpy()).all() or (df.r0 <= 0).any():
        raise ValueError("invalid radius or time in comparison")
    if not (df.origin + df.lead == df.target).all() or not pd.api.types.is_bool_dtype(df.covered):
        raise ValueError("invalid clock or coverage indicator")
    expected = {(t, h) for t, leads in SCHEDULE.items() for h in leads}
    for uid, group in df.groupby("uid", dropna=False):
        if not isinstance(uid, str) or not (group.arm == condition(uid)).all():
            raise ValueError("inconsistent arm or specimen")
        if set(zip(group.origin, group.lead, strict=True)) != expected:
            raise ValueError("incomplete schedule")
        if group.r0.nunique() != 1 or (group.groupby("target").actual.nunique() > 1).any():
            raise ValueError("inconsistent reference or observed radius")


def compare(df: pd.DataFrame, comparator: str = "profile") -> tuple[dict, pd.DataFrame]:
    """Positive differences favour the selector. Deletions affect scoring only."""
    _check(df, comparator)
    scores = _paired_rmse(df, comparator)
    diff = scores[comparator] - scores.selected
    if len(diff) < 2:
        raise ValueError("paired sensitivity requires multiple spheroids")
    rows = []

    def add(kind, key, pair):
        means = pair.mean()
        rows.append(
            dict(
                group=kind,
                level=key,
                n_spheroids=len(pair),
                comparator=means[comparator],
                selected=means.selected,
                reduction=means[comparator] - means.selected,
            )
        )

    add("all", "all", scores)
    for uid in scores.index:
        add("omit_spheroid", uid, scores.drop(index=uid))
    for origin in SCHEDULE:
        add("omit_origin", origin, _paired_rmse(df.loc[df.origin != origin], comparator))
    for arm, group in df.groupby("arm"):
        add("arm", arm, _paired_rmse(group, comparator))
    for lead in (1, 3, 6, 12):
        add("lead", lead, _paired_rmse(df.loc[df.lead == lead], comparator))
    sensitivity = pd.DataFrame(rows)
    rng = np.random.default_rng(42)
    # Resample whole spheroids within arms, preserving the original arm counts.
    parts = [
        rng.choice(g.to_numpy(), size=(10000, len(g))).sum(axis=1)
        for _, g in diff.groupby(diff.index.map(condition))
    ]
    boot = np.sum(parts, axis=0) / len(diff)
    reference = float(scores[comparator].mean())
    coverage = float(df.covered.mean())
    worst = sensitivity.groupby("group").reduction.min()
    summary = dict(
        comparator=comparator,
        n_spheroids=len(diff),
        n_predictions=len(df),
        wins=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
        reduction=float(diff.mean()),
        stratified_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        coverage=coverage,
        relative_reduction=float(diff.mean() / reference) if reference > 0 else None,
        five_percent_gain=bool(reference > 0 and diff.mean() >= 0.05 * reference),
        all_spheroid_deletions_win=bool(worst["omit_spheroid"] > 0),
        all_origin_deletions_win=bool(worst["omit_origin"] > 0),
        arm_margin=bool(worst["arm"] >= -0.02),
        lead_margin=bool(worst["lead"] >= -0.02),
        coverage_in_range=0.85 <= coverage <= 0.95,
    )
    return summary, sensitivity
