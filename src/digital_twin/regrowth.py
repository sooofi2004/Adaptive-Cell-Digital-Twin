"""Experimental, fixed-landmark regrowth models. No patient inference."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

FEATURES = (
    "firstorder_Mean",
    "firstorder_Variance",
    "firstorder_Skewness",
    "firstorder_Entropy",
    "glcm_Contrast",
    "glcm_Correlation",
)
TIMES = (0, 3, 5)


def columns(day):
    if day not in TIMES:
        raise ValueError("use only pre-event landmarks")
    return [f"original_{f}_day{day}" for f in FEATURES]


def features(d, cutoff):
    """Fixed assay metadata plus the available prefix, never IDs or outcome fields."""
    dose = d["dose (Gy)"].to_numpy()
    heat = np.column_stack(
        (
            (d.temperature == 42.5) & (d.time == 30),
            (d.temperature == 42.5) & (d.time >= 60),
            d.temperature == 46.5,
        )
    )
    parts = [dose[:, None], heat, heat * dose[:, None]]
    if cutoff is not None:
        if cutoff not in TIMES:
            raise ValueError("cutoff must precede day 7")
        start = d[columns(0)].to_numpy(float)
        parts.append(start)
        for t in TIMES[1:]:
            if t <= cutoff:
                parts.append(d[columns(t)].to_numpy(float) - start)
    x = np.column_stack(parts)
    if not np.isfinite(x).all():
        raise ValueError("incomplete inputs")
    return x


def ridge_predict(train, label, test):
    """Training-only scaling and unpenalized intercept. L2 penalty is ||beta||² / 2."""
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd > 1e-10, sd, 1.0)
    x = (train - mu) / sd
    y = np.asarray(label, float)
    if set(y) != {0, 1}:
        raise ValueError("both event states are required")

    def objective(w):
        logits = x @ w[1:] + w[0]
        loss = (np.logaddexp(0.0, logits) - y * logits).sum() + 0.5 * w[1:] @ w[1:]
        delta = expit(logits) - y
        return loss, np.r_[delta.sum(), x.T @ delta + w[1:]]

    res = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return expit((test - mu) / sd @ res.x[1:] + res.x[0])


def score_batch(training, unseen):
    """Both tables must contain a single matching line. Test outcomes are not required."""
    if (
        training.line.nunique() != 1
        or set(unseen.line) != set(training.line)
        or set(training.batch) != {"20190315"}
        or set(unseen.batch) != {"20190617"}
        or set(training.plate) & set(unseen.plate)
        or set(training.well) & set(unseen.well)
    ):
        raise ValueError("expected separate March and June experiments of one cell line")
    result = unseen[["well", "line", "plate", "time", "temperature", "dose (Gy)"]].copy()
    y = training.event.to_numpy()
    result["prevalence"] = y.mean()
    for cutoff in (None, *TIMES):
        name = "protocol" if cutoff is None else f"day{cutoff}"
        result[name] = ridge_predict(features(training, cutoff), y, features(unseen, cutoff))
    return result


def auc(y, p):
    """Mann–Whitney form with average ranks for ties."""
    pos = np.asarray(y, dtype=bool)
    n = pos.sum()
    if not 0 < n < len(pos):
        raise ValueError("undefined AUC")
    return (rankdata(p)[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n))
