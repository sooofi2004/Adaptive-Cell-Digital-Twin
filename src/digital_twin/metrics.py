"""Forecast and uncertainty metrics. Fields are compared in their native units."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _paired(pred, true):
    pred, true = np.asarray(pred, dtype=float), np.asarray(true, dtype=float)
    if pred.shape != true.shape:
        raise ValueError("prediction and truth must have identical shapes")
    if pred.size == 0:
        raise ValueError("metrics require at least one value")
    if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(true)):
        raise ValueError("prediction and truth must be finite")
    return pred, true


def rmse(pred, true) -> float:
    pred, true = _paired(pred, true)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mae(pred, true) -> float:
    pred, true = _paired(pred, true)
    return float(np.mean(np.abs(pred - true)))


def rel_l2(pred, true) -> float:
    """Relative L2 error; return 0 or infinity when the truth norm is exactly zero."""
    pred, true = _paired(pred, true)
    denominator = float(np.linalg.norm(true))
    numerator = float(np.linalg.norm(pred - true))
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else float("inf")
    return numerator / denominator


def front_distance(pred, true, threshold: float, dx: float) -> float:
    """Symmetric mean distance (same unit as dx) between threshold contours."""
    pred, true = _paired(pred, true)
    if pred.ndim != 2:
        raise ValueError("front_distance expects two-dimensional fields")
    if not np.isfinite(threshold):
        raise ValueError("front threshold must be finite")
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError("dx must be finite and positive")

    def boundary(field):
        mask = field > threshold
        return mask ^ ndimage.binary_erosion(mask)

    bp, bt = boundary(pred), boundary(true)
    if not bp.any() or not bt.any():
        return float("nan")
    dt_t = ndimage.distance_transform_edt(~bt)
    dt_p = ndimage.distance_transform_edt(~bp)
    return float(0.5 * (dt_t[bp].mean() + dt_p[bt].mean()) * dx)


def interval_coverage(ensemble, true, level: float = 0.9, obs_sd: float = 0.0,
                      rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Empirical coverage and mean width of central ensemble intervals.

    Ensemble members occupy axis 0. With obs_sd > 0, independent observation
    noise is added to each member, yielding intervals for a noisy measurement.
    """
    ens = np.asarray(ensemble, dtype=float)
    true = np.asarray(true, dtype=float)
    if ens.ndim < 2 or ens.shape[0] < 1:
        raise ValueError("ensemble must have a non-empty member axis and at least one value axis")
    if ens.shape[1:] != true.shape or true.size == 0:
        raise ValueError("truth shape must match one ensemble member")
    if not np.all(np.isfinite(ens)) or not np.all(np.isfinite(true)):
        raise ValueError("ensemble and truth must be finite")
    if not np.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("interval level must lie strictly between zero and one")
    if not np.isfinite(obs_sd) or obs_sd < 0:
        raise ValueError("obs_sd must be finite and non-negative")
    if obs_sd > 0:
        rng = rng or np.random.default_rng(0)
        ens = ens + rng.normal(0.0, obs_sd, ens.shape)
    lo, hi = np.quantile(ens, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return float(np.mean((true >= lo) & (true <= hi))), float(np.mean(hi - lo))


def noise_sd_estimate(frames: np.ndarray) -> float:
    """Estimate white observation noise from second temporal differences.

    For a smooth signal plus white noise of standard deviation sigma, the
    second difference has standard deviation sqrt(6)*sigma. Only pixels
    occupied in all three frames are used. A data set without such pixels
    cannot support this estimate and raises instead of silently returning NaN.
    """
    frames = np.asarray(frames, dtype=float)
    if frames.ndim != 3 or frames.shape[0] < 3:
        raise ValueError("noise estimation requires at least three 2-D frames")
    if not np.all(np.isfinite(frames)):
        raise ValueError("frames must be finite")
    d2 = frames[2:] - 2 * frames[1:-1] + frames[:-2]
    occupied = (frames[2:] > 0) & (frames[1:-1] > 0) & (frames[:-2] > 0)
    if not np.any(occupied):
        raise ValueError("no pixel is occupied in three consecutive frames")
    return float(np.std(d2[occupied]) / np.sqrt(6.0))
