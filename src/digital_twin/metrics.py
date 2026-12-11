"""Forecast and uncertainty metrics. Fields are compared in their native units."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def rmse(pred, true) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def mae(pred, true) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(true))))


def rel_l2(pred, true) -> float:
    true = np.asarray(true)
    return float(np.linalg.norm(np.asarray(pred) - true) / np.linalg.norm(true))


def front_distance(pred, true, threshold: float, dx: float) -> float:
    """Symmetric mean distance (same unit as dx) between the threshold contours of two fields."""
    def boundary(f):
        m = np.asarray(f) > threshold
        return m ^ ndimage.binary_erosion(m)

    bp, bt = boundary(pred), boundary(true)
    if not bp.any() or not bt.any():
        return float("nan")
    dt_t = ndimage.distance_transform_edt(~bt)
    dt_p = ndimage.distance_transform_edt(~bp)
    return float(0.5 * (dt_t[bp].mean() + dt_p[bt].mean()) * dx)


def interval_coverage(ensemble, true, level: float = 0.9, obs_sd: float = 0.0,
                      rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Empirical coverage and mean width of central ensemble intervals.

    ``ensemble`` has members on axis 0. With ``obs_sd`` > 0 observation noise is
    added to each member first, giving a predictive interval for a noisy
    measurement rather than for the latent field.
    """
    ens = np.asarray(ensemble, dtype=float)
    if obs_sd > 0:
        rng = rng or np.random.default_rng(0)
        ens = ens + rng.normal(0.0, obs_sd, ens.shape)
    lo, hi = np.quantile(ens, [(1 - level) / 2, (1 + level) / 2], axis=0)
    true = np.asarray(true)
    return float(np.mean((true >= lo) & (true <= hi))), float(np.mean(hi - lo))


def noise_sd_estimate(frames: np.ndarray) -> float:
    """Observation-noise sd from second temporal differences (u_{k+1} − 2u_k + u_{k−1}).

    For a smooth signal plus white noise of sd σ the second difference has sd √6 σ.
    Only pixels occupied in all three frames are used, so empty background does
    not dilute the estimate. The smooth part is not removed exactly; the result
    is an upper bound for slowly varying fields.
    """
    d2 = frames[2:] - 2 * frames[1:-1] + frames[:-2]
    occ = (frames[2:] > 0) & (frames[1:-1] > 0) & (frames[:-2] > 0)
    return float(np.std(d2[occ]) / np.sqrt(6.0))
