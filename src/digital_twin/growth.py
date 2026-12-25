"""A finite-grid Gaussian growth model for one projected spheroid per well.

The latent state is the vector of equivalent radii at acquisition times.
This is equivalent to an initial radius and piecewise-constant radial velocities.
All linear updates are exact under the fitted Gaussian working model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class Archive:
    times: np.ndarray
    keys: tuple[str, ...]
    mean: np.ndarray
    signal: np.ndarray
    noise: np.ndarray
    observations: np.ndarray

    @classmethod
    def fit(cls, times, references: dict[str, np.ndarray]) -> Archive:
        """Fit one line/condition at a time using complete historical wells only."""
        t = np.array(times, dtype=float, copy=True)
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.isfinite(t).all()
            or t[0] != 0
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("use a strictly increasing time grid beginning at zero")
        keys = tuple(sorted(references))
        y = np.array([references[k] for k in keys], dtype=float)
        if (
            len(keys) < 2
            or y.shape != (len(keys), len(t))
            or not np.isfinite(y).all()
            or (y <= 0).any()
        ):
            raise ValueError("need at least two complete positive radius histories")
        s = np.cov(y, rowvar=False)
        return cls(t, keys, y.mean(axis=0), 0.9 * s, 0.1 * s.diagonal() + 1.0, y)

    def start(self, uid: str) -> GrowthTwin:
        if not uid or uid in self.keys:
            raise ValueError("supply a distinct target outside the reference bank")
        return GrowthTwin(uid, self)


class GrowthTwin:
    """Issue immutable predictions, then score before assimilating new data."""

    def __init__(self, uid: str, archive: Archive):
        if not uid or uid in archive.keys:
            raise ValueError("target in reference set or missing")
        self.uid, self.archive = uid, archive
        self.mean = archive.mean.copy()
        self.cov = archive.signal.copy()
        self._i = -1
        self._pending: dict[tuple[int, int], float] = {}
        self._observed: list[float] = []

    def observe(self, t: float, radius: float) -> list[dict]:
        i, grid = self._i + 1, self.archive.times
        if i >= len(grid) or t != grid[i] or not np.isfinite(radius) or radius <= 0:
            raise ValueError("expected next scheduled time and a positive finite radius")
        due = []
        for (origin, target), value in list(self._pending.items()):
            if target == i:
                due.append(
                    dict(
                        origin=grid[origin],
                        target=t,
                        prediction=value,
                        actual=radius,
                        error=value - radius,
                    )
                )
                del self._pending[origin, target]
        column = self.cov[:, i].copy()
        variance = self.cov[i, i] + self.archive.noise[i]
        self.mean += (column / variance) * (radius - self.mean[i])
        self.cov -= np.outer(column, column) / variance
        self._observed.append(float(radius))
        self._i = i
        return due

    def state(self) -> dict:
        if self._i < 0:
            raise ValueError("no measurements")
        i, t = self._i, self.archive.times
        state = dict(
            uid=self.uid,
            time=t[i],
            observed_px=self._observed[-1],
            radius_px=max(0.0, self.mean[i]),
            radius_sd_px=np.sqrt(max(0.0, self.cov[i, i])),
            velocity=None,
            velocity_sd=None,
        )
        if i:
            dt = t[i] - t[i - 1]
            var = self.cov[i, i] + self.cov[i - 1, i - 1] - 2 * self.cov[i, i - 1]
            state.update(
                velocity=(self.mean[i] - self.mean[i - 1]) / dt,
                velocity_sd=np.sqrt(max(var, 0.0)) / dt,
            )
        return state

    def forecast(self) -> list[dict]:
        if self._i < 0:
            raise ValueError("no measurements")
        i, grid = self._i, self.archive.times
        rows = []
        for j in range(i + 1, len(grid)):
            radius = float(max(0.0, self.mean[j]))
            self._pending[i, j] = radius
            rows.append(
                dict(
                    origin=grid[i],
                    target=grid[j],
                    prediction=radius,
                    predictive_sd=np.sqrt(self.cov[j, j] + self.archive.noise[j]),
                    mean_change=(radius - self._observed[-1]) / (grid[j] - grid[i]),
                )
            )
        return rows


def gompertz(times, radii, future):
    """Prefix-only least-squares fit in log radius, anchored at the first scan.

    d log(R)/dt = b exp(-k t), b >= 0. k is profiled on a broad
    dimensionless range. Neither coefficient denotes a division rate.
    """
    t, y = np.asarray(times), np.log(np.asarray(radii) / radii[0])

    def basis(s, k):
        return -np.expm1(-k * s) / k

    def fit(k):
        x = basis(t, k)
        b = max(0.0, x @ y / (x @ x))
        return np.sum((y - b * x) ** 2), b

    opt = minimize_scalar(
        lambda k: fit(k)[0],
        bounds=(1e-5 / t[-1], 10 / t[1]),
        method="bounded",
        options={"xatol": 1e-10},
    )
    if not opt.success:
        raise RuntimeError("Gompertz fit failed")
    return radii[0] * np.exp(fit(opt.x)[1] * basis(np.asarray(future), opt.x))


def baselines(bank, grid, prefix):
    """Same prefix and historical examples as the adaptive model."""
    n = len(prefix)
    y, p = np.asarray(bank), np.asarray(prefix)
    t, future = grid[:n], grid[n:]
    beta = np.polyfit(t, p, 1)
    return dict(
        persistence=np.repeat(p[-1], len(future)),
        trend=np.maximum(0.0, np.polyval(beta, future)),
        gompertz=gompertz(t, p, future),
        group_mean=y[:, n:].mean(axis=0),
        anchored=np.maximum(0.0, p[-1] + (y[:, n:] - y[:, [n - 1]]).mean(axis=0)),
        proportional=p[-1] * (y[:, n:] / y[:, [n - 1]]).mean(axis=0),
    )
