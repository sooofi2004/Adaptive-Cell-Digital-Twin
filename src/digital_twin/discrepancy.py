"""Regularised model-discrepancy correction for PDE forecasts (Track A).

    u_real ≈ u_PDE + δ(features of u_PDE, horizon)

δ is a ridge regression on local features of the PDE forecast itself (density,
its square, its Laplacian, and products with the horizon), so it can only
represent systematic, state-dependent misfit, e.g. growth that the logistic
term over- or under-predicts at a given density. It has no spatial or temporal
memory of a particular experiment and therefore cannot memorise noise
patterns. Coefficients are fitted on training experiments only; the ridge
penalty is chosen by leave-one-experiment-out cross-validation within them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .physics.fisher_kpp import laplacian

FEATURES = ("u", "u2", "lap", "h", "h*u", "h*u2", "h*lap")


def features(u: np.ndarray, h_hours: float, dx: float, scale: float) -> np.ndarray:
    """Feature matrix (n_pix, 7) for one forecast field u at horizon h (hours)."""
    v = u / scale
    lap = np.asarray(laplacian(u, dx)).ravel() * dx**2 / scale  # nondimensional curvature
    v = v.ravel()
    h = np.full_like(v, h_hours)
    return np.stack([v, v**2, lap, h, h * v, h * v**2, h * lap], axis=1)


@dataclass(frozen=True)
class Ridge:
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float
    lam: float
    scale: float  # density scale used for the target

    def predict(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std) @ self.coef * self.scale + self.intercept * self.scale


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float, scale: float) -> Ridge:
    mean, std = x.mean(0), x.std(0) + 1e-12
    z = (x - mean) / std
    t = y / scale
    b0 = t.mean()
    a = z.T @ z + lam * len(t) * np.eye(z.shape[1])
    coef = np.linalg.solve(a, z.T @ (t - b0))
    return Ridge(mean, std, coef, float(b0), lam, scale)


def select_lambda(blocks: list[tuple[np.ndarray, np.ndarray]], lams, scale: float) -> tuple:
    """Leave-one-block-out CV over ridge penalties; blocks are (X, y) per experiment."""
    scores = []
    for lam in lams:
        err = []
        for i, (xv, yv) in enumerate(blocks):
            xt = np.concatenate([b[0] for j, b in enumerate(blocks) if j != i])
            yt = np.concatenate([b[1] for j, b in enumerate(blocks) if j != i])
            m = fit_ridge(xt, yt, lam, scale)
            err.append(np.mean((yv - m.predict(xv)) ** 2))
        scores.append(float(np.mean(err)))
    best = lams[int(np.argmin(scores))]
    return best, scores
