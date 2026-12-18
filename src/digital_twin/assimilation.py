"""Stochastic ensemble Kalman filter (perturbed observations) in ensemble space.

The augmented state is z = [a_1..a_q, log D, log r, log K]. Observations are
y = H(u) + ε with ε ~ N(0, σ² I); H selects observed pixels. The gain is
applied through the Woodbury identity so that the cost is O(N² m) for N
members and m observations, with no m × m inverse.
"""

from __future__ import annotations

import numpy as np


def analysis(z: np.ndarray, y_pred: np.ndarray, y_obs: np.ndarray, obs_sd: float,
             rng: np.random.Generator, inflation: float = 1.0) -> np.ndarray:
    """One EnKF analysis step.

    z: (N, n) forecast ensemble of augmented states.
    y_pred: (N, m) predicted observations H(z_i).
    y_obs: (m,) observation vector. obs_sd: observation-error standard deviation.
    inflation: multiplicative inflation of forecast anomalies (≥ 1).
    """
    z = np.asarray(z, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    if z.ndim != 2 or y_pred.ndim != 2 or y_pred.shape[0] != z.shape[0]:
        raise ValueError("z and y_pred must be 2-D ensembles with the same member count")
    n_mem = z.shape[0]
    if n_mem < 2:
        raise ValueError("ensemble needs at least two members")
    if y_obs.shape != (y_pred.shape[1],) or y_obs.size == 0:
        raise ValueError("y_obs must match the non-empty observation dimension")
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(y_pred)) \
            or not np.all(np.isfinite(y_obs)):
        raise ValueError("EnKF inputs must be finite")
    if not np.isfinite(obs_sd) or obs_sd <= 0:
        raise ValueError("obs_sd must be finite and positive")
    if not np.isfinite(inflation) or inflation < 1.0:
        raise ValueError("inflation must be finite and at least one")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy Generator")
    zm, ym = z.mean(0), y_pred.mean(0)
    za = (z - zm) * inflation
    ya = (y_pred - ym) * inflation
    z_f, y_f = zm + za, ym + ya
    s = ya / (np.sqrt(n_mem - 1) * obs_sd)  # (N, m) whitened obs anomalies
    innov = (y_obs + rng.normal(0.0, obs_sd, y_f.shape) - y_f) / obs_sd  # (N, m) whitened
    w = _apply_inverse(s, innov)  # innov (I + SᵀS)⁻¹, (N, m)
    # K d = Za^T S (S^T S + I)^{-1} d / sqrt(N-1) (in whitened units)
    incr = (w @ s.T) @ za / np.sqrt(n_mem - 1)
    return z_f + incr


def predicted_covariance_reduction(z: np.ndarray, y_pred: np.ndarray, obs_sd: float,
                                   idx: slice) -> float:
    """Expected log-det reduction of the covariance of z[:, idx] from one observation.

    Linear-Gaussian approximation from the forecast ensemble:
    P_a = P - P_zy (P_yy + R)^{-1} P_yz. Returns log det P - log det P_a
    (natural log), which does not depend on the observed values.
    """
    z = np.asarray(z, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if z.ndim != 2 or y_pred.ndim != 2 or z.shape[0] != y_pred.shape[0] or z.shape[0] < 2:
        raise ValueError("z and y_pred must be 2-D ensembles with at least two matching members")
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("EnKF covariance inputs must be finite")
    if not np.isfinite(obs_sd) or obs_sd <= 0:
        raise ValueError("obs_sd must be finite and positive")
    n_mem = z.shape[0]
    if z[:, idx].shape[1] == 0:
        raise ValueError("covariance reduction requires at least one state dimension")
    za = (z[:, idx] - z[:, idx].mean(0)) / np.sqrt(n_mem - 1)
    s = (y_pred - y_pred.mean(0)) / (np.sqrt(n_mem - 1) * obs_sd)
    p = za.T @ za
    # P_zy (P_yy + R)⁻¹ P_yz = Zaᵀ S (I + SᵀS)⁻¹ Sᵀ Za
    zs = za.T @ s  # (k, m)
    p_a = p - _apply_inverse(s, zs) @ zs.T
    sign_p, ld_p = np.linalg.slogdet(p)
    sign_a, ld_a = np.linalg.slogdet(p_a)
    if sign_p <= 0 or sign_a <= 0:
        raise np.linalg.LinAlgError("ensemble covariance not positive definite")
    return float(ld_p - ld_a)


def information_gain(y_pred: np.ndarray, obs_sd: float) -> float:
    """Expected log-det reduction of the full state covariance (within the ensemble subspace).

    For a linear-Gaussian update this equals log det(I + S Sᵀ) with S the whitened
    predicted-observation anomalies; it stays defined when the state dimension
    exceeds the ensemble size.
    """
    y_pred = np.asarray(y_pred, dtype=float)
    if y_pred.ndim != 2 or y_pred.shape[0] < 2 or y_pred.shape[1] < 1 \
            or not np.all(np.isfinite(y_pred)):
        raise ValueError("y_pred must be a finite 2-D ensemble with at least two members")
    if not np.isfinite(obs_sd) or obs_sd <= 0:
        raise ValueError("obs_sd must be finite and positive")
    n_mem = y_pred.shape[0]
    s = (y_pred - y_pred.mean(0)) / (np.sqrt(n_mem - 1) * obs_sd)
    small = s @ s.T if s.shape[0] <= s.shape[1] else s.T @ s
    return float(np.linalg.slogdet(np.eye(small.shape[0]) + small)[1])


def _apply_inverse(s: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rows of x times (I_m + SᵀS)⁻¹, for S of shape (N, m) and x of shape (k, m)."""
    s, x = np.asarray(s, dtype=float), np.asarray(x, dtype=float)
    if s.ndim != 2 or x.ndim != 2 or x.shape[1] != s.shape[1]:
        raise ValueError("s and x must be 2-D with matching observation dimensions")
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(x)):
        raise ValueError("linear-solve inputs must be finite")
    n_mem, m = s.shape
    if m <= n_mem:
        return np.linalg.solve(np.eye(m) + s.T @ s, x.T).T
    # Woodbury: (I + SᵀS)⁻¹ = I − Sᵀ (I + S Sᵀ)⁻¹ S
    return x - np.linalg.solve(np.eye(n_mem) + s @ s.T, s @ x.T).T @ s
