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
    n_mem = z.shape[0]
    if n_mem < 2:
        raise ValueError("ensemble needs at least two members")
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
    n_mem = z.shape[0]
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
    n_mem = y_pred.shape[0]
    s = (y_pred - y_pred.mean(0)) / (np.sqrt(n_mem - 1) * obs_sd)
    small = s @ s.T if s.shape[0] <= s.shape[1] else s.T @ s
    return float(np.linalg.slogdet(np.eye(small.shape[0]) + small)[1])


def _apply_inverse(s: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rows of x times (I_m + SᵀS)⁻¹, for S of shape (N, m) and x of shape (k, m)."""
    n_mem, m = s.shape
    if m <= n_mem:
        return np.linalg.solve(np.eye(m) + s.T @ s, x.T).T
    # Woodbury: (I + SᵀS)⁻¹ = I − Sᵀ (I + S Sᵀ)⁻¹ S
    return x - np.linalg.solve(np.eye(n_mem) + s @ s.T, s @ x.T).T @ s
