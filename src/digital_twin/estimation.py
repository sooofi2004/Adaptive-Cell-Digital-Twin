"""Least-squares parameter estimation and local identifiability for PDE forecasters."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Fit:
    phi: np.ndarray  # log-parameters
    cost: float  # 0.5 * sum of squared residuals
    rmse: float
    jacobian: np.ndarray  # d residual / d phi at the optimum, (n_obs, n_par)


def _fit_inputs(simulate, u0, observed, frame_idx, phi, bounds=None):
    """Validate a chronological parameter-fit problem and return normalised arrays."""
    u0 = np.asarray(u0, dtype=float)
    observed = np.asarray(observed, dtype=float)
    frame_idx = np.asarray(frame_idx)
    phi = np.asarray(phi, dtype=float)
    if u0.ndim < 1 or u0.size == 0 or not np.all(np.isfinite(u0)):
        raise ValueError("u0 must be a non-empty finite field")
    if frame_idx.ndim != 1 or not np.issubdtype(frame_idx.dtype, np.integer) \
            or frame_idx.dtype == np.bool_:
        raise TypeError("frame_idx must be a one-dimensional integer array")
    if frame_idx.size == 0 or np.any(frame_idx < 1) or np.any(np.diff(frame_idx) <= 0):
        raise ValueError("frame_idx must be non-empty, positive, unique and increasing")
    if observed.shape != (frame_idx.size, *u0.shape) or not np.all(np.isfinite(observed)):
        raise ValueError("observed must be finite and have shape (len(frame_idx), *u0.shape)")
    if phi.ndim != 1 or phi.size < 1 or not np.all(np.isfinite(phi)):
        raise ValueError("initial log-parameters must be a finite vector")
    if bounds is None:
        lo, hi = np.full(phi.shape, -np.inf), np.full(phi.shape, np.inf)
    else:
        if len(bounds) != 2:
            raise ValueError("bounds must be a (lower, upper) pair")
        lo, hi = (np.asarray(v, dtype=float) for v in bounds)
        if lo.shape != phi.shape or hi.shape != phi.shape or np.any(np.isnan(lo)) \
                or np.any(np.isnan(hi)) or np.any(lo >= hi):
            raise ValueError("parameter bounds must be ordered vectors matching phi")
        if np.any(phi < lo) or np.any(phi > hi):
            raise ValueError("initial parameters must lie inside the configured bounds")
    if not callable(simulate):
        raise TypeError("simulate must be callable")
    return u0, observed, frame_idx.astype(int), phi, (lo, hi)


def fit_log_parameters(simulate, u0, observed, frame_idx, phi0, bounds=None) -> Fit:
    """Fit log-parameters so simulate(u0, phi, n)[frame_idx - 1] matches observed.

    frame_idx contains strictly increasing frame numbers counted from u0, with
    frame 1 the first simulated frame. Only supplied observations enter the fit.
    """
    u0, obs, frame_idx, phi0, (lo, hi) = _fit_inputs(
        simulate, u0, observed, frame_idx, phi0, bounds
    )
    n = int(frame_idx[-1])
    sel = jnp.asarray(frame_idx - 1)
    obs_j = jnp.asarray(obs)
    u0_j = jnp.asarray(u0)

    def residual(phi):
        return (simulate(u0_j, phi, n)[sel] - obs_j).ravel()

    jac = jax.jit(jax.jacfwd(residual))
    residual_jit = jax.jit(residual)
    out = least_squares(lambda p: np.asarray(residual_jit(p)), phi0,
                        jac=lambda p: np.asarray(jac(p)), bounds=(lo, hi),
                        method="trf", x_scale="jac")
    if not np.isfinite(out.cost) or not np.all(np.isfinite(out.jac)):
        raise FloatingPointError("parameter fit returned a non-finite cost or Jacobian")
    return Fit(out.x, float(out.cost),
               float(np.sqrt(2 * out.cost / out.fun.size)), out.jac)


def identifiability(fit: Fit, noise_sd: float | None = None) -> dict:
    """Local Gauss-Newton identifiability of the fitted log-parameters.

    Cov(phi) ≈ sigma² (JᵀJ)^+; the pseudo-inverse is used when the local
    Fisher-information matrix is rank deficient. Such a case is explicitly
    reported with an infinite condition number rather than a misleading finite
    value. Correlations of zero-variance coordinates are set to zero.
    """
    j = np.asarray(fit.jacobian, dtype=float)
    if j.ndim != 2 or j.shape[0] < 1 or j.shape[1] < 1 or not np.all(np.isfinite(j)):
        raise ValueError("fit Jacobian must be a finite non-empty matrix")
    sigma = fit.rmse if noise_sd is None else noise_sd
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("noise standard deviation must be finite and non-negative")
    fim = j.T @ j
    fim = 0.5 * (fim + fim.T)
    cov = sigma**2 * np.linalg.pinv(fim, rcond=1e-12)
    cov = 0.5 * (cov + cov.T)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = np.outer(se, se)
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    corr[np.diag_indices_from(corr)] = (se > 0).astype(float)
    eig = np.maximum(np.linalg.eigvalsh(fim), 0.0)
    tol = max(float(eig[-1]), 1.0) * np.finfo(float).eps * max(fim.shape) * 10
    positive = eig[eig > tol]
    condition = float(eig[-1] / eig[0]) if eig[0] > tol else float("inf")
    return {
        "se_log": se,
        "corr": corr,
        "condition_number": condition,
        "fim_eigenvalues": eig,
        "fim_rank": int(positive.size),
        "cov_log": cov,
    }


def profile_parameter(simulate, u0, observed, frame_idx, phi_hat, i: int, grid,
                      bounds=None) -> np.ndarray:
    """Profile the least-squares cost over log-parameter i, refitting all others."""
    u0, obs, frame_idx, phi_hat, (lo_all, hi_all) = _fit_inputs(
        simulate, u0, observed, frame_idx, phi_hat, bounds
    )
    if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)):
        raise TypeError("profile parameter index must be an integer")
    if i < 0 or i >= phi_hat.size:
        raise IndexError("profile parameter index is outside phi_hat")
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or grid.size < 1 or not np.all(np.isfinite(grid)):
        raise ValueError("profile grid must be a non-empty finite vector")
    if np.any(grid < lo_all[i]) or np.any(grid > hi_all[i]):
        raise ValueError("profile grid must lie inside the parameter bounds")
    n = int(frame_idx[-1])
    obs_j, sel, u0_j = jnp.asarray(obs), jnp.asarray(frame_idx - 1), jnp.asarray(u0)
    free = np.array([j for j in range(phi_hat.size) if j != i])

    def full(p_free, value):
        return jnp.zeros(len(phi_hat)).at[free].set(p_free).at[i].set(value)

    def residual(p_free, value):
        return (simulate(u0_j, full(p_free, value), n)[sel] - obs_j).ravel()

    residual_jit = jax.jit(residual)
    jac = jax.jit(jax.jacfwd(residual, argnums=0))
    lower, upper = lo_all[free], hi_all[free]
    costs = []
    start = phi_hat[free]
    for value in grid:
        if free.size == 0:
            res = np.asarray(residual_jit(np.empty(0), value))
            costs.append(0.5 * float(res @ res))
            continue
        fixed_value = float(value)
        out = least_squares(
            lambda p, v=fixed_value: np.asarray(residual_jit(p, v)),
            start,
            jac=lambda p, v=fixed_value: np.asarray(jac(p, v)),
            bounds=(lower, upper),
            method="trf",
            x_scale="jac",
        )
        if not np.isfinite(out.cost):
            raise FloatingPointError("profile fit returned a non-finite cost")
        costs.append(out.cost)
    return np.asarray(costs)
