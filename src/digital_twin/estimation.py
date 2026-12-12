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


def fit_log_parameters(simulate, u0, observed, frame_idx, phi0, bounds=None) -> Fit:
    """Fit log-parameters so that ``simulate(u0, phi, n)[frame_idx - 1]`` matches ``observed``.

    ``simulate`` returns frames 1..n after ``u0``; ``frame_idx`` are frame numbers
    (>= 1) counted from ``u0``. Only the supplied frames enter the fit.
    """
    frame_idx = np.asarray(frame_idx)
    n = int(frame_idx.max())
    obs = jnp.asarray(observed)
    sel = jnp.asarray(frame_idx - 1)

    def res(phi):
        return (simulate(u0, phi, n)[sel] - obs).ravel()

    jac = jax.jit(jax.jacfwd(res))
    res_j = jax.jit(res)
    lo, hi = (-np.inf, np.inf) if bounds is None else bounds
    out = least_squares(lambda p: np.asarray(res_j(p)), np.asarray(phi0, float),
                        jac=lambda p: np.asarray(jac(p)), bounds=(lo, hi), method="trf",
                        x_scale="jac")
    return Fit(out.x, float(out.cost), float(np.sqrt(2 * out.cost / out.fun.size)), out.jac)


def identifiability(fit: Fit, noise_sd: float | None = None) -> dict:
    """Local (Fisher-information) identifiability of log-parameters.

    Gauss–Newton approximation: Cov(phi) ≈ σ² (JᵀJ)⁻¹ with σ estimated from the
    fit residuals unless given. Returns standard errors, correlations and the
    condition number of JᵀJ. Residual correlation in space and time is ignored,
    so the standard errors are optimistic; they rank parameters rather than
    give calibrated intervals.
    """
    j = fit.jacobian
    sigma = fit.rmse if noise_sd is None else noise_sd
    fim = j.T @ j
    cov = sigma**2 * np.linalg.pinv(fim)
    se = np.sqrt(np.diag(cov))
    corr = cov / np.outer(se, se)
    eig = np.linalg.eigvalsh(fim)
    return {"se_log": se, "corr": corr, "condition_number": float(eig[-1] / max(eig[0], 1e-300)),
            "fim_eigenvalues": eig}


def profile_parameter(simulate, u0, observed, frame_idx, phi_hat, i: int, grid,
                      bounds=None) -> np.ndarray:
    """Profile of the least-squares cost over log-parameter ``i``.

    For each value in ``grid`` the parameter is fixed and the others are refitted,
    starting from ``phi_hat``. Returns the minimised cost 0.5·Σ residual² per grid value.
    The cost is a likelihood only under independent Gaussian errors; with correlated
    residuals its curvature overstates the information, so use it for the shape (flat
    directions, asymmetry), not for calibrated intervals.
    """
    frame_idx = np.asarray(frame_idx)
    n = int(frame_idx.max())
    obs, sel = jnp.asarray(observed), jnp.asarray(frame_idx - 1)
    free = np.array([j for j in range(len(phi_hat)) if j != i])

    def full(p_free, val):
        return jnp.zeros(len(phi_hat)).at[free].set(p_free).at[i].set(val)

    def res(p_free, val):
        return (simulate(u0, full(p_free, val), n)[sel] - obs).ravel()

    res_j, jac = jax.jit(res), jax.jit(jax.jacfwd(res))
    lo, hi = (-np.inf, np.inf) if bounds is None else (np.asarray(bounds[0])[free],
                                                       np.asarray(bounds[1])[free])
    costs, start = [], np.asarray(phi_hat, float)[free]
    for val in grid:
        out = least_squares(lambda p, v=val: np.asarray(res_j(p, v)), start,
                            jac=lambda p, v=val: np.asarray(jac(p, v)), bounds=(lo, hi),
                            method="trf", x_scale="jac")
        costs.append(out.cost)
    return np.asarray(costs)
