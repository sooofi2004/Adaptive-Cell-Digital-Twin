"""Training-only identifiable parameter subspaces for reaction-diffusion twins.

The Phase 7 axis-wise gate can only open or close D, r and K independently. That is
overly restrictive when parameters are correlated: an identifiable combination may
exist even when none of the coordinate axes is stable enough to update.

This module transforms local Fisher-information matrices into prior-standardised
log-parameter coordinates and retains only principal directions that are both
informative and stable between short and long fitting windows. Fisher null-space
components are treated as unidentifiable, with infinite directional uncertainty.
All inputs are restricted to training folds.
"""

from __future__ import annotations

import numpy as np


def _directional_sd(fisher: np.ndarray, direction: np.ndarray) -> float:
    """CRLB SD for a fixed contrast; infinite if it has a null-space component."""
    values, vectors = np.linalg.eigh(fisher)
    largest = max(float(values[-1]), 0.0)
    tolerance = largest * np.finfo(float).eps * max(fisher.shape) * 10.0
    active = values > tolerance
    basis = vectors[:, active]
    null_projection = 1.0 - float(np.sum((basis.T @ direction) ** 2))
    if null_projection > 1e-8 or not np.any(active):
        return float("inf")
    variance = float(np.sum((basis.T @ direction) ** 2 / values[active]))
    return float(np.sqrt(max(variance, 0.0)))


def estimate_parameter_subspace(
    ident: dict,
    train_ids,
    setting,
    shape,
    noise_sd: float,
    short_window: int = 24,
    long_window: int = 76,
    ratio: float = 0.5,
    *,
    min_prior_sd: float = 1e-8,
) -> dict:
    """Estimate a stable, informative subspace in log(D), log(r), log(K).

    Returns an orthonormal 3 x q basis in prior-standardised log-parameter coordinates.
    Directions are ranked by the mean prior-standardised Fisher information.
    Input records must contain the full 3 x 3 Fisher matrix under each short window.
    A direction is retained only when its median short-to-long window drift and
    its noise/budget-scaled CRLB standard deviation are both below ratio times
    the between-experiment spread in that direction.

    ident must be the per-experiment output of identifiability_analysis.py.
    The held-out experiment is never accessed: only train_ids are read.
    """
    if not np.isfinite(ratio) or not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be finite and in (0, 1]")
    if not np.isfinite(min_prior_sd) or min_prior_sd <= 0:
        raise ValueError("min_prior_sd must be finite and positive")
    if not np.isfinite(noise_sd) or noise_sd <= 0:
        raise ValueError("noise_sd must be finite and positive")
    raw_ids = list(train_ids)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
           for i in raw_ids):
        raise TypeError("training experiment IDs must be integers")
    train_ids = [int(i) for i in raw_ids]
    if len(train_ids) < 2 or len(set(train_ids)) != len(train_ids) \
            or any(i < 0 for i in train_ids):
        raise ValueError("at least two distinct non-negative training experiment IDs are required")
    ids = [str(i) for i in train_ids]
    ex = ident.get("experiments", {})
    if not isinstance(ex, dict):
        raise ValueError("identifiability input must contain an experiments mapping")
    missing = [key for key in ids if key not in ex]
    if missing:
        raise KeyError(f"identifiability records missing training experiments: {missing}")
    if len(ids) < 2:
        raise ValueError("at least two training experiments are required")

    long_phi = np.asarray([
        ex[key]["windows"][str(long_window)]["phi"] for key in ids
    ], dtype=float)
    short_phi = np.asarray([
        ex[key]["windows"][str(short_window)]["phi"] for key in ids
    ], dtype=float)
    if long_phi.shape != (len(ids), 3) or short_phi.shape != long_phi.shape:
        raise ValueError("expected three log-parameters for every training experiment")
    if not np.all(np.isfinite(long_phi)) or not np.all(np.isfinite(short_phi)):
        raise ValueError("training parameter estimates must be finite")

    prior_sd = np.maximum(long_phi.std(axis=0, ddof=1), min_prior_sd)
    if not np.all(np.isfinite(prior_sd)):
        raise ValueError("training parameter spread must be finite")
    standardised_drift = (short_phi - long_phi) / prior_sd

    if len(shape) != 2 or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0
        for v in shape
    ):
        raise ValueError("shape must contain two positive integer dimensions")
    if isinstance(short_window, (bool, np.bool_)) or not isinstance(
        short_window, (int, np.integer)
    ) or short_window < 1:
        raise ValueError("short_window must be a positive integer")
    if isinstance(long_window, (bool, np.bool_)) or not isinstance(
        long_window, (int, np.integer)
    ) or long_window <= short_window:
        raise ValueError("long_window must be an integer greater than short_window")
    n_full = int(np.prod(shape))
    n_observed = int(setting.n_obs(shape))
    if n_observed <= 0 or noise_sd <= 0:
        raise ValueError("observation count and noise_sd must be positive")
    measurement_scale = np.sqrt(
        n_full * setting.every / n_observed
        * (noise_sd**2 + setting.sigma_add**2) / noise_sd**2
    )
    if not np.isfinite(measurement_scale):
        raise ValueError("observation-budget scaling is not finite")

    scale = np.diag(prior_sd)
    fisher_z = []
    for key in ids:
        record = ex[key]["windows"][str(short_window)]
        if "fim" not in record:
            raise ValueError(
                "identifiability records lack Fisher matrices; rerun "
                "scripts/identifiability_analysis.py with the current code"
            )
        fisher = np.asarray(record["fim"], dtype=float)
        if fisher.shape != (3, 3) or not np.all(np.isfinite(fisher)):
            raise ValueError(f"invalid Fisher matrix for experiment {key}")
        fisher = 0.5 * (fisher + fisher.T)
        eig = np.linalg.eigvalsh(fisher)
        eig_scale = max(float(np.max(np.abs(eig))), np.finfo(float).tiny)
        if eig[0] < -1e-8 * eig_scale:
            raise ValueError(f"Fisher matrix is not positive semidefinite for {key}")
        # FIM transforms by S_phi F S_phi, then information is reduced for
        # fewer pixels, less frequent observations and additional measurement noise.
        fisher_z.append(scale @ fisher @ scale / measurement_scale**2)

    mean_information = np.mean(fisher_z, axis=0)
    mean_information = 0.5 * (mean_information + mean_information.T)
    eigenvalues, eigenvectors = np.linalg.eigh(mean_information)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]

    directions = []
    selected = []
    for j in range(3):
        v = eigenvectors[:, j]
        drift = float(np.median(np.abs(standardised_drift @ v)))
        uncertainty = float(np.median([
            _directional_sd(fisher_i, v) for fisher_i in fisher_z
        ]))
        info_tolerance = max(float(eigenvalues[0]), np.finfo(float).tiny) \
            * np.finfo(float).eps * 3 * 10
        keep = bool(drift < ratio and uncertainty < ratio
                    and eigenvalues[j] > info_tolerance)
        directions.append({
            "direction_standardised": v.tolist(),
            "information_eigenvalue": float(eigenvalues[j]),
            "median_window_drift_sd": drift,
            "median_scaled_crlb_sd": uncertainty,
            "selected": keep,
        })
        if keep:
            selected.append(v)

    if selected:
        # The filter uses prior-standardised coordinates q = (phi - phi0) / prior_sd.
        # Keeping an orthonormal basis here makes the active and frozen complements
        # independent under the unit Gaussian prior in q-space.
        basis = np.column_stack(selected)
    else:
        basis = np.zeros((3, 0), dtype=float)

    return {
        "basis": basis,
        "rank": int(basis.shape[1]),
        "prior_sd": prior_sd,
        "measurement_scale": float(measurement_scale),
        "mean_fisher_standardised": mean_information,
        "directions": directions,
        "training_ids": train_ids,
        "short_window": int(short_window),
        "long_window": int(long_window),
        "ratio": float(ratio),
    }
