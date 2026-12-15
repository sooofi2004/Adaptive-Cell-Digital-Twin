"""Training-only identifiable parameter subspaces for reaction-diffusion twins.

The Phase 7 axis-wise gate can only open or close D, r and K independently. That is
overly restrictive when parameters are correlated: an identifiable combination may
exist even when none of the coordinate axes is stable enough to update.

This module reconstructs the local covariance shape from recorded CRLB standard
errors and correlation matrices, standardises it by the between-experiment prior
spread, and retains only principal directions that are both informative and stable
between short and long fitting windows. All inputs are restricted to training folds.
"""

from __future__ import annotations

import numpy as np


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
    A direction is retained only when its median short-to-long window drift and
    its noise/budget-scaled CRLB standard deviation are both below ratio times
    the between-experiment spread in that direction.

    ident must be the per-experiment output of identifiability_analysis.py.
    The held-out experiment is never accessed: only train_ids are read.
    """
    if not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be in (0, 1]")
    train_ids = [int(i) for i in train_ids]
    if len(train_ids) < 2 or len(set(train_ids)) != len(train_ids):
        raise ValueError("at least two distinct training experiment IDs are required")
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

    cov_z = []
    info_z = []
    for key in ids:
        record = ex[key]["windows"][str(short_window)]
        se = np.asarray(record["crlb_sd_log"], dtype=float)
        corr = np.asarray(record.get("corr", np.eye(3)), dtype=float)
        if se.shape != (3,) or corr.shape != (3, 3):
            raise ValueError(f"invalid local identifiability shape for experiment {key}")
        if not np.all(np.isfinite(se)) or np.any(se < 0) or not np.all(np.isfinite(corr)):
            raise ValueError(f"non-finite or negative local uncertainty for experiment {key}")
        if not np.allclose(corr, corr.T, atol=1e-6):
            raise ValueError(f"local parameter correlation is not symmetric for experiment {key}")
        corr = 0.5 * (corr + corr.T)
        if np.linalg.eigvalsh(corr).min() < -1e-6:
            raise ValueError(f"local parameter correlation is not positive semidefinite for {key}")
        cov_phi = np.outer(se, se) * corr
        scale = np.outer(prior_sd, prior_sd)
        cov = measurement_scale**2 * cov_phi / scale
        cov = 0.5 * (cov + cov.T)
        eig = np.linalg.eigvalsh(cov)
        if eig[0] <= 0:
            cov += np.eye(3) * (max(0.0, -float(eig[0])) + 1e-12)
        cov_z.append(cov)
        info_z.append(np.linalg.pinv(cov, rcond=1e-10))

    mean_information = np.mean(info_z, axis=0)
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
            np.sqrt(max(float(v @ cov @ v), 0.0)) for cov in cov_z
        ]))
        keep = bool(drift < ratio and uncertainty < ratio and eigenvalues[j] > 0.0)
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
        "directions": directions,
        "training_ids": train_ids,
        "short_window": int(short_window),
        "long_window": int(long_window),
        "ratio": float(ratio),
    }
