"""Training-only inner cross-validation for adaptive-front forecast settings."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .adaptive_front import AdaptiveDeceleratingTwin
from .spheroid_twin import anchored_forecast, fit_curve


def _fit_population_prior(items: Sequence[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the same-condition decelerating prior from training spheroids only."""
    if len(items) < 2:
        raise ValueError("inner prior estimation requires at least two training spheroids")
    fits = np.stack(
        [
            fit_curve(
                np.asarray(item["r_core_px"], dtype=float),
                np.asarray(item["t_h"], dtype=float),
                model="decelerating",
            )
            for item in items
        ]
    )
    mean = fits.mean(axis=0)
    empirical = np.cov(fits, rowvar=False, ddof=1)
    floor = np.array([0.20, 0.35], dtype=float)
    diagonal = np.diag(np.maximum(np.diag(empirical), floor**2))
    covariance = 0.5 * empirical + 0.5 * diagonal
    covariance += np.diag(np.maximum(floor**2 - np.diag(covariance), 0.0))
    return mean, np.sqrt(np.diag(covariance)), covariance


def _score_inner_validation_item(
    validation_item: dict,
    training_items: Sequence[dict],
    origins: Sequence[int],
    *,
    prior_temperature: float,
    adaptive_weight: float,
    min_sigma_rho: float,
    n_posterior_draws: int,
    seed: int,
) -> float:
    """Score one inner held-out spheroid without using future frames for updating."""
    prior_mean, prior_sd, prior_cov = _fit_population_prior(training_items)
    t = np.asarray(validation_item["t_h"], dtype=float)
    radius = np.asarray(validation_item["r_core_px"], dtype=float)
    sigma = validation_item.get("sigma_core_px")
    twin = AdaptiveDeceleratingTwin(
        t,
        radius,
        sigma_core_px=sigma,
        prior_log_parameters_px=prior_mean,
        prior_sd_log=prior_sd,
        prior_cov_log=prior_cov,
        prior_temperature=prior_temperature,
        n_posterior_draws=n_posterior_draws,
        min_sigma_rho=min_sigma_rho,
        seed=seed,
    )
    squared_errors = []
    r0 = float(radius[0])
    for origin in origins:
        k = int(origin)
        if k >= t.size - 1:
            continue
        record = twin.step(k)
        future_t = t[k + 1 :]
        truth = radius[k + 1 :] / r0
        adaptive_prediction = np.asarray(record["rho_core_mean"], dtype=float)
        prior_prediction = (
            anchored_forecast(
                float(radius[k]),
                float(t[k]),
                prior_mean,
                future_t,
                model="decelerating",
            )[0]
            / r0
        )
        blended = (
            adaptive_weight * adaptive_prediction
            + (1.0 - adaptive_weight) * prior_prediction
        )
        if blended.shape != truth.shape:
            raise RuntimeError("inner-validation forecast and truth dimensions differ")
        squared_errors.extend(np.square(blended - truth).tolist())
    if not squared_errors:
        raise ValueError("inner-validation spheroid has no registered forecast horizon")
    return float(np.sqrt(np.mean(squared_errors)))


def select_adaptive_front_hyperparameters(
    training_items: Sequence[dict],
    origins: Sequence[int],
    *,
    prior_temperatures: Sequence[float] = (0.25, 0.5, 1.0),
    adaptive_weights: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    min_sigma_rho: float = 0.01,
    n_posterior_draws: int = 200,
    seed: int = 0,
) -> dict:
    """Select prior strength and adaptive/blended forecast weight by inner LOO.

    Each inner validation spheroid is excluded from all prior fitting. Selection
    minimizes mean spheroid-level normalized RMSE over chronological forecasts.
    The outer test spheroid must not be included in the training_items argument.
    """
    items = list(training_items)
    if len(items) < 3:
        raise ValueError("nested adaptive selection requires at least three training spheroids")
    origin_indices = tuple(int(k) for k in origins)
    if not origin_indices:
        raise ValueError("at least one chronological forecast origin is required")
    temperatures = tuple(float(x) for x in prior_temperatures)
    weights = tuple(float(x) for x in adaptive_weights)
    if not temperatures or any(not np.isfinite(x) or x <= 0 for x in temperatures):
        raise ValueError("prior temperatures must be finite and positive")
    if not weights or any(not np.isfinite(x) or not 0.0 <= x <= 1.0 for x in weights):
        raise ValueError("adaptive weights must lie in [0, 1]")

    candidates = []
    for temperature in temperatures:
        for weight in weights:
            spheroid_scores = []
            for validation_index, validation_item in enumerate(items):
                inner_training = [
                    item for index, item in enumerate(items) if index != validation_index
                ]
                score = _score_inner_validation_item(
                    validation_item,
                    inner_training,
                    origin_indices,
                    prior_temperature=temperature,
                    adaptive_weight=weight,
                    min_sigma_rho=min_sigma_rho,
                    n_posterior_draws=n_posterior_draws,
                    seed=seed + validation_index,
                )
                spheroid_scores.append(score)
            candidates.append(
                {
                    "prior_temperature": temperature,
                    "adaptive_weight": weight,
                    "inner_cv_spheroid_mean_rmse": float(np.mean(spheroid_scores)),
                    "inner_cv_per_spheroid_rmse": spheroid_scores,
                    "n_inner_validation_spheroids": len(spheroid_scores),
                }
            )

    # Prefer the less adaptive candidate on an exact tie to reduce overreaction.
    selected = min(
        candidates,
        key=lambda item: (
            item["inner_cv_spheroid_mean_rmse"],
            item["adaptive_weight"],
            item["prior_temperature"],
        ),
    )
    return {
        "selected_prior_temperature": selected["prior_temperature"],
        "selected_adaptive_weight": selected["adaptive_weight"],
        "selected_inner_cv_spheroid_mean_rmse": selected["inner_cv_spheroid_mean_rmse"],
        "n_inner_validation_spheroids": selected["n_inner_validation_spheroids"],
        "candidates": candidates,
        "selection_scope": "inner_leave_one_spheroid_out_training_only",
    }
