"""Condition-aware functional forecast for spheroid front dynamics.

Unlike a single monotone kinetic law, this model transfers the *observed
future change profile* from other completed spheroids of the same condition.
Only the target's revealed prefix is accepted by the prediction function.
The outer held-out spheroid must never be present in training_items.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _validated_series(item: dict, *, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return a validated time/radius pair from a training spheroid."""
    if "t_h" not in item or "r_core_px" not in item:
        raise ValueError(f"{name} must contain t_h and r_core_px")
    times = np.asarray(item["t_h"], dtype=float)
    radii = np.asarray(item["r_core_px"], dtype=float)
    if (
        times.ndim != 1
        or radii.shape != times.shape
        or times.size < 2
        or not np.all(np.isfinite(times))
        or not np.all(np.isfinite(radii))
        or np.any(np.diff(times) <= 0)
        or np.any(radii <= 0)
    ):
        raise ValueError(
            f"{name} must contain matching finite, positive radii "
            "and increasing times"
        )
    return times, radii


def functional_population_delta_forecast(
    training_items: Sequence[dict],
    observed_t_h: np.ndarray,
    observed_r_core_px: np.ndarray,
    future_t_h: np.ndarray,
) -> np.ndarray:
    """Forecast normalized target radius using same-condition training trajectories.

    Each training spheroid contributes its normalized change from the target's
    current time to each requested future time. The mean change is added to the
    target's *last revealed normalized radius*. The target's unobserved future
    measurements are not accepted by this API, which makes the no-future-access
    contract explicit.

    The result is a population-mean trajectory forecast, not an individual
    biological parameter estimate or a calibrated prediction interval.
    """
    items = list(training_items)
    if len(items) < 2:
        raise ValueError("at least two same-condition training spheroids are required")

    observed_t = np.asarray(observed_t_h, dtype=float)
    observed_r = np.asarray(observed_r_core_px, dtype=float)
    future_t = np.asarray(future_t_h, dtype=float)
    if (
        observed_t.ndim != 1
        or observed_r.shape != observed_t.shape
        or observed_t.size < 1
        or not np.all(np.isfinite(observed_t))
        or not np.all(np.isfinite(observed_r))
        or np.any(observed_r <= 0)
        or np.any(np.diff(observed_t) <= 0)
    ):
        raise ValueError(
            "observed target prefix must contain matching finite positive radii "
            "and increasing times"
        )
    if (
        future_t.ndim != 1
        or not np.all(np.isfinite(future_t))
        or np.any(np.diff(future_t) <= 0)
        or (future_t.size and np.any(future_t <= observed_t[-1]))
    ):
        raise ValueError("future_t_h must be finite, increasing, and after the last observed time")
    if future_t.size == 0:
        return np.empty(0, dtype=float)

    origin_t = float(observed_t[-1])
    changes = []
    for index, item in enumerate(items):
        train_t, train_r = _validated_series(item, name=f"training_items[{index}]")
        if (
            origin_t < train_t[0]
            or np.any(future_t < train_t[0])
            or np.any(future_t > train_t[-1])
        ):
            raise ValueError(
                "training trajectories must cover the target origin "
                "and all forecast times"
            )
        train_rho = train_r / float(train_r[0])
        at_origin = float(np.interp(origin_t, train_t, train_rho))
        at_future = np.interp(future_t, train_t, train_rho)
        changes.append(at_future - at_origin)

    target_rho_now = float(observed_r[-1] / observed_r[0])
    mean_change = np.mean(np.stack(changes, axis=0), axis=0)
    # A radius is non-negative; avoid an impossible negative extrapolation.
    return np.maximum(target_rho_now + mean_change, 0.0)



def functional_support_diagnostics(
    training_items: Sequence[dict],
    observed_t_h: np.ndarray,
    observed_r_core_px: np.ndarray,
    *,
    min_distance_floor: float = 1e-4,
) -> dict:
    """Measure whether the revealed target prefix lies inside training-prefix support.

    Distances are RMS differences between log-normalized radius trajectories,
    evaluated only at revealed target times. The novelty threshold is the largest
    leave-one-training-spheroid-out nearest-neighbour distance within the current
    training cohort. A target farther from the cohort than this threshold receives
    a proportionally reduced functional contribution.

    This is an empirical OOD safeguard, not a conformal guarantee.
    """
    items = list(training_items)
    if len(items) < 3:
        raise ValueError("at least three training spheroids are required for support diagnostics")
    observed_t = np.asarray(observed_t_h, dtype=float)
    observed_r = np.asarray(observed_r_core_px, dtype=float)
    if (
        observed_t.ndim != 1
        or observed_r.shape != observed_t.shape
        or observed_t.size < 2
        or not np.all(np.isfinite(observed_t))
        or not np.all(np.isfinite(observed_r))
        or np.any(observed_r <= 0)
        or np.any(np.diff(observed_t) <= 0)
    ):
        raise ValueError("support diagnostics require a valid revealed target prefix")
    if not np.isfinite(min_distance_floor) or min_distance_floor <= 0:
        raise ValueError("min_distance_floor must be finite and positive")

    target_shape = np.log(observed_r / observed_r[0])
    training_shapes = []
    for index, item in enumerate(items):
        train_t, train_r = _validated_series(item, name=f"training_items[{index}]")
        if observed_t[0] < train_t[0] or observed_t[-1] > train_t[-1]:
            raise ValueError("training trajectories must cover the revealed target prefix")
        interpolated = np.interp(observed_t, train_t, train_r)
        training_shapes.append(np.log(interpolated / float(train_r[0])))
    training_shapes = np.stack(training_shapes, axis=0)

    target_distances = np.sqrt(
        np.mean(np.square(training_shapes - target_shape[None, :]), axis=1)
    )
    pairwise = np.sqrt(
        np.mean(
            np.square(
                training_shapes[:, None, :] - training_shapes[None, :, :]
            ),
            axis=2,
        )
    )
    np.fill_diagonal(pairwise, np.inf)
    training_loo_nearest = np.min(pairwise, axis=1)

    nearest_distance = float(np.min(target_distances))
    threshold = float(max(np.max(training_loo_nearest), min_distance_floor))
    reliability = float(min(1.0, threshold / max(nearest_distance, min_distance_floor)))
    return {
        "nearest_prefix_distance": nearest_distance,
        "training_loo_distance_threshold": threshold,
        "functional_reliability": reliability,
        "functional_support_ratio": float(nearest_distance / threshold),
        "n_training_spheroids": len(items),
    }


def functional_scenario_envelope(
    training_items: Sequence[dict],
    observed_t_h: np.ndarray,
    observed_r_core_px: np.ndarray,
    future_t_h: np.ndarray,
    baseline_prediction: np.ndarray,
) -> dict:
    """Return a training-member/model-disagreement envelope, not a calibrated interval.

    Each same-condition training spheroid supplies one normalized future-change
    scenario, re-anchored at the target's latest revealed normalized radius. The
    pre-registered decelerating baseline is added as an explicit competing model
    scenario. The returned lower/upper curves are the pointwise min/max across
    these scenarios. They describe model and cohort disagreement only; they do
    not provide a finite-sample coverage guarantee or bound unseen future regimes.
    """
    items = list(training_items)
    if len(items) < 2:
        raise ValueError("at least two same-condition training spheroids are required")

    observed_t = np.asarray(observed_t_h, dtype=float)
    observed_r = np.asarray(observed_r_core_px, dtype=float)
    future_t = np.asarray(future_t_h, dtype=float)
    baseline = np.asarray(baseline_prediction, dtype=float)
    if (
        observed_t.ndim != 1
        or observed_r.shape != observed_t.shape
        or observed_t.size < 1
        or not np.all(np.isfinite(observed_t))
        or not np.all(np.isfinite(observed_r))
        or np.any(observed_r <= 0)
        or np.any(np.diff(observed_t) <= 0)
    ):
        raise ValueError("observed target prefix must contain matching finite positive radii")
    if (
        future_t.ndim != 1
        or not np.all(np.isfinite(future_t))
        or np.any(np.diff(future_t) <= 0)
        or (future_t.size and np.any(future_t <= observed_t[-1]))
    ):
        raise ValueError("future_t_h must be finite, increasing, and after the last observed time")
    if baseline.shape != future_t.shape or not np.all(np.isfinite(baseline)):
        raise ValueError("baseline_prediction must be finite and match future_t_h")

    target_rho_now = float(observed_r[-1] / observed_r[0])
    member_predictions = []
    origin_t = float(observed_t[-1])
    for index, item in enumerate(items):
        train_t, train_r = _validated_series(item, name=f"training_items[{index}]")
        if (
            origin_t < train_t[0]
            or np.any(future_t < train_t[0])
            or np.any(future_t > train_t[-1])
        ):
            raise ValueError(
                "training trajectories must cover the target origin "
                "and forecast times"
            )
        train_rho = train_r / float(train_r[0])
        at_origin = float(np.interp(origin_t, train_t, train_rho))
        at_future = np.interp(future_t, train_t, train_rho)
        member_predictions.append(target_rho_now + at_future - at_origin)

    members = np.stack(member_predictions, axis=0)
    functional_mean = np.mean(members, axis=0)
    # Include the baseline as a competing forecast scenario. This is intentionally
    # called an envelope rather than an interval: the sample is too small to
    # support calibrated predictive-coverage claims.
    lower = np.minimum(np.min(members, axis=0), baseline)
    upper = np.maximum(np.max(members, axis=0), baseline)
    disagreement = np.abs(functional_mean - baseline)
    return {
        "scenario_lower": lower,
        "scenario_upper": upper,
        "member_predictions": members,
        "functional_mean": functional_mean,
        "baseline_prediction": baseline,
        "absolute_model_disagreement": disagreement,
        "maximum_model_disagreement": float(np.max(disagreement)) if disagreement.size else 0.0,
        "mean_model_disagreement": float(np.mean(disagreement)) if disagreement.size else 0.0,
        "n_training_spheroids": len(items),
        "interpretation": "training_member_and_model_disagreement_envelope_not_calibrated",
    }

def _score_validation_spheroid(
    validation_item: dict,
    training_items: Sequence[dict],
    origins: Sequence[int],
    functional_weight: float,
) -> float:
    """Score one inner validation spheroid using only its revealed prefixes."""
    from .spheroid_twin import anchored_forecast, fit_curve

    t, radius = _validated_series(validation_item, name="validation_item")
    fit_values = np.stack(
        [
            fit_curve(
                np.asarray(item["r_core_px"], dtype=float),
                np.asarray(item["t_h"], dtype=float),
                model="decelerating",
            )
            for item in training_items
        ]
    )
    prior_mean = fit_values.mean(axis=0)
    r0 = float(radius[0])
    squared_errors = []

    for origin in origins:
        k = int(origin)
        if k < 0 or k >= t.size - 1:
            continue
        future_t = t[k + 1 :]
        observed_t = t[: k + 1]
        observed_r = radius[: k + 1]
        functional_prediction = functional_population_delta_forecast(
            training_items, observed_t, observed_r, future_t
        )
        decelerating_prediction = (
            anchored_forecast(
                float(radius[k]),
                float(t[k]),
                prior_mean,
                future_t,
                model="decelerating",
            )[0]
            / r0
        )
        support = functional_support_diagnostics(
            training_items, observed_t, observed_r
        )
        effective_weight = functional_weight * support["functional_reliability"]
        prediction = (
            effective_weight * functional_prediction
            + (1.0 - effective_weight) * decelerating_prediction
        )
        truth = radius[k + 1 :] / r0
        if prediction.shape != truth.shape:
            raise RuntimeError(
                "functional blend prediction and validation truth "
                "have different shapes"
            )
        squared_errors.extend(np.square(prediction - truth).tolist())

    if not squared_errors:
        raise ValueError("inner validation spheroid has no registered forecast horizon")
    return float(np.sqrt(np.mean(squared_errors)))


def select_functional_front_blend_weight(
    training_items: Sequence[dict],
    origins: Sequence[int],
    *,
    functional_weights: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict:
    """Select the functional/population blend in an inner leave-one-spheroid-out loop.

    Each validation spheroid is excluded from all parametric and functional
    population forecasts used to score it. The outer held-out target must not
    be passed to this function. Ties prefer the smaller functional contribution.
    """
    items = list(training_items)
    if len(items) < 3:
        raise ValueError(
            "nested functional selection requires at least three "
            "outer-training spheroids"
        )
    origin_indices = tuple(int(k) for k in origins)
    if not origin_indices:
        raise ValueError("at least one chronological forecast origin is required")
    weights = tuple(float(x) for x in functional_weights)
    if not weights or any(not np.isfinite(x) or x < 0.0 or x > 1.0 for x in weights):
        raise ValueError("functional weights must lie in [0, 1]")

    candidates = []
    for weight in weights:
        per_spheroid = []
        for validation_index, validation_item in enumerate(items):
            inner_training = [
                item for index, item in enumerate(items) if index != validation_index
            ]
            score = _score_validation_spheroid(
                validation_item,
                inner_training,
                origin_indices,
                weight,
            )
            per_spheroid.append(score)
        candidates.append(
            {
                "functional_weight": weight,
                "inner_cv_spheroid_mean_rmse": float(np.mean(per_spheroid)),
                "inner_cv_per_spheroid_rmse": per_spheroid,
                "n_inner_validation_spheroids": len(per_spheroid),
            }
        )

    selected = min(
        candidates,
        key=lambda item: (
            item["inner_cv_spheroid_mean_rmse"],
            item["functional_weight"],
        ),
    )
    return {
        "selected_functional_weight": selected["functional_weight"],
        "selected_inner_cv_spheroid_mean_rmse": selected["inner_cv_spheroid_mean_rmse"],
        "n_inner_validation_spheroids": selected["n_inner_validation_spheroids"],
        "candidates": candidates,
        "selection_scope": "inner_leave_one_spheroid_out_training_only",
    }
