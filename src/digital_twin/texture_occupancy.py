"""Image-texture occupancy proxy and leakage-safe temporal forecasting.

The fraction is the proportion of valid image pixels classified as textured.
It is an image-derived 2-D proxy, not cell count, cell density, or a physical
volume fraction.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .data.spheroids import textured

TEXTURE_FORECAST_METHODS = ("persistence", "logit_linear", "functional_delta")
PROXY_INTERPRETATION = "2d_texture_positive_pixel_fraction_not_cell_density"


def _logit(probability: np.ndarray | float) -> np.ndarray:
    values = np.asarray(probability, dtype=float)
    clipped = np.clip(values, 1e-5, 1.0 - 1e-5)
    return np.log(clipped / (1.0 - clipped))


def _expit(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def measure_texture_occupancy(
    frames: np.ndarray,
    *,
    margin: int = 10,
    window: int = 7,
    k: float = 3.0,
    k_offsets: Sequence[float] = (-0.5, 0.0, 0.5),
) -> dict:
    """Measure per-frame texture-positive fraction and threshold sensitivity.

    The output averages occupancy fractions at registered threshold
    perturbations. Their standard deviation is a sensitivity diagnostic, not
    a statistical measurement error or confidence interval.
    """
    images = np.asarray(frames)
    if (
        images.ndim != 3
        or images.shape[0] < 1
        or min(images.shape[1:]) < 16
        or not np.issubdtype(images.dtype, np.number)
        or not np.all(np.isfinite(images))
    ):
        raise ValueError("frames must be finite grayscale images shaped (time, height, width)")
    if (
        isinstance(margin, (bool, np.bool_))
        or not isinstance(margin, (int, np.integer))
        or margin < 0
        or 2 * margin >= min(images.shape[1:])
    ):
        raise ValueError("margin must be a non-negative integer leaving a valid image interior")
    offsets = np.asarray(tuple(k_offsets), dtype=float)
    if offsets.ndim != 1 or offsets.size < 1 or not np.all(np.isfinite(offsets)):
        raise ValueError("k_offsets must be a non-empty finite sequence")
    if not np.isfinite(k) or k < 0 or np.any(k + offsets < 0):
        raise ValueError("all texture threshold multipliers must be finite and non-negative")

    valid = np.ones(images.shape[1:], dtype=bool)
    if margin:
        valid[:margin, :] = False
        valid[-margin:, :] = False
        valid[:, :margin] = False
        valid[:, -margin:] = False
    denominator = int(valid.sum())
    values = np.empty((offsets.size, images.shape[0]), dtype=float)
    for row, offset in enumerate(offsets):
        threshold = float(k + offset)
        for frame_index, frame in enumerate(images):
            mask = textured(frame, window=window, k=threshold)
            values[row, frame_index] = float(np.count_nonzero(mask & valid) / denominator)

    mean = values.mean(axis=0)
    sensitivity = (
        values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.zeros(images.shape[0])
    )
    return {
        "fraction": mean,
        "threshold_sensitivity_sd": sensitivity,
        "per_threshold_fraction": values,
        "threshold_multipliers": (k + offsets).tolist(),
        "valid_pixel_count": denominator,
        "interpretation": PROXY_INTERPRETATION,
    }


def _validated_series(item: dict, *, name: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        times = np.asarray(item["t_h"], dtype=float)
        occupancy = np.asarray(item["texture_occupancy"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain t_h and texture_occupancy arrays") from exc
    if (
        times.ndim != 1
        or occupancy.shape != times.shape
        or times.size < 2
        or not np.all(np.isfinite(times))
        or not np.all(np.isfinite(occupancy))
        or np.any(np.diff(times) <= 0)
        or np.any((occupancy < 0.0) | (occupancy > 1.0))
    ):
        raise ValueError(f"{name} must contain matching finite times and occupancy in [0, 1]")
    return times, occupancy


def forecast_texture_occupancy(
    training_items: Sequence[dict],
    observed_t_h: np.ndarray,
    observed_occupancy: np.ndarray,
    future_t_h: np.ndarray,
    *,
    method: str,
) -> np.ndarray:
    """Forecast texture occupancy using only the supplied target prefix.

    The functional method transfers same-condition changes in logit occupancy
    and anchors them at the target's latest revealed observation.
    """
    observed_t = np.asarray(observed_t_h, dtype=float)
    observed = np.asarray(observed_occupancy, dtype=float)
    future_t = np.asarray(future_t_h, dtype=float)
    if (
        observed_t.ndim != 1
        or observed.shape != observed_t.shape
        or observed_t.size < 1
        or not np.all(np.isfinite(observed_t))
        or not np.all(np.isfinite(observed))
        or np.any((observed < 0.0) | (observed > 1.0))
        or np.any(np.diff(observed_t) <= 0)
    ):
        raise ValueError(
            "observed prefix must contain matching finite times and occupancy in [0, 1]"
        )
    if (
        future_t.ndim != 1
        or not np.all(np.isfinite(future_t))
        or np.any(np.diff(future_t) <= 0)
        or (future_t.size and np.any(future_t <= observed_t[-1]))
    ):
        raise ValueError("future_t_h must be finite, increasing, and after the observed prefix")
    if method not in TEXTURE_FORECAST_METHODS:
        raise ValueError(f"unknown texture forecast method {method!r}")
    if future_t.size == 0:
        return np.empty(0, dtype=float)

    if method == "persistence":
        return np.full(future_t.shape, float(observed[-1]), dtype=float)

    target_logit = _logit(observed)
    if method == "logit_linear":
        if observed_t.size < 2:
            raise ValueError("logit_linear forecasting requires at least two revealed observations")
        slope, intercept = np.polyfit(observed_t - observed_t[0], target_logit, deg=1)
        return _expit(intercept + slope * (future_t - observed_t[0]))

    items = list(training_items)
    if len(items) < 2:
        raise ValueError("functional_delta requires at least two same-condition training spheroids")
    origin_t = float(observed_t[-1])
    changes = []
    for index, item in enumerate(items):
        train_t, train_p = _validated_series(item, name=f"training_items[{index}]")
        if origin_t < train_t[0] or np.any(future_t < train_t[0]) or np.any(future_t > train_t[-1]):
            raise ValueError(
                "training trajectories must cover the target origin and forecast times"
            )
        train_logit = _logit(train_p)
        at_origin = float(np.interp(origin_t, train_t, train_logit))
        at_future = np.interp(future_t, train_t, train_logit)
        changes.append(at_future - at_origin)
    mean_change = np.mean(np.stack(changes, axis=0), axis=0)
    return _expit(float(target_logit[-1]) + mean_change)


def select_texture_forecast_method(
    training_items: Sequence[dict],
    origins: Sequence[int],
    *,
    methods: Sequence[str] = TEXTURE_FORECAST_METHODS,
) -> dict:
    """Select a forecast family by inner leave-one-spheroid-out validation."""
    items = list(training_items)
    if len(items) < 3:
        raise ValueError("nested texture forecast selection requires at least three spheroids")
    origin_indices = tuple(int(value) for value in origins)
    if not origin_indices:
        raise ValueError("at least one chronological forecast origin is required")
    selected_methods = tuple(methods)
    if not selected_methods or len(set(selected_methods)) != len(selected_methods):
        raise ValueError("methods must be a non-empty sequence without duplicates")
    unknown = set(selected_methods) - set(TEXTURE_FORECAST_METHODS)
    if unknown:
        raise ValueError(f"unknown texture forecast methods: {sorted(unknown)}")
    conditions = {item.get("condition") for item in items if item.get("condition") is not None}
    if len(conditions) > 1:
        raise ValueError("training items must come from one experimental condition")

    candidates = []
    for method in selected_methods:
        per_spheroid_rmse = []
        for validation_index, validation_item in enumerate(items):
            validation_t, validation_p = _validated_series(
                validation_item, name=f"validation_items[{validation_index}]"
            )
            inner_training = [
                item for index, item in enumerate(items) if index != validation_index
            ]
            squared_errors = []
            for origin in origin_indices:
                if origin < 1 or origin >= validation_t.size - 1:
                    continue
                prediction = forecast_texture_occupancy(
                    inner_training,
                    validation_t[: origin + 1],
                    validation_p[: origin + 1],
                    validation_t[origin + 1 :],
                    method=method,
                )
                squared_errors.extend(np.square(prediction - validation_p[origin + 1 :]).tolist())
            if not squared_errors:
                raise ValueError("validation series have no future frames at registered origins")
            per_spheroid_rmse.append(float(np.sqrt(np.mean(squared_errors))))
        candidates.append(
            {
                "method": method,
                "inner_cv_spheroid_mean_rmse": float(np.mean(per_spheroid_rmse)),
                "per_spheroid_rmse": per_spheroid_rmse,
                "n_inner_validation_spheroids": len(per_spheroid_rmse),
            }
        )

    preference = {name: index for index, name in enumerate(TEXTURE_FORECAST_METHODS)}
    best = min(
        candidates,
        key=lambda item: (
            item["inner_cv_spheroid_mean_rmse"],
            preference[item["method"]],
        ),
    )
    return {
        "selected_method": best["method"],
        "selected_inner_cv_spheroid_mean_rmse": best["inner_cv_spheroid_mean_rmse"],
        "n_inner_validation_spheroids": best["n_inner_validation_spheroids"],
        "candidates": candidates,
        "selection_scope": "inner_leave_one_spheroid_out_training_only",
        "interpretation": PROXY_INTERPRETATION,
    }
