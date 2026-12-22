"""Data preparation for the research figures, from committed tables only.

Nothing here tunes or selects a model. Forecasts of the default MV3 engine are
recomputed from the committed radius table with the same leave-one-spheroid-out rule as
the registered evaluation, and :func:`check_against_registered_errors` compares them
with the stored errors before they are drawn.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .adaptive_front import fit_adaptive_decelerating_parameters
from .spheroid_twin import anchored_forecast, fit_curve

Key = tuple[str, str]  # (condition, spheroid)
Z90 = 1.6448536269514722


def radius_series(table: pd.DataFrame, observable: str = "effective") -> dict[Key, np.ndarray]:
    """Radius (px) against frame for each spheroid, from the wide committed table."""
    columns = [c for c in table.columns if c.startswith("t") and c.endswith("h")]
    hours = [int(c[1:-1]) for c in columns]
    if hours != list(range(len(columns))):
        raise ValueError("radius columns must be consecutive hours t0h, t1h, ...")
    rows = table[table["observable"] == observable]
    if rows.duplicated(["condition", "spheroid"]).any():
        raise ValueError("duplicate spheroid rows in the radius table")
    return {
        (row["condition"], row["spheroid"]): row[columns].to_numpy(dtype=float)
        for _, row in rows.iterrows()
    }


def training_keys(keys: Sequence[Key], target: Key) -> list[Key]:
    """Same-condition spheroids other than the target."""
    out = [key for key in keys if key[0] == target[0] and key != target]
    if len(out) < 2:
        raise ValueError(f"fewer than two training spheroids for {target}")
    return out


def default_front_forecasts(
    radii: Mapping[Key, np.ndarray], keys: Sequence[Key], origins: Sequence[int]
) -> pd.DataFrame:
    """Default engine (population-mean decelerating front, anchored at the origin).

    One row per spheroid, origin and horizon. ``observed_px`` is the retrospective truth
    and is used for scoring only.
    """
    fits = {key: fit_curve(radii[key], np.arange(radii[key].size, dtype=float), "decelerating")
            for key in keys}
    rows = []
    for key in keys:
        phi = np.mean([fits[other] for other in training_keys(keys, key)], axis=0)
        radius = radii[key]
        hours = np.arange(radius.size, dtype=float)
        for origin in origins:
            future = hours[origin + 1:]
            forecast = anchored_forecast(
                radius[origin], hours[origin], phi, future, "decelerating"
            )[0]  # one parameter set
            for hour, value in zip(future, forecast, strict=True):
                rows.append((*key, origin, int(hour - origin), float(value),
                             float(radius[int(hour)]), float(radius[0])))
    return pd.DataFrame(rows, columns=["condition", "spheroid", "origin_frame", "horizon_h",
                                       "forecast_px", "observed_px", "r0_px"])


def check_against_registered_errors(
    forecasts: pd.DataFrame, registered: pd.DataFrame, *, tolerance: float = 5e-4
) -> float:
    """Largest difference from the stored normalised errors; raises above ``tolerance``.

    The radius table is rounded to 0.01 px, which limits the agreement to about 1e-4.
    """
    index = ["condition", "spheroid", "origin_frame", "horizon_h"]
    stored = registered[registered["method"] == "repo_decelerating"].set_index(index)
    ours = forecasts.set_index(index)
    if not stored.index.sort_values().equals(ours.index.sort_values()):
        raise ValueError("recomputed and registered forecasts cover different cases")
    error = (ours["forecast_px"] - ours["observed_px"]).abs() / ours["r0_px"]
    worst = float((error - stored["abs_err_rho"].reindex(ours.index)).abs().max())
    if not worst <= tolerance:
        raise ValueError(f"recomputed forecasts differ from the registered run by {worst:.2e}")
    return worst


def spheroid_rmse(rows: pd.DataFrame, by: Sequence[str] = ()) -> pd.DataFrame:
    """RMSE per spheroid and method (and ``by``), so that spheroids are the units."""
    group = [*by, "method", "condition", "spheroid"]
    out = rows.groupby(group, sort=True)["sq_err_rho"].agg(["mean", "size"]).reset_index()
    out["rmse"] = np.sqrt(out["mean"])
    return out.drop(columns="mean").rename(columns={"size": "n_forecasts"})


def bootstrap_mean_ci(
    values: Sequence[float], *, n_boot: int = 10000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile 95 % interval, resampling independent units."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < 2 or not np.all(np.isfinite(array)):
        raise ValueError("bootstrap needs at least two finite unit values")
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, array.size, size=(n_boot, array.size))].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(array.mean()), float(lower), float(upper)


def median_error_spheroids(errors: pd.DataFrame, method: str) -> list[Key]:
    """The spheroid with the median RMSE of ``method`` in each condition.

    A fixed rule, so that example panels are not picked by eye. With an even count the
    lower median is used.
    """
    chosen = []
    for condition, rows in errors[errors["method"] == method].groupby("condition", sort=True):
        ordered = rows.sort_values(["rmse", "spheroid"])
        chosen.append((condition, ordered.iloc[(len(ordered) - 1) // 2]["spheroid"]))
    return chosen


def prefix_parameters(
    radii: Mapping[Key, np.ndarray], keys: Sequence[Key], *, first_frame: int = 3
) -> pd.DataFrame:
    """Decelerating-front estimates refitted on every growing prefix.

    Uses the optional adaptive twin's estimator with a training-only prior. The radius
    table has no measurement SDs, so the estimator's assumed 2 % of R0 is used.
    """
    fits = {key: fit_curve(radii[key], np.arange(radii[key].size, dtype=float), "decelerating")
            for key in keys}
    rows = []
    for key in keys:
        training = np.stack([fits[other] for other in training_keys(keys, key)])
        prior_mean = training.mean(axis=0)
        prior_sd = np.maximum(training.std(axis=0, ddof=1), [0.20, 0.35])
        radius = radii[key]
        for frame in range(first_frame, radius.size):
            fit = fit_adaptive_decelerating_parameters(
                np.arange(frame + 1, dtype=float), radius[: frame + 1], None, prior_mean, prior_sd
            )
            log_estimate = fit.parameters
            sd = np.sqrt(np.diag(fit.covariance_log))
            for index, name in enumerate(("speed_px_per_h", "tau_h")):
                # Speed is estimated per initial radius; report it in px/h.
                shift = np.log(radius[0]) if index == 0 else 0.0
                centre = log_estimate[index] + shift
                rows.append((*key, frame, name, float(np.exp(centre)),
                             float(np.exp(centre - Z90 * sd[index])),
                             float(np.exp(centre + Z90 * sd[index])),
                             fit.data_identifiable[index], fit.parameter_status[index],
                             float(np.exp(prior_mean[index]))))
    return pd.DataFrame(rows, columns=["condition", "spheroid", "frame", "parameter", "estimate",
                                       "lower90", "upper90", "data_identifiable", "status",
                                       "prior_mean"])
