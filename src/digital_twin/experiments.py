"""Evaluation protocols for one held-out experiment.

Every protocol reads frames through a ``ReplayStream``: a forecast issued at
origin k0 only uses frames ≤ k0, and the truth for frames > k0 is read from
the raw array only for scoring, after the forecast has been made.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from . import metrics
from .twin import DigitalTwin, Propagator, ReplayStream


def score_point(pred: np.ndarray, truth: np.ndarray, dx: float, front_threshold: float) -> dict:
    """Per-horizon RMSE, MAE, relative L2 and front distance of a point forecast (H, ny, nx).

    Every pixel of the field of view is scored; the front distance is in the unit of dx.
    """
    out = {"rmse": [], "mae": [], "rel_l2": [], "front_um": []}
    for h in range(truth.shape[0]):
        out["rmse"].append(metrics.rmse(pred[h], truth[h]))
        out["mae"].append(metrics.mae(pred[h], truth[h]))
        out["rel_l2"].append(metrics.rel_l2(pred[h], truth[h]))
        out["front_um"].append(metrics.front_distance(pred[h], truth[h], front_threshold, dx))
    return out


def score_forecast(ensemble: np.ndarray, truth: np.ndarray, obs_sd: float, dx: float,
                   front_threshold: float, rng: np.random.Generator) -> dict:
    """Per-horizon scores of the ensemble mean, plus 90 % interval coverage for ensembles.

    ensemble (N, H, ny, nx), or (1, H, ...) for point forecasts.
    """
    out = score_point(ensemble.mean(0), truth, dx, front_threshold)
    out["coverage90"], out["width90"] = [], []
    for h in range(truth.shape[0]):
        if ensemble.shape[0] > 1:
            cov, wid = metrics.interval_coverage(ensemble[:, h], truth[h], 0.9, obs_sd, rng)
            out["coverage90"].append(cov)
            out["width90"].append(wid)
    return out


def run_replay(frames: np.ndarray, origins: Sequence[int], *, twin: DigitalTwin | None = None,
               point_forecast: Propagator | None = None, prior_mean: np.ndarray | None = None,
               assim_every: int = 1, obs_sd: float, dx: float, front_threshold: float,
               seed: int = 0) -> dict:
    """Chronological replay with forecasts from each origin to the last frame.

    With ``twin``: assimilate every ``assim_every``-th frame up to each origin and
    forecast the ensemble. With ``point_forecast`` (and ``prior_mean``): forecast
    deterministically from the last revealed frame with fixed parameters.
    With neither: persistence of the last revealed frame.
    """
    rng = np.random.default_rng(seed)
    stream = ReplayStream(frames)
    n_t = stream.n_frames
    results, params, timing = {}, [], {"forecast_s": [], "analysis_s": []}
    first = stream.reveal(0)
    if twin is not None:
        twin.initialize(first, 0)
        params.append(_param_summary(twin, 0))
    last_obs = 0
    for k0 in sorted(origins):
        for k in range(last_obs + 1, k0 + 1):
            if k % assim_every:
                continue
            frame = stream.reveal(k)
            if twin is not None:
                t0 = time.perf_counter()
                twin.advance_to(k)
                t1 = time.perf_counter()
                twin.assimilate(frame)
                timing["forecast_s"].append(t1 - t0)
                timing["analysis_s"].append(time.perf_counter() - t1)
                params.append(_param_summary(twin, k))
            last_obs = k
        horizon = n_t - 1 - k0
        if twin is not None:
            # if k0 is not an observation time, forecast from the last analysis and drop the gap
            ens = twin.forecast_fields(horizon + (k0 - twin.time))[:, k0 - twin.time:]
        else:
            current = stream.get(last_obs)
            lead = n_t - 1 - last_obs
            if point_forecast is not None:
                ens = point_forecast(current[None], prior_mean[None], lead)[:, k0 - last_obs:]
            else:
                ens = np.broadcast_to(current, (1, horizon, *current.shape))
        truth = frames[k0 + 1:]  # scoring only, after the forecast exists
        results[int(k0)] = score_forecast(ens, truth, obs_sd, dx, front_threshold, rng)
    return {"origins": results, "params": params,
            "timing": {k: float(np.mean(v)) if v else None for k, v in timing.items()}}


def _param_summary(twin: DigitalTwin, k: int) -> dict:
    phi = twin.phis()
    return {"frame": int(k), "mean_log": phi.mean(0).tolist(), "sd_log": phi.std(0).tolist(),
            "mean_physical": np.exp(phi).mean(0).tolist()}


def schedule_uniform(budget: int, last: int) -> list[int]:
    return sorted({int(round(x)) for x in np.linspace(last / budget, last, budget)})


def schedule_random(budget: int, last: int, seed: int) -> list[int]:
    """B − 1 random frames before ``last``, plus ``last``."""
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.arange(1, last), budget - 1, replace=False).tolist() + [last])


def run_schedule(frames: np.ndarray, twin: DigitalTwin, strategy: str, budget: int,
                 obs_until: int, *, obs_sd: float, dx: float, front_threshold: float,
                 seed: int = 0) -> dict:
    """Assimilate ``budget`` frames in 1..obs_until, then forecast the remaining frames.

    Every schedule spends one of its frames on ``obs_until`` itself, so all
    forecasts start from equally recent data and the strategies differ only in
    where the other B − 1 frames go. Strategies: "uniform", "random" (fixed in
    advance), "uncertainty" and "identifiability" (chosen online from the
    forecast ensemble). The adaptive ones pick the next frame maximising expected
    log-det covariance reduction per frame waited (full state, or parameters),
    among frames up to a maximum gap of twice the even spacing that keeps the
    rest of the budget spendable. This is retrospective simulated sensing on
    recorded data, not live acquisition.
    """
    if budget < 1 or budget > obs_until:
        raise ValueError(f"budget must be in 1..{obs_until}")
    rng = np.random.default_rng(seed)
    stream = ReplayStream(frames)
    twin.initialize(stream.reveal(0), 0)
    if strategy == "uniform":
        plan = schedule_uniform(budget, obs_until)
    elif strategy == "random":
        plan = schedule_random(budget, obs_until, seed)
    elif strategy in ("uncertainty", "identifiability"):
        plan = None
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    chosen: list[int] = []
    while len(chosen) < budget:
        now = twin.time
        if plan is not None:
            k = plan[len(chosen)]
        elif len(chosen) == budget - 1:
            k = obs_until
        else:
            left = budget - 1 - len(chosen)  # adaptive frames still to place before obs_until
            remaining = obs_until - 1 - now
            g_max = max(1, min(remaining - (left - 1), int(np.ceil(2 * remaining / left))))
            kind = "params" if strategy == "identifiability" else "state"
            gains = twin.expected_gain(g_max, kind)
            k = now + 1 + int(np.argmax(gains / np.arange(1, g_max + 1)))
        twin.advance_to(k)
        twin.assimilate(stream.reveal(k))
        chosen.append(k)
    ens = twin.forecast_fields(frames.shape[0] - 1 - obs_until)
    scores = score_forecast(ens, frames[obs_until + 1:], obs_sd, dx, front_threshold, rng)
    return {"schedule": chosen, "scores": scores, "final_param": _param_summary(twin, twin.time)}
