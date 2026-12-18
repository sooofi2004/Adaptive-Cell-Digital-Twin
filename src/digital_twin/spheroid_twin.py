"""Track B twin: invasion-front radius of a spheroid.

The observable is a radius derived from bright-field texture, not cell density.
The three front laws are compared as distinct effective models:

constant: asymptotically constant-speed Fisher-KPP front with a soft onset;
decelerating: phenomenological exponential decay of front speed;
diffusive: r -> 0 Fisher-KPP limit for effective random motility.

Only radius observations revealed up to the forecast origin are assimilated.
MDCK and glioma parameters are never reused in this track.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .assimilation import analysis
from .twin import ReplayStream

TAU_H = 1.0
MODELS = ("constant", "decelerating", "diffusive")
_BOUNDS = {
    "constant": ([-5.0, -5.0], [5.0, 30.0]),
    "decelerating": ([-5.0, np.log(0.5)], [5.0, np.log(500.0)]),
    "diffusive": ([0.0, 0.0], [np.log(1e6), np.log(2000.0)]),
}


def _model_bounds(model: str) -> tuple[np.ndarray, np.ndarray]:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    lo, hi = _BOUNDS[model]
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def ramp(t, t_on, tau: float = TAU_H):
    """Stable soft-onset function tau * log(1 + exp((t-t_on)/tau))."""
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("ramp time-scale tau must be finite and positive")
    t, t_on = np.asarray(t, dtype=float), np.asarray(t_on, dtype=float)
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(t_on)):
        raise ValueError("ramp inputs must be finite")
    return tau * np.logaddexp(0.0, (t - t_on) / tau)


def displacement(phi: np.ndarray, t, model: str = "constant") -> np.ndarray:
    """G(t; phi) for parameter rows phi (..., 2); output shape is (n_rows, n_times)."""
    lo, hi = _model_bounds(model)
    phi = np.asarray(phi, dtype=float)
    if phi.ndim == 1:
        phi = phi[None, :]
    if phi.ndim != 2 or phi.shape[1] != 2 or not np.all(np.isfinite(phi)):
        raise ValueError("phi must be a finite vector or matrix with two parameters")
    if np.any(phi < lo) or np.any(phi > hi):
        raise ValueError(f"parameters lie outside the configured bounds for {model}")
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(t < 0):
        raise ValueError("times must be a finite non-negative vector")
    p = phi
    tt = t[None, :]
    c = np.exp(p[:, :1])
    if model == "constant":
        t_on = p[:, 1:2]
        return c * (ramp(tt, t_on) - ramp(0.0, t_on))
    if model == "decelerating":
        tau = np.exp(p[:, 1:2])
        return c * tau * (1.0 - np.exp(-tt / tau))
    a = np.exp(p[:, 1:2])
    return np.sqrt(a**2 + 4.0 * c * tt) - a


def curve(r0: float, phi: np.ndarray, t, model: str = "constant") -> np.ndarray:
    if not np.isfinite(r0) or r0 < 0:
        raise ValueError("initial radius must be finite and non-negative")
    return r0 + displacement(phi, t, model)


def anchored_forecast(r_now: float, t_now: float, phi: np.ndarray, t_future,
                      model: str = "constant") -> np.ndarray:
    if not np.isfinite(r_now) or r_now < 0 or not np.isfinite(t_now) or t_now < 0:
        raise ValueError("anchor radius and time must be finite and non-negative")
    t_future = np.atleast_1d(np.asarray(t_future, dtype=float))
    if t_future.ndim != 1 or not np.all(np.isfinite(t_future)) or np.any(t_future < t_now):
        raise ValueError("future times must be finite and no earlier than the anchor time")
    return r_now + displacement(phi, t_future, model) - displacement(phi, [t_now], model)


def fit_curve(r: np.ndarray, t: np.ndarray, model: str = "constant") -> np.ndarray:
    """Least-squares parameters for one complete series (training/prior construction only)."""
    from scipy.optimize import least_squares

    lo, hi = _model_bounds(model)
    r, t = np.asarray(r, dtype=float), np.asarray(t, dtype=float)
    if r.ndim != 1 or t.shape != r.shape or r.size < 2:
        raise ValueError("radius and time must be matching vectors with at least two samples")
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(t)) or np.any(r <= 0):
        raise ValueError("radius must be positive and both series finite")
    if np.any(t < 0) or np.any(np.diff(t) <= 0):
        raise ValueError("times must be non-negative and strictly increasing")
    c0 = max((r[-1] - r[0]) / max(t[-1] - t[0], 1.0), 0.1)
    x0 = {
        "constant": [np.log(c0), 2.0],
        "decelerating": [np.log(2 * c0), np.log(10.0)],
        "diffusive": [
            np.log(max((r[-1] ** 2 - r[0] ** 2) / (4 * (t[-1] - t[0])), 1.0)),
            np.log(r[0]),
        ],
    }[model]
    x0 = np.clip(np.asarray(x0, dtype=float), lo + 1e-8, hi - 1e-8)
    t_rel = t - t[0]
    out = least_squares(lambda p: curve(r[0], p, t_rel, model)[0] - r, x0, bounds=(lo, hi))
    if not out.success or not np.all(np.isfinite(out.x)) or not np.isfinite(out.cost):
        raise RuntimeError(f"front-model fit failed: {out.message}")
    return out.x


def _sample_truncated_prior(rng, mean, sd, n_members, lo, hi):
    samples = mean + sd * rng.standard_normal((n_members, 2))
    for j in range(2):
        outside = (samples[:, j] < lo[j]) | (samples[:, j] > hi[j])
        attempts = 0
        while np.any(outside) and attempts < 1000:
            samples[outside, j] = mean[j] + sd[j] * rng.standard_normal(int(outside.sum()))
            outside = (samples[:, j] < lo[j]) | (samples[:, j] > hi[j])
            attempts += 1
        if np.any(outside):
            raise RuntimeError(f"could not sample parameter {j} from the bounded prior")
    return samples


def _reflect_bounds(values, lo, hi):
    """Reflect ensemble values into a box without creating clipping point masses."""
    width = hi - lo
    phase = np.mod(values - lo, 2.0 * width)
    return lo + np.where(phase <= width, phase, 2.0 * width - phase)


def run_replay(r: np.ndarray, t: np.ndarray, origins: Sequence[int], prior_mean: np.ndarray,
               prior_sd: np.ndarray, obs_sd: float, n_members: int = 200,
               inflation: float = 1.0, seed: int = 0, model: str = "constant") -> dict:
    """Forecast from each validated origin using only sequentially revealed radii.

    Comparators are persistence, a linear extrapolation of the last three
    observations, and an offline prior-mean front. Parameter intervals are
    truncated to the stated physical bounds.
    """
    lo, hi = _model_bounds(model)
    r, t = np.asarray(r, dtype=float), np.asarray(t, dtype=float)
    prior_mean, prior_sd = np.asarray(prior_mean, dtype=float), np.asarray(prior_sd, dtype=float)
    if r.ndim != 1 or t.shape != r.shape or r.size < 2:
        raise ValueError("radius and time must be matching vectors with at least two samples")
    if not np.all(np.isfinite(r)) or np.any(r <= 0) or not np.all(np.isfinite(t)):
        raise ValueError("radius must be positive and both series finite")
    if np.any(t < 0) or np.any(np.diff(t) <= 0):
        raise ValueError("times must be non-negative and strictly increasing")
    if prior_mean.shape != (2,) or prior_sd.shape != (2,) or not np.all(
        np.isfinite(prior_mean)
    ) or not np.all(np.isfinite(prior_sd)) or np.any(prior_sd < 0):
        raise ValueError("prior mean and SD must be finite two-vectors with non-negative SD")
    if np.any(prior_mean < lo) or np.any(prior_mean > hi):
        raise ValueError("prior mean must lie inside the configured parameter bounds")
    if not np.isfinite(obs_sd) or obs_sd <= 0:
        raise ValueError("observation SD must be finite and positive")
    if isinstance(n_members, (bool, np.bool_)) or not isinstance(n_members, (int, np.integer)) \
            or n_members < 2:
        raise ValueError("n_members must be an integer of at least two")
    if not np.isfinite(inflation) or inflation < 1:
        raise ValueError("inflation must be finite and at least one")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    origins = list(origins)
    if not origins:
        raise ValueError("at least one forecast origin is required")
    if any(
        isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
        for k in origins
    ):
        raise TypeError("forecast origins must be integer frame indices")
    origins = sorted(set(int(k) for k in origins))
    if origins[0] < 0 or origins[-1] >= r.size:
        raise IndexError("forecast origin is outside the radius series")

    rng = np.random.default_rng(seed)
    stream = ReplayStream(r[:, None])
    r0 = float(stream.reveal(0)[0])
    t_rel = t - t[0]
    phi = _sample_truncated_prior(rng, prior_mean, prior_sd, n_members, lo, hi)
    traj = [{"frame": 0, "mean": phi.mean(0).tolist(), "sd": phi.std(0).tolist()}]
    out, last = {}, 0
    for k0 in origins:
        for k in range(last + 1, k0 + 1):
            y = stream.reveal(k)
            pred = curve(r0, phi, [t_rel[k]], model)
            phi = _reflect_bounds(analysis(phi, pred, y, obs_sd, rng, inflation), lo, hi)
            traj.append({"frame": k, "mean": phi.mean(0).tolist(), "sd": phi.std(0).tolist()})
        last = k0
        r_now = float(stream.get(k0)[0])
        tf = t_rel[k0 + 1:]
        hist_start = max(0, k0 - 2)
        hist = np.array([float(stream.get(j)[0]) for j in range(hist_start, k0 + 1)])
        hist_t = t_rel[hist_start:k0 + 1]
        slope = np.polyfit(hist_t, hist, 1)[0] if len(hist) > 1 else 0.0
        ens = anchored_forecast(r_now, t_rel[k0], phi, tf, model)
        truth = r[k0 + 1:]  # used for scoring only, never for assimilation
        noisy_ensemble = ens + rng.normal(0.0, obs_sd, ens.shape)
        lo_q, hi_q = np.quantile(noisy_ensemble, [0.05, 0.95], axis=0)
        forecasts = {
            "persistence": np.full(len(tf), r_now),
            "linear": r_now + slope * (tf - t_rel[k0]),
            "offline": anchored_forecast(r_now, t_rel[k0], prior_mean, tf, model)[0],
            "twin": ens.mean(0),
        }
        out[int(k0)] = {name: (np.abs(prediction - truth) / r0).tolist()
                        for name, prediction in forecasts.items()}
        out[int(k0)].update({
            "future_hours": tf.tolist(),
            "truth_px": truth.tolist(),
            "forecast_px": {name: np.asarray(value).tolist()
                            for name, value in forecasts.items()},
            "history_hours": t[: k0 + 1].tolist(),
            "history_radius_px": r[: k0 + 1].tolist(),
            "twin_lower90_px": lo_q.tolist(),
            "twin_upper90_px": hi_q.tolist(),
        })
        out[int(k0)]["twin_coverage90"] = (
            float(np.mean((truth >= lo_q) & (truth <= hi_q))) if truth.size else float("nan")
        )
    return {"origins": out, "params": traj}
