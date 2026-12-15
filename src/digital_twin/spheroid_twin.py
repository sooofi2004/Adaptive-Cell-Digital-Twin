"""Track B twin: invasion-front radius of a spheroid.

Two front models, written as a displacement G(t; φ) so that R(t) = R_0 + G(t):

``constant``: Fisher–KPP fronts approach the constant speed c = 2 sqrt(D r);
    G = c [g(t) − g(0)] with g(t) = τ log(1 + exp((t − t_on)/τ)), τ = 1 h,
    φ = (log c, t_on). From R alone only c and t_on are identifiable, not D, r.
``decelerating``: front speed decays as c exp(−t/τ_d), G = c τ_d (1 − e^{−t/τ_d}),
    φ = (log c, log τ_d). Phenomenological: it describes slowing invasion (as
    observed) without a mechanism; τ_d → ∞ recovers a constant speed from t = 0.
``diffusive``: the r → 0 limit of Fisher–KPP over the imaging window, i.e.
    spreading by random motility without net proliferation. The projected
    spread grows as G = sqrt(a² + 4 D t) − a, with D the effective motility
    (px² h⁻¹) and a the initial spread scale (px); φ = (log D, log a).
    Mechanistic and decelerating (G ∝ sqrt(t) at late times).

The twin assimilates each revealed radius with the EnKF (parameters only;
predictions from the full curve) and forecasts from the latest observed
radius, R̂(t) = R_obs(t_k) + G(t) − G(t_k). No frame after the origin is read.
MDCK parameters are never reused.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .assimilation import analysis
from .twin import ReplayStream

TAU_H = 1.0
MODELS = ("constant", "decelerating", "diffusive")
_BOUNDS = {"constant": ([-5.0, -5.0], [5.0, 30.0]),
           "decelerating": ([-5.0, np.log(0.5)], [5.0, np.log(500.0)]),
           "diffusive": ([0.0, 0.0], [np.log(1e6), np.log(2000.0)])}


def ramp(t, t_on, tau: float = TAU_H):
    """τ log(1 + exp((t − t_on)/τ)), computed stably; broadcasts over t and t_on."""
    x = (np.asarray(t) - np.asarray(t_on)) / tau
    return tau * np.logaddexp(0.0, x)


def displacement(phi: np.ndarray, t, model: str = "constant") -> np.ndarray:
    """G(t; φ) for parameter rows φ (..., 2): returns (n_rows, len(t))."""
    phi = np.atleast_2d(phi)
    t = np.atleast_1d(np.asarray(t, dtype=float))[None, :]
    c = np.exp(phi[:, :1])
    if model == "constant":
        t_on = phi[:, 1:2]
        return c * (ramp(t, t_on) - ramp(0.0, t_on))
    if model == "decelerating":
        tau = np.exp(phi[:, 1:2])
        return c * tau * (1.0 - np.exp(-t / tau))
    if model == "diffusive":
        a = np.exp(phi[:, 1:2])
        return np.sqrt(a**2 + 4.0 * c * t) - a  # here c holds D
    raise ValueError(f"unknown model {model!r}")


def curve(r0: float, phi: np.ndarray, t, model: str = "constant") -> np.ndarray:
    return r0 + displacement(phi, t, model)


def anchored_forecast(r_now: float, t_now: float, phi: np.ndarray, t_future,
                      model: str = "constant") -> np.ndarray:
    return r_now + displacement(phi, t_future, model) - displacement(phi, [t_now], model)


def fit_curve(r: np.ndarray, t: np.ndarray, model: str = "constant") -> np.ndarray:
    """Least-squares φ for one complete series (used for priors only)."""
    from scipy.optimize import least_squares

    lo, hi = _BOUNDS[model]
    c0 = max((r[-1] - r[0]) / max(t[-1], 1.0), 0.1)
    x0 = {"constant": [np.log(c0), 2.0], "decelerating": [np.log(2 * c0), np.log(10.0)],
          "diffusive": [np.log(max((r[-1] ** 2 - r[0] ** 2) / (4 * t[-1]), 1.0)),
                        np.log(r[0])]}[model]
    out = least_squares(lambda p: curve(r[0], p, t, model)[0] - r, x0, bounds=(lo, hi))
    return out.x


def run_replay(r: np.ndarray, t: np.ndarray, origins: Sequence[int], prior_mean: np.ndarray,
               prior_sd: np.ndarray, obs_sd: float, n_members: int = 200,
               inflation: float = 1.0, seed: int = 0, model: str = "constant") -> dict:
    """Forecasts from each origin (frame index) to the end; methods compared:

    persistence, linear (slope of the last three observations), offline
    (prior-mean parameters, anchored), twin (sequential EnKF, anchored).
    """
    rng = np.random.default_rng(seed)
    lo, hi = (np.asarray(b) for b in _BOUNDS[model])
    stream = ReplayStream(r[:, None])
    r0 = float(stream.reveal(0)[0])
    phi = prior_mean + prior_sd * rng.standard_normal((n_members, 2))
    traj = [{"frame": 0, "mean": phi.mean(0).tolist(), "sd": phi.std(0).tolist()}]
    out, last = {}, 0
    for k0 in sorted(origins):
        for k in range(last + 1, k0 + 1):
            y = stream.reveal(k)
            pred = curve(r0, phi, [t[k]], model)
            phi = np.clip(analysis(phi, pred, y, obs_sd, rng, inflation), lo, hi)
            traj.append({"frame": k, "mean": phi.mean(0).tolist(), "sd": phi.std(0).tolist()})
        last = k0
        r_now = float(stream.get(k0)[0])
        tf = t[k0 + 1:]
        hist = np.array([float(stream.get(j)[0]) for j in range(max(0, k0 - 2), k0 + 1)])
        slope = np.polyfit(t[k0 + 1 - len(hist): k0 + 1], hist, 1)[0] if len(hist) > 1 else 0.0
        ens = anchored_forecast(r_now, t[k0], phi, tf, model)
        truth = r[k0 + 1:]  # scoring only
        lo_q, hi_q = np.quantile(ens + rng.normal(0, obs_sd, ens.shape), [0.05, 0.95], axis=0)
        forecasts = {
            "persistence": np.full(len(tf), r_now),
            "linear": r_now + slope * (tf - t[k0]),
            "offline": anchored_forecast(r_now, t[k0], prior_mean, tf, model)[0],
            "twin": ens.mean(0),
        }
        out[int(k0)] = {m: (np.abs(f - truth) / r0).tolist() for m, f in forecasts.items()}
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
        out[int(k0)]["twin_coverage90"] = float(np.mean((truth >= lo_q) & (truth <= hi_q)))
    return {"origins": out, "params": traj}
