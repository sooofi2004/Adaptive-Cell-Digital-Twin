"""Track B twin: invasion-front radius of a spheroid under a Fisher–KPP front model.

For a radially spreading Fisher–KPP population the front approaches the
constant speed c = 2 sqrt(D r). The projected effective radius is modelled as

    R(t) = R_0 + c · τ · log(1 + exp((t − t_on) / τ)),

a smooth start of front motion at the onset time t_on (τ = 1 h fixed). From R
alone only c and t_on are identifiable; D and r are not separately, and none
of the MDCK parameters is reused. Parameters are carried as φ = (log c, t_on).

The twin assimilates each revealed radius with the EnKF (parameters only,
predictions from the full curve from t = 0) and forecasts from the latest
observed radius, R̂(t) = R_obs(t_k) + c [g(t) − g(t_k)], as in Track A's
frame-insertion twin. No frame after the forecast origin is read.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .assimilation import analysis
from .twin import ReplayStream

TAU_H = 1.0


def ramp(t, t_on, tau: float = TAU_H):
    """τ log(1 + exp((t − t_on)/τ)), computed stably; broadcasts over t and t_on."""
    x = (np.asarray(t) - np.asarray(t_on)) / tau
    return tau * np.logaddexp(0.0, x)


def curve(r0: float, phi: np.ndarray, t) -> np.ndarray:
    """Model radius for parameter rows phi (..., 2) at times t: (..., len(t))."""
    phi = np.atleast_2d(phi)
    c, t_on = np.exp(phi[:, :1]), phi[:, 1:2]
    return r0 + c * (ramp(t, t_on) - ramp(0.0, t_on))


def anchored_forecast(r_now: float, t_now: float, phi: np.ndarray, t_future) -> np.ndarray:
    phi = np.atleast_2d(phi)
    c, t_on = np.exp(phi[:, :1]), phi[:, 1:2]
    return r_now + c * (ramp(t_future, t_on) - ramp(t_now, t_on))


def fit_curve(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Least-squares (log c, t_on) for one complete series (used for priors only)."""
    from scipy.optimize import least_squares

    def res(p):
        return curve(r[0], p, t)[0] - r

    c0 = max((r[-1] - r[0]) / max(t[-1], 1.0), 0.1)
    out = least_squares(res, [np.log(c0), 2.0], bounds=([-5.0, -5.0], [5.0, t[-1]]))
    return out.x


def run_replay(r: np.ndarray, t: np.ndarray, origins: Sequence[int], prior_mean: np.ndarray,
               prior_sd: np.ndarray, obs_sd: float, n_members: int = 200,
               inflation: float = 1.0, seed: int = 0) -> dict:
    """Forecasts from each origin (frame index) to the end; methods compared:

    persistence, linear (slope of the last three observations), offline
    (prior-mean parameters, anchored), twin (sequential EnKF, anchored).
    """
    rng = np.random.default_rng(seed)
    stream = ReplayStream(r[:, None])
    r0 = float(stream.reveal(0)[0])
    phi = prior_mean + prior_sd * rng.standard_normal((n_members, 2))
    traj = [{"frame": 0, "mean": phi.mean(0).tolist(), "sd": phi.std(0).tolist()}]
    out, last = {}, 0
    for k0 in sorted(origins):
        for k in range(last + 1, k0 + 1):
            y = stream.reveal(k)
            pred = curve(r0, phi, t[: k + 1])[:, -1:]
            phi = analysis(phi, pred, y, obs_sd, rng, inflation)
            phi[:, 1] = np.clip(phi[:, 1], -5.0, t[-1])
            traj.append({"frame": k, "mean": phi.mean(0).tolist(), "sd": phi.std(0).tolist()})
        last = k0
        r_now = float(stream.get(k0)[0])
        tf = t[k0 + 1:]
        hist = np.array([float(stream.get(j)[0]) for j in range(max(0, k0 - 2), k0 + 1)])
        slope = np.polyfit(t[k0 + 1 - len(hist): k0 + 1], hist, 1)[0] if len(hist) > 1 else 0.0
        ens = anchored_forecast(r_now, t[k0], phi, tf)
        truth = r[k0 + 1:]  # scoring only
        lo, hi = np.quantile(ens + rng.normal(0, obs_sd, ens.shape), [0.05, 0.95], axis=0)
        forecasts = {
            "persistence": np.full(len(tf), r_now),
            "linear": r_now + slope * (tf - t[k0]),
            "offline": anchored_forecast(r_now, t[k0], prior_mean, tf)[0],
            "twin": ens.mean(0),
        }
        out[int(k0)] = {m: (np.abs(f - truth) / r0).tolist() for m, f in forecasts.items()}
        out[int(k0)]["twin_coverage90"] = float(np.mean((truth >= lo) & (truth <= hi)))
    return {"origins": out, "params": traj}
