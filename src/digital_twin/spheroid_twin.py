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
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .assimilation import analysis
from .spheroid_parameters import ConditionResponseModel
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


def anchored_forecast(
    r_now: float, t_now: float, phi: np.ndarray, t_future, model: str = "constant"
) -> np.ndarray:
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


def run_replay(
    r: np.ndarray,
    t: np.ndarray,
    origins: Sequence[int],
    prior_mean: np.ndarray,
    prior_sd: np.ndarray,
    obs_sd: float,
    n_members: int = 200,
    inflation: float = 1.0,
    seed: int = 0,
    model: str = "constant",
) -> dict:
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
    if (
        prior_mean.shape != (2,)
        or prior_sd.shape != (2,)
        or not np.all(np.isfinite(prior_mean))
        or not np.all(np.isfinite(prior_sd))
        or np.any(prior_sd < 0)
    ):
        raise ValueError("prior mean and SD must be finite two-vectors with non-negative SD")
    if np.any(prior_mean < lo) or np.any(prior_mean > hi):
        raise ValueError("prior mean must lie inside the configured parameter bounds")
    if not np.isfinite(obs_sd) or obs_sd <= 0:
        raise ValueError("observation SD must be finite and positive")
    if (
        isinstance(n_members, (bool, np.bool_))
        or not isinstance(n_members, (int, np.integer))
        or n_members < 2
    ):
        raise ValueError("n_members must be an integer of at least two")
    if not np.isfinite(inflation) or inflation < 1:
        raise ValueError("inflation must be finite and at least one")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    origins = list(origins)
    if not origins:
        raise ValueError("at least one forecast origin is required")
    if any(
        isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) for k in origins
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
        tf = t_rel[k0 + 1 :]
        hist_start = max(0, k0 - 2)
        hist = np.array([float(stream.get(j)[0]) for j in range(hist_start, k0 + 1)])
        hist_t = t_rel[hist_start : k0 + 1]
        slope = np.polyfit(hist_t, hist, 1)[0] if len(hist) > 1 else 0.0
        ens = anchored_forecast(r_now, t_rel[k0], phi, tf, model)
        truth = r[k0 + 1 :]  # used for scoring only, never for assimilation
        noisy_ensemble = ens + rng.normal(0.0, obs_sd, ens.shape)
        lo_q, hi_q = np.quantile(noisy_ensemble, [0.05, 0.95], axis=0)
        forecasts = {
            "persistence": np.full(len(tf), r_now),
            "linear": r_now + slope * (tf - t_rel[k0]),
            "offline": anchored_forecast(r_now, t_rel[k0], prior_mean, tf, model)[0],
            "twin": ens.mean(0),
        }
        out[int(k0)] = {
            name: (np.abs(prediction - truth) / r0).tolist()
            for name, prediction in forecasts.items()
        }
        out[int(k0)].update(
            {
                "future_hours": tf.tolist(),
                "truth_px": truth.tolist(),
                "forecast_px": {
                    name: np.asarray(value).tolist() for name, value in forecasts.items()
                },
                "history_hours": t[: k0 + 1].tolist(),
                "history_radius_px": r[: k0 + 1].tolist(),
                "twin_lower90_px": lo_q.tolist(),
                "twin_upper90_px": hi_q.tolist(),
            }
        )
        out[int(k0)]["twin_coverage90"] = (
            float(np.mean((truth >= lo_q) & (truth <= hi_q))) if truth.size else float("nan")
        )
    return {"origins": out, "params": traj}


# ---------------------------------------------------------------------------
# Phase 11: Cancer Spheroid Invasion Digital Twin (onset-linear / decelerating)
# ---------------------------------------------------------------------------

ONSET_LINEAR_BOUNDS = (np.array([-8.0, 0.0]), np.array([1.0, 48.0]))
ONSET_DECEL_BOUNDS = (
    np.array([-8.0, 0.0, np.log(1.0)]),
    np.array([1.0, 48.0, np.log(200.0)]),
)


def onset_linear_rho(t: np.ndarray, log_v0: float, t0_h: float) -> np.ndarray:
    """Normalized radius rho(t) = 1 + v0 * max(t - t0, 0)."""
    tt = np.asarray(t, dtype=float)
    return 1.0 + np.exp(log_v0) * np.maximum(tt - t0_h, 0.0)


def onset_decelerating_rho(
    t: np.ndarray, log_v0: float, t0_h: float, log_tau_dec: float
) -> np.ndarray:
    """Normalized radius rho(t) = 1 + v0 * tau * (1 - exp(-max(t - t0, 0) / tau))."""
    tt = np.asarray(t, dtype=float)
    v0 = np.exp(log_v0)
    tau = np.exp(log_tau_dec)
    dt = np.maximum(tt - t0_h, 0.0)
    return 1.0 + v0 * tau * (-np.expm1(-dt / tau))


def compute_t10_h(
    log_v0: float,
    t0_h: float,
    log_tau_dec: float | None = None,
    horizon_h: float = 25.0,
) -> tuple[float | None, bool, str]:
    """Operational invasion-onset time t10_h where fitted rho_core(t) reaches 1.10."""
    v0 = float(np.exp(log_v0))
    if v0 <= 1e-8:
        return None, True, f"t10_h > {horizon_h:.1f}h (negligible expansion rate)"
    if log_tau_dec is None:
        t10 = float(t0_h + 0.10 / v0)
    else:
        tau = float(np.exp(log_tau_dec))
        if v0 * tau <= 0.10:
            return None, True, "t10_h censored (asymptote 1 + v0*tau <= 1.10)"
        t10 = float(t0_h - tau * np.log1p(-0.10 / (v0 * tau)))
    if not np.isfinite(t10) or t10 > horizon_h:
        return None, True, f"t10_h > {horizon_h:.1f}h (right-censored)"
    return max(0.0, t10), False, "detected_within_horizon"


@dataclass(frozen=True)
class OnsetFitResult:
    """Bounded MAP/least-squares fit with identifiability and Fisher diagnostics."""

    selected_model: str  # "onset_linear" or "onset_decelerating"
    params: np.ndarray  # (2,) or (3,)
    cov: np.ndarray  # (d, d)
    corr: np.ndarray  # (d, d)
    sd: np.ndarray  # (d,)
    log_v0: float
    t0_h: float
    log_tau_dec: float | None
    t10_h: float | None
    t10_censored: bool
    t10_status: str
    v0_identifiable: bool
    tau_identifiable: bool
    at_bound: bool
    condition_number: float
    bic_linear: float
    bic_decelerating: float
    converged: bool
    prior_supported_tau: bool = False
    data_sd: np.ndarray | None = None


def _safe_cov_and_corr(info: np.ndarray, reg: float = 1e-6) -> tuple[np.ndarray, np.ndarray, float]:
    eigvals = np.linalg.eigvalsh(info)
    cond = float(np.max(eigvals) / max(np.min(eigvals), 1e-12))
    cov = np.linalg.pinv(info + reg * np.eye(info.shape[0]))
    cov = 0.5 * (cov + cov.T)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(sd, sd)
    corr = np.clip(corr, -1.0, 1.0)
    return cov, corr, cond


def fit_onset_model(
    t: np.ndarray,
    rho: np.ndarray,
    sigma_rho: np.ndarray | None = None,
    *,
    prior_mean: np.ndarray | None = None,
    prior_sd: np.ndarray | None = None,
    tau_prior_mean: float | None = None,
    tau_prior_sd: float = 1.5,
    prefer_decel_prior: bool = False,
    horizon_h: float | None = None,
    allow_deceleration: bool = True,
    min_bic_improvement: float = 2.0,
    max_log_tau_sd: float = 1.2,
    max_log_v0_sd: float = 1.5,
    min_active_window_h: float = 2.0,
) -> OnsetFitResult:
    """Fit onset-linear and onset-decelerating models with multi-start & identifiability."""
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(rho, dtype=float)
    if tt.ndim != 1 or yy.shape != tt.shape or tt.size < 2:
        raise ValueError("t and rho must be matching 1-D arrays of length >= 2")
    sig = (
        np.full_like(yy, 0.03, dtype=float)
        if sigma_rho is None
        else np.maximum(np.asarray(sigma_rho, dtype=float), 1e-4)
    )
    t_max = float(tt[-1])
    h_ref = float(t_max if horizon_h is None else horizon_h)

    lo_lin = ONSET_LINEAR_BOUNDS[0].copy()
    hi_lin = np.array([ONSET_LINEAR_BOUNDS[1][0], max(t_max + 5.0, 2.0)], dtype=float)

    p_mean = (
        np.array([-3.5, min(3.0, 0.25 * t_max)], dtype=float)
        if prior_mean is None
        else np.asarray(prior_mean, dtype=float)
    )
    p_sd = (
        np.array([2.5, 10.0], dtype=float)
        if prior_sd is None
        else np.maximum(np.asarray(prior_sd, dtype=float), 1e-3)
    )

    def _res_lin(p: np.ndarray) -> np.ndarray:
        data_r = (onset_linear_rho(tt, p[0], p[1]) - yy) / sig
        prior_r = (p - p_mean) / p_sd
        return np.concatenate([data_r, prior_r])

    slope_guess = max((yy[-1] - 1.0) / max(t_max - tt[0], 1.0), 1e-3)
    starts_lin = [
        np.clip([np.log(slope_guess), 0.1 * t_max], lo_lin + 1e-4, hi_lin - 1e-4),
        np.clip([np.log(max(slope_guess * 2.0, 0.01)), 0.4 * t_max], lo_lin + 1e-4, hi_lin - 1e-4),
        np.clip(p_mean, lo_lin + 1e-4, hi_lin - 1e-4),
    ]
    best_lin = None
    for x0 in starts_lin:
        sol = least_squares(_res_lin, x0, bounds=(lo_lin, hi_lin))
        if best_lin is None or sol.cost < best_lin.cost:
            best_lin = sol
    assert best_lin is not None
    n_obs = yy.size
    chi2_lin = float(np.sum(((onset_linear_rho(tt, best_lin.x[0], best_lin.x[1]) - yy) / sig) ** 2))
    bic_lin = chi2_lin + 2.0 * np.log(max(n_obs, 2))
    info_lin = best_lin.jac.T @ best_lin.jac
    cov_lin, corr_lin, cond_lin = _safe_cov_and_corr(info_lin)
    sd_lin = np.sqrt(np.maximum(np.diag(cov_lin), 1e-12))
    j_data_lin = best_lin.jac[:n_obs]
    cov_data_lin, _, _ = _safe_cov_and_corr(j_data_lin.T @ j_data_lin)
    sd_data_lin = np.sqrt(np.maximum(np.diag(cov_data_lin), 1e-12))

    # Try onset-decelerating when allowed (with prior support for early origins if enabled)
    use_decel = False
    bic_dec = float("inf")
    best_dec = None
    cov_dec = corr_dec = sd_dec = sd_data_dec = None
    cond_dec = float("inf")
    tau_id_data = False
    if allow_deceleration and (n_obs >= 6 or (prefer_decel_prior and tau_prior_mean is not None)):
        lo_dec = ONSET_DECEL_BOUNDS[0].copy()
        hi_dec = np.array(
            [ONSET_DECEL_BOUNDS[1][0], hi_lin[1], ONSET_DECEL_BOUNDS[1][2]], dtype=float
        )
        t_p_mean = float(np.log(15.0) if tau_prior_mean is None else tau_prior_mean)
        t_p_sd = float(max(tau_prior_sd, 0.2))

        def _res_dec(p: np.ndarray) -> np.ndarray:
            data_r = (onset_decelerating_rho(tt, p[0], p[1], p[2]) - yy) / sig
            prior_r = np.concatenate([(p[:2] - p_mean) / p_sd, [(p[2] - t_p_mean) / t_p_sd]])
            return np.concatenate([data_r, prior_r])

        starts_dec = [
            np.clip([best_lin.x[0] + 0.3, best_lin.x[1], t_p_mean], lo_dec + 1e-4, hi_dec - 1e-4),
            np.clip(
                [best_lin.x[0] + 0.5, best_lin.x[1], np.log(10.0)], lo_dec + 1e-4, hi_dec - 1e-4
            ),
            np.clip([p_mean[0], p_mean[1], t_p_mean], lo_dec + 1e-4, hi_dec - 1e-4),
        ]
        for x0 in starts_dec:
            sol = least_squares(_res_dec, x0, bounds=(lo_dec, hi_dec))
            if best_dec is None or sol.cost < best_dec.cost:
                best_dec = sol
        assert best_dec is not None
        chi2_dec = float(
            np.sum(
                (
                    (onset_decelerating_rho(tt, best_dec.x[0], best_dec.x[1], best_dec.x[2]) - yy)
                    / sig
                )
                ** 2
            )
        )
        bic_dec = chi2_dec + 3.0 * np.log(max(n_obs, 3))
        info_dec = best_dec.jac.T @ best_dec.jac
        cov_dec, corr_dec, cond_dec = _safe_cov_and_corr(info_dec)
        sd_dec = np.sqrt(np.maximum(np.diag(cov_dec), 1e-12))
        j_data_dec = best_dec.jac[:n_obs]
        cov_data_dec, _, _ = _safe_cov_and_corr(j_data_dec.T @ j_data_dec)
        sd_data_dec = np.sqrt(np.maximum(np.diag(cov_data_dec), 1e-12))

        tau_at_bound = bool(best_dec.x[2] <= lo_dec[2] + 0.05 or best_dec.x[2] >= hi_dec[2] - 0.05)
        tau_id_data = bool(
            best_dec.success and not tau_at_bound and sd_data_dec[2] <= max_log_tau_sd
        )
        if prefer_decel_prior and tau_prior_mean is not None:
            # Retain decelerating structure from condition prior unless fit hits upper bound
            use_decel = bool(best_dec.success and best_dec.x[2] < hi_dec[2] - 0.05)
        elif (
            best_dec.success
            and (bic_lin - bic_dec) >= min_bic_improvement
            and not tau_at_bound
            and sd_dec[2] <= max_log_tau_sd
        ):
            use_decel = True

    if (
        use_decel
        and best_dec is not None
        and cov_dec is not None
        and corr_dec is not None
        and sd_dec is not None
    ):
        p_sel = best_dec.x
        cov_sel, corr_sel, sd_sel, cond_sel = cov_dec, corr_dec, sd_dec, cond_dec
        sd_data_sel = sd_data_dec
        lo_sel, hi_sel = (
            ONSET_DECEL_BOUNDS[0],
            np.array([ONSET_DECEL_BOUNDS[1][0], hi_lin[1], ONSET_DECEL_BOUNDS[1][2]]),
        )
        log_tau = float(p_sel[2])
        tau_id = bool(tau_id_data)
        prior_sup_tau = bool(not tau_id_data and prefer_decel_prior and tau_prior_mean is not None)
        model_name = "onset_decelerating"
        conv = bool(best_dec.success)
    else:
        p_sel = best_lin.x
        cov_sel, corr_sel, sd_sel, cond_sel = cov_lin, corr_lin, sd_lin, cond_lin
        sd_data_sel = sd_data_lin
        lo_sel, hi_sel = lo_lin, hi_lin
        log_tau = None
        tau_id = False
        prior_sup_tau = False
        model_name = "onset_linear"
        conv = bool(best_lin.success)

    if log_tau is not None:
        y_hat = onset_decelerating_rho(tt, float(p_sel[0]), float(p_sel[1]), log_tau)
    else:
        y_hat = onset_linear_rho(tt, float(p_sel[0]), float(p_sel[1]))
    at_bound = bool(np.any(p_sel <= lo_sel + 1e-3) or np.any(p_sel >= hi_sel - 1e-3))
    active_window = t_max - float(p_sel[1])
    fitted_growth = float(np.max(y_hat) - np.min(y_hat))
    v0_id = bool(
        active_window >= min_active_window_h
        and sd_data_sel[0] <= max_log_v0_sd
        and p_sel[0] > lo_sel[0] + 0.05
        and fitted_growth >= 2.0 * float(np.median(sig))
    )
    t10_h, t10_cens, t10_status = compute_t10_h(
        float(p_sel[0]), float(p_sel[1]), log_tau_dec=log_tau, horizon_h=h_ref
    )
    return OnsetFitResult(
        selected_model=model_name,
        params=p_sel,
        cov=cov_sel,
        corr=corr_sel,
        sd=sd_sel,
        log_v0=float(p_sel[0]),
        t0_h=float(p_sel[1]),
        log_tau_dec=log_tau,
        t10_h=t10_h,
        t10_censored=t10_cens,
        t10_status=t10_status,
        v0_identifiable=v0_id,
        tau_identifiable=tau_id,
        at_bound=at_bound,
        condition_number=cond_sel,
        bic_linear=bic_lin,
        bic_decelerating=bic_dec,
        converged=conv,
        prior_supported_tau=prior_sup_tau,
        data_sd=sd_data_sel,
    )


DISINTEGRATION_BOUNDS = (np.array([-5.0, 0.05]), np.array([1.5, 1.5]))


def hybrid_regime_rho(
    t: np.ndarray,
    log_v0: float,
    t0_h: float,
    log_tau_dec: float | None,
    t_disintegrate_h: float | None = None,
    log_k_dis: float | None = None,
    rho_floor: float | None = None,
) -> np.ndarray:
    """Piecewise expanding-decelerating core with optional post-peak contraction/disintegration."""
    tt = np.asarray(t, dtype=float)
    if log_tau_dec is None:
        exp_curve = onset_linear_rho(tt, log_v0, t0_h)
    else:
        exp_curve = onset_decelerating_rho(tt, log_v0, t0_h, log_tau_dec)
    if t_disintegrate_h is None or log_k_dis is None or rho_floor is None:
        return exp_curve
    td = float(t_disintegrate_h)
    if log_tau_dec is None:
        rho_d = float(onset_linear_rho(np.array([td]), log_v0, t0_h)[0])
    else:
        rho_d = float(onset_decelerating_rho(np.array([td]), log_v0, t0_h, log_tau_dec)[0])
    k_dis = float(np.exp(log_k_dis))
    post = tt > td
    out = exp_curve.copy()
    out[post] = rho_floor + (rho_d - rho_floor) * np.exp(-k_dis * (tt[post] - td))
    return out


@dataclass(frozen=True)
class HybridFitResult:
    """Result from fitting the hybrid expansion/disintegration phenotype model."""

    regime: str  # "expanding_decelerating", "onset_linear", or "disintegrating"
    expansion_fit: OnsetFitResult
    t_disintegrate_h: float | None
    rho_peak: float
    log_k_dis: float | None
    rho_floor: float | None
    dis_cov: np.ndarray | None
    dis_sd: np.ndarray | None
    dis_identifiable: bool


def fit_hybrid_phenotype(
    t: np.ndarray,
    rho: np.ndarray,
    sigma_rho: np.ndarray | None = None,
    *,
    prior_mean: np.ndarray | None = None,
    prior_sd: np.ndarray | None = None,
    tau_prior_mean: float | None = None,
    tau_prior_sd: float = 1.5,
    prefer_decel_prior: bool = False,
    dis_prior: tuple[float, float, float, float] | None = None,
    horizon_h: float | None = None,
    min_drop_from_peak: float = 0.12,
) -> HybridFitResult:
    """Fit expanding-decelerating model, switching to contraction after a verified peak drop."""
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(rho, dtype=float)
    if (
        tt.ndim != 1
        or yy.shape != tt.shape
        or tt.size < 2
        or not np.all(np.isfinite(tt))
        or not np.all(np.isfinite(yy))
        or np.any(tt < 0)
        or np.any(np.diff(tt) <= 0)
        or np.any(yy <= 0)
    ):
        raise ValueError("t and rho must be finite, positive-observation, increasing 1-D series")
    if sigma_rho is None:
        sig = np.full_like(yy, 0.03, dtype=float)
    else:
        sig = np.asarray(sigma_rho, dtype=float)
        if sig.shape != yy.shape or not np.all(np.isfinite(sig)) or np.any(sig <= 0):
            raise ValueError("sigma_rho must be finite, positive, and match rho")
    i_peak = int(np.argmax(yy))
    rho_peak = float(yy[i_peak])
    drop_from_peak = rho_peak - float(yy[-1])

    # A single low frame must not switch the phenotype model. Require at least
    # three post-peak observations, a material cumulative drop relative to the
    # uncertainty at both endpoints, and at least two individually supported
    # downward transitions. This is deliberately conservative with sparse data.
    post_peak = yy[i_peak:]
    post_peak_steps = post_peak.size - 1
    post_differences = np.diff(post_peak)
    post_difference_sd = np.sqrt(sig[i_peak:-1] ** 2 + sig[i_peak + 1 :] ** 2)
    supported_down_steps = int(np.count_nonzero(post_differences < -post_difference_sd))
    endpoint_drop_threshold = max(
        float(min_drop_from_peak),
        3.0 * float(np.hypot(sig[i_peak], sig[-1])),
    )
    persistent_low_threshold = max(float(min_drop_from_peak), 2.0 * float(np.median(sig)))
    persistent_low_count = int(
        np.count_nonzero(post_peak[1:] <= rho_peak - persistent_low_threshold)
    )
    required_low_count = max(2, int(np.ceil(0.5 * post_peak_steps)))
    is_disintegrating = bool(
        0 < i_peak < yy.size - 1
        and post_peak_steps >= 3
        and supported_down_steps >= 1
        and persistent_low_count >= required_low_count
        and drop_from_peak >= endpoint_drop_threshold
    )
    if not is_disintegrating:
        exp_fit = fit_onset_model(
            tt,
            yy,
            sig,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            tau_prior_mean=tau_prior_mean,
            tau_prior_sd=tau_prior_sd,
            prefer_decel_prior=prefer_decel_prior,
            horizon_h=horizon_h,
            allow_deceleration=True,
        )
        regime = (
            "expanding_decelerating"
            if exp_fit.selected_model == "onset_decelerating"
            else "onset_linear"
        )
        return HybridFitResult(
            regime=regime,
            expansion_fit=exp_fit,
            t_disintegrate_h=None,
            rho_peak=rho_peak,
            log_k_dis=None,
            rho_floor=None,
            dis_cov=None,
            dis_sd=None,
            dis_identifiable=False,
        )

    # Fit expansion phase up to peak (fallback to full prefix if i_peak < 2)
    end_exp = max(i_peak + 1, 2)
    exp_fit = fit_onset_model(
        tt[:end_exp],
        yy[:end_exp],
        sig[:end_exp],
        prior_mean=prior_mean,
        prior_sd=prior_sd,
        tau_prior_mean=tau_prior_mean,
        tau_prior_sd=tau_prior_sd,
        prefer_decel_prior=prefer_decel_prior,
        horizon_h=float(tt[-1] if horizon_h is None else horizon_h),
        allow_deceleration=True,
    )
    td = float(tt[i_peak])
    t_post = tt[i_peak:] - td
    y_post = yy[i_peak:]
    s_post = sig[i_peak:]
    rho_d = float(y_post[0])

    lk_p, lk_sd, fl_p, fl_sd = (
        (float(np.log(0.25)), 1.0, 0.25, 0.30) if dis_prior is None else dis_prior
    )
    lo_d = np.array([DISINTEGRATION_BOUNDS[0][0], 0.05], dtype=float)
    hi_d = np.array([DISINTEGRATION_BOUNDS[1][0], max(0.08, 0.95 * rho_d)], dtype=float)

    def _res_dis(p: np.ndarray) -> np.ndarray:
        k_d = np.exp(p[0])
        pred = p[1] + (rho_d - p[1]) * np.exp(-k_d * t_post)
        data_r = (pred - y_post) / s_post
        prior_r = np.array([(p[0] - lk_p) / max(lk_sd, 0.2), (p[1] - fl_p) / max(fl_sd, 0.1)])
        return np.concatenate([data_r, prior_r])

    x0 = np.clip([lk_p, min(float(y_post[-1]), fl_p)], lo_d + 1e-4, hi_d - 1e-4)
    sol = least_squares(_res_dis, x0, bounds=(lo_d, hi_d))
    info_d = sol.jac.T @ sol.jac
    cov_d, _, _ = _safe_cov_and_corr(info_d)
    sd_d = np.sqrt(np.maximum(np.diag(cov_d), 1e-12))
    j_data_d = sol.jac[: y_post.size]
    cov_data_d, _, _ = _safe_cov_and_corr(j_data_d.T @ j_data_d)
    sd_data_d = np.sqrt(np.maximum(np.diag(cov_data_d), 1e-12))
    at_b = bool(np.any(sol.x <= lo_d + 1e-3) or np.any(sol.x >= hi_d - 1e-3))
    # Identifying a post-peak event is not the same as identifying its
    # exponential rate. A one-step collapse followed by a flat plateau can
    # identify a regime change, but it contains insufficient temporal shape
    # information to estimate k_dis.
    dis_id = bool(
        y_post.size >= 4
        and supported_down_steps >= 2
        and sol.success
        and not at_b
        and sd_data_d[0] <= 1.5
        and sd_data_d[1] <= 0.35
    )
    return HybridFitResult(
        regime="disintegrating",
        expansion_fit=exp_fit,
        t_disintegrate_h=td,
        rho_peak=rho_d,
        log_k_dis=float(sol.x[0]),
        rho_floor=float(sol.x[1]),
        dis_cov=cov_d,
        dis_sd=sd_d,
        dis_identifiable=dis_id,
    )


class CancerSpheroidTwin:
    """Sequential Cancer Spheroid Invasion Digital Twin with strict future-frame guard."""

    def __init__(
        self,
        t_h: np.ndarray,
        r_core_px: np.ndarray,
        r_extent_px: np.ndarray,
        *,
        sigma_core_px: np.ndarray | None = None,
        sigma_extent_px: np.ndarray | None = None,
        extent_censored: np.ndarray | None = None,
        prior_mean: np.ndarray | None = None,
        prior_sd: np.ndarray | None = None,
        tau_prior_mean: float | None = None,
        tau_prior_sd: float = 1.5,
        prefer_decel_prior: bool = False,
        dis_prior: tuple[float, float, float, float] | None = None,
        discrepancy_sd_by_horizon: dict[str, float] | None = None,
        conformal_scale: float = 1.0,
        calibrated: bool = False,
        use_hybrid_regime: bool = True,
        allow_deceleration: bool = True,
        n_posterior_draws: int = 200,
        seed: int = 0,
    ) -> None:
        t_arr = np.asarray(t_h, dtype=float)
        rc = np.asarray(r_core_px, dtype=float)
        re = np.asarray(r_extent_px, dtype=float)
        if t_arr.ndim != 1 or rc.shape != t_arr.shape or re.shape != t_arr.shape or t_arr.size < 2:
            raise ValueError(
                "t_h, r_core_px, and r_extent_px must be matching 1-D arrays (len >= 2)"
            )
        if np.any(rc <= 0) or np.any(re <= 0) or np.any(~np.isfinite(t_arr)):
            raise ValueError("radii must be positive and times finite")
        if np.any(np.diff(t_arr) <= 0):
            raise ValueError("times must be strictly increasing")

        self.t_h = t_arr.copy()
        self.r0_core_px = float(rc[0])
        self.r0_extent_px = float(re[0])
        self._rho_core_stream = ReplayStream((rc / self.r0_core_px)[:, None])
        self._rho_extent_stream = ReplayStream((re / self.r0_extent_px)[:, None])
        sc = (
            np.full_like(rc, 0.03 * self.r0_core_px)
            if sigma_core_px is None
            else np.maximum(np.asarray(sigma_core_px, dtype=float), 1e-3)
        )
        se = (
            np.full_like(re, 0.05 * self.r0_extent_px)
            if sigma_extent_px is None
            else np.maximum(np.asarray(sigma_extent_px, dtype=float), 1e-3)
        )
        self._sigma_rho_core = sc / self.r0_core_px
        self._sigma_rho_extent = se / self.r0_extent_px
        self._extent_censored = (
            np.zeros(t_arr.size, dtype=bool)
            if extent_censored is None
            else np.asarray(extent_censored, dtype=bool)
        )

        self.prior_mean = (
            np.array([-3.5, 3.0], dtype=float)
            if prior_mean is None
            else np.asarray(prior_mean, dtype=float)
        )
        self.prior_sd = (
            np.array([1.5, 6.0], dtype=float)
            if prior_sd is None
            else np.asarray(prior_sd, dtype=float)
        )
        self.tau_prior_mean = tau_prior_mean
        self.tau_prior_sd = float(tau_prior_sd)
        self.prefer_decel_prior = bool(prefer_decel_prior)
        self.dis_prior = dis_prior
        self.discrepancy_sd_by_horizon = (
            {"short": 0.0, "long": 0.0}
            if discrepancy_sd_by_horizon is None
            else dict(discrepancy_sd_by_horizon)
        )
        self.conformal_scale = float(max(conformal_scale, 1.0))
        self.calibrated = bool(calibrated)
        self.calibration_status = (
            "calibrated" if self.calibrated else "uncalibrated"
        )
        self.use_hybrid_regime = bool(use_hybrid_regime)
        self.allow_deceleration = bool(allow_deceleration)
        self.n_posterior_draws = int(n_posterior_draws)
        self._rng = np.random.default_rng(seed)

        self._revealed = -1
        self._last_forecast: dict | None = None
        self.history: list[dict] = []
        self.feedback_scores: list[dict] = []

    def step(self, k: int) -> dict:
        """Reveal up to frame k, score any previous forecast, update posterior, and forecast."""
        if k < self._revealed + 1 or k >= self.t_h.size:
            raise ValueError(f"step index {k} invalid (currently revealed {self._revealed})")

        for idx in range(self._revealed + 1, k + 1):
            self._rho_core_stream.reveal(idx)
            self._rho_extent_stream.reveal(idx)
        self._revealed = k

        t_obs = self.t_h[: k + 1]
        rho_c_obs = np.array([float(self._rho_core_stream.get(i)[0]) for i in range(k + 1)])
        rho_e_obs = np.array([float(self._rho_extent_stream.get(i)[0]) for i in range(k + 1)])
        sig_c_obs = self._sigma_rho_core[: k + 1]
        sig_e_obs = self._sigma_rho_extent[: k + 1]
        cens_obs = self._extent_censored[: k + 1]

        # Score previous forecast against newly revealed observation(s)
        if self._last_forecast is not None:
            prev_t = np.asarray(self._last_forecast["future_t_h"], dtype=float)
            match = np.where(np.isclose(prev_t, self.t_h[k]))[0]
            if match.size > 0:
                m_idx = int(match[0])
                pred_c = float(self._last_forecast["rho_core_mean"][m_idx])
                lo_c = float(self._last_forecast["rho_core_lo90"][m_idx])
                hi_c = float(self._last_forecast["rho_core_hi90"][m_idx])
                raw_lo_c = float(self._last_forecast["raw_rho_core_lo90"][m_idx])
                raw_hi_c = float(self._last_forecast["raw_rho_core_hi90"][m_idx])
                pred_e = float(self._last_forecast["rho_extent_mean"][m_idx])
                self.feedback_scores.append(
                    {
                        "from_origin": int(self._last_forecast["origin_index"]),
                        "scored_at_frame": int(k),
                        "t_h": float(self.t_h[k]),
                        "rho_core_obs": float(rho_c_obs[-1]),
                        "rho_core_pred": pred_c,
                        "rho_core_abs_err": float(abs(pred_c - rho_c_obs[-1])),
                        "covered_90": bool(lo_c <= rho_c_obs[-1] <= hi_c),
                        "raw_covered_90": bool(raw_lo_c <= rho_c_obs[-1] <= raw_hi_c),
                        "rho_extent_obs": float(rho_e_obs[-1]),
                        "rho_extent_pred": pred_e,
                        "rho_extent_abs_err": float(abs(pred_e - rho_e_obs[-1])),
                    }
                )

        # Posterior update using ONLY revealed frames 0..k
        if self.use_hybrid_regime:
            hyb = fit_hybrid_phenotype(
                t_obs,
                rho_c_obs,
                sig_c_obs,
                prior_mean=self.prior_mean,
                prior_sd=self.prior_sd,
                tau_prior_mean=self.tau_prior_mean,
                tau_prior_sd=self.tau_prior_sd,
                prefer_decel_prior=self.prefer_decel_prior,
                dis_prior=self.dis_prior,
                horizon_h=float(self.t_h[-1]),
            )
            fit = hyb.expansion_fit
            regime = hyb.regime
        else:
            hyb = None
            fit = fit_onset_model(
                t_obs,
                rho_c_obs,
                sig_c_obs,
                prior_mean=self.prior_mean,
                prior_sd=self.prior_sd,
                tau_prior_mean=self.tau_prior_mean,
                tau_prior_sd=self.tau_prior_sd,
                prefer_decel_prior=self.prefer_decel_prior,
                horizon_h=float(self.t_h[-1]),
                allow_deceleration=self.allow_deceleration,
            )
            regime = fit.selected_model

        # Secondary extent-radius trajectory (uncensored frames, ignoring frame-0 edge debris)
        uncens = ~cens_obs
        if uncens.size >= 2 and uncens[0] and rho_e_obs[0] > 1.3 * rho_e_obs[1]:
            uncens = uncens.copy()
            uncens[0] = False
        if int(np.sum(uncens)) >= 3 and k >= 2:
            t_u = t_obs[uncens]
            re_u = rho_e_obs[uncens] / max(rho_e_obs[uncens][0], 1e-6)
            se_u = sig_e_obs[uncens] / max(rho_e_obs[uncens][0], 1e-6)
            ext_fit = fit_onset_model(
                t_u,
                re_u,
                se_u,
                prior_mean=self.prior_mean,
                prior_sd=np.array([2.5, 12.0]),
                horizon_h=float(self.t_h[-1]),
                allow_deceleration=False,
            )
            ext_slope = float(np.exp(ext_fit.log_v0)) * float(rho_e_obs[uncens][0])
            ext_t0 = float(ext_fit.t0_h)
            ext_mode = "onset_linear_uncensored"
        else:
            ext_slope = 0.0
            ext_t0 = float(t_obs[-1])
            ext_mode = "persistence_fallback"

        t_future = self.t_h[k + 1 :]
        if t_future.size > 0:
            obs_meas_sd = float(np.median(sig_c_obs))
            if hyb is not None and hyb.regime == "disintegrating" and hyb.dis_cov is not None:
                assert hyb.log_k_dis is not None and hyb.rho_floor is not None
                dis_draws = self._rng.multivariate_normal(
                    np.array([hyb.log_k_dis, hyb.rho_floor]),
                    hyb.dis_cov,
                    size=self.n_posterior_draws,
                )
                mu_draws = np.empty((self.n_posterior_draws, t_future.size), dtype=float)
                dt_f = t_future - t_obs[-1]
                for m in range(self.n_posterior_draws):
                    lk = float(
                        np.clip(
                            dis_draws[m, 0],
                            DISINTEGRATION_BOUNDS[0][0],
                            DISINTEGRATION_BOUNDS[1][0],
                        )
                    )
                    fl = float(np.clip(dis_draws[m, 1], 0.05, max(0.08, 0.95 * hyb.rho_peak)))
                    mu_draws[m] = fl + (rho_c_obs[-1] - fl) * np.exp(-np.exp(lk) * dt_f)
            else:
                draws = self._rng.multivariate_normal(
                    fit.params, fit.cov, size=self.n_posterior_draws
                )
                mu_draws = np.empty((self.n_posterior_draws, t_future.size), dtype=float)
                for m in range(self.n_posterior_draws):
                    dm = draws[m]
                    if fit.selected_model == "onset_decelerating":
                        lv = float(
                            np.clip(dm[0], ONSET_DECEL_BOUNDS[0][0], ONSET_DECEL_BOUNDS[1][0])
                        )
                        t0 = float(np.clip(dm[1], 0.0, float(self.t_h[-1]) + 5.0))
                        lt = float(
                            np.clip(dm[2], ONSET_DECEL_BOUNDS[0][2], ONSET_DECEL_BOUNDS[1][2])
                        )
                        mu_draws[m] = rho_c_obs[-1] + (
                            onset_decelerating_rho(t_future, lv, t0, lt)
                            - onset_decelerating_rho(np.array([t_obs[-1]]), lv, t0, lt)[0]
                        )
                    else:
                        lv = float(
                            np.clip(dm[0], ONSET_LINEAR_BOUNDS[0][0], ONSET_LINEAR_BOUNDS[1][0])
                        )
                        t0 = float(np.clip(dm[1], 0.0, float(self.t_h[-1]) + 5.0))
                        mu_draws[m] = rho_c_obs[-1] + (
                            onset_linear_rho(t_future, lv, t0)
                            - onset_linear_rho(np.array([t_obs[-1]]), lv, t0)[0]
                        )

            # Use posterior median to avoid exp(0.5 * sigma^2) log-normal mean inflation
            raw_mean = np.median(mu_draws, axis=0)
            param_lo, param_hi = np.quantile(mu_draws, [0.05, 0.95], axis=0)
            param_sd_h = 0.5 * (param_hi - param_lo) / 1.6448536
            meas_sd_h = np.full(t_future.size, obs_meas_sd, dtype=float)
            horizons_h = t_future - t_obs[-1]
            disc_short = float(self.discrepancy_sd_by_horizon.get("short", 0.0))
            disc_long = float(self.discrepancy_sd_by_horizon.get("long", 0.0))
            disc_sd_h = np.where(horizons_h <= 4.0, disc_short, disc_long)

            # Anchored prediction residual is (eps_future - eps_now) + param_err -> 2 * meas_sd^2
            raw_total_sd = np.sqrt(2.0 * meas_sd_h**2 + param_sd_h**2)
            if not fit.v0_identifiable or (
                hyb is not None and hyb.regime == "disintegrating" and not hyb.dis_identifiable
            ):
                raw_total_sd = np.maximum(raw_total_sd, 2.0 * obs_meas_sd)
            raw_lo90 = raw_mean - 1.6448536 * raw_total_sd
            raw_hi90 = raw_mean + 1.6448536 * raw_total_sd

            cal_total_sd = self.conformal_scale * np.sqrt(
                2.0 * meas_sd_h**2 + param_sd_h**2 + disc_sd_h**2
            )
            lo90 = raw_mean - 1.6448536 * cal_total_sd
            hi90 = raw_mean + 1.6448536 * cal_total_sd

            if ext_mode == "onset_linear_uncensored":
                rho_e_pred = rho_e_obs[-1] + (
                    onset_linear_rho(t_future, np.log(max(ext_slope, 1e-8)), ext_t0)
                    - onset_linear_rho(np.array([t_obs[-1]]), np.log(max(ext_slope, 1e-8)), ext_t0)[
                        0
                    ]
                )
            else:
                rho_e_pred = np.full(t_future.size, rho_e_obs[-1], dtype=float)
            disp_gap_pred = np.log(np.maximum(rho_e_pred, 1e-6) / np.maximum(raw_mean, 1e-6))
        else:
            raw_mean = lo90 = hi90 = raw_lo90 = raw_hi90 = np.array([], dtype=float)
            meas_sd_h = param_sd_h = disc_sd_h = np.array([], dtype=float)
            rho_e_pred = disp_gap_pred = np.array([], dtype=float)

        record = {
            "origin_index": int(k),
            "origin_t_h": float(self.t_h[k]),
            "regime": regime,
            "selected_model": fit.selected_model,
            "log_v0": fit.log_v0,
            "v0_per_h": float(np.exp(fit.log_v0)),
            "t0_h": fit.t0_h,
            "log_tau_dec": fit.log_tau_dec,
            "tau_dec_h": float(np.exp(fit.log_tau_dec)) if fit.log_tau_dec is not None else None,
            "t10_h": fit.t10_h,
            "t10_censored": fit.t10_censored,
            "t10_status": fit.t10_status,
            "v0_identifiable": fit.v0_identifiable,
            "tau_identifiable": fit.tau_identifiable,
            "prior_supported_tau": fit.prior_supported_tau,
            "dis_identifiable": bool(hyb.dis_identifiable) if hyb is not None else False,
            "t_disintegrate_h": hyb.t_disintegrate_h if hyb is not None else None,
            "log_k_dis": hyb.log_k_dis if hyb is not None else None,
            "k_dis_per_h": (
                float(np.exp(hyb.log_k_dis))
                if hyb is not None and hyb.log_k_dis is not None
                else None
            ),
            "rho_floor": hyb.rho_floor if hyb is not None else None,
            "dis_param_sd": hyb.dis_sd.tolist()
            if hyb is not None and hyb.dis_sd is not None
            else None,
            "at_bound": fit.at_bound,
            "condition_number": fit.condition_number,
            "param_sd": fit.sd.tolist(),
            "param_corr": fit.corr.tolist(),
            "extent_mode": ext_mode,
            "calibrated": self.calibrated,
            "calibration_status": self.calibration_status,
            "conformal_scale": self.conformal_scale,
            "future_t_h": t_future.tolist(),
            "rho_core_mean": raw_mean.tolist(),
            "rho_core_lo90": lo90.tolist(),
            "rho_core_hi90": hi90.tolist(),
            "raw_rho_core_lo90": raw_lo90.tolist(),
            "raw_rho_core_hi90": raw_hi90.tolist(),
            "sigma_meas_rho": meas_sd_h.tolist(),
            "sigma_param_rho": param_sd_h.tolist(),
            "sigma_disc_rho": disc_sd_h.tolist(),
            "rho_extent_mean": rho_e_pred.tolist(),
            "dispersion_gap_pred": disp_gap_pred.tolist(),
        }
        self._last_forecast = record
        self.history.append(record)
        return record


def _calibration_prior_for_item(
    dat: dict,
    *,
    prior_mean: np.ndarray,
    prior_sd: np.ndarray,
    tau_prior_mean: float | None,
    tau_prior_sd: float,
    prefer_decel_prior: bool,
    dis_prior: tuple[float, float, float, float] | None,
    prior_by_spheroid: dict[str, dict] | None,
) -> dict:
    """Resolve the prior for one calibration spheroid.

    When cross-fitted priors are supplied, every spheroid must have a prior
    trained without that spheroid. A shared prior is retained only for
    backwards-compatible synthetic/unit use where no mapping is provided.
    """
    if prior_by_spheroid is None:
        return {
            "prior_mean": prior_mean,
            "prior_sd": prior_sd,
            "tau_prior_mean": tau_prior_mean,
            "tau_prior_sd": tau_prior_sd,
            "prefer_decel_prior": prefer_decel_prior,
            "dis_prior": dis_prior,
        }

    if "condition" not in dat or "spheroid" not in dat:
        raise ValueError(
            "cross-fitted calibration requires condition and spheroid identifiers"
        )
    key = f"{dat['condition']}/{dat['spheroid']}"
    if key not in prior_by_spheroid:
        raise ValueError(f"missing leave-one-spheroid-out calibration prior for {key}")
    item = prior_by_spheroid[key]
    required = {
        "prior_mean",
        "prior_sd",
        "tau_prior_mean",
        "tau_prior_sd",
        "prefer_decel_prior",
        "dis_prior",
    }
    missing = required.difference(item)
    if missing:
        raise ValueError(f"calibration prior for {key} is missing {sorted(missing)}")
    return {name: item[name] for name in required}


def _spheroid_block_conformal_scale(
    scores: Sequence[float],
    *,
    coverage: float = 0.90,
    min_units: int = 10,
) -> tuple[float, bool, int | None]:
    """Finite-sample split-conformal scale using independent spheroid scores.

    The order statistic is ceil((n + 1) * coverage). If it exceeds n, a finite
    distribution-free interval is unavailable. The project's conservative
    minimum of ten independent calibration spheroids is also enforced.
    """
    values = np.asarray(scores, dtype=float)
    if (
        values.ndim != 1
        or not np.all(np.isfinite(values))
        or not 0.0 < coverage < 1.0
        or min_units < 1
    ):
        raise ValueError("invalid spheroid calibration scores or conformal settings")
    n = int(values.size)
    rank = int(np.ceil((n + 1) * coverage))
    if n < min_units or rank > n:
        return 1.0, False, None
    scale = max(1.0, float(np.sort(values)[rank - 1]))
    return scale, True, rank


def calibrate_spheroid_uncertainty(
    train_items: list[dict],
    origins: Sequence[int],
    *,
    prior_mean: np.ndarray,
    prior_sd: np.ndarray,
    tau_prior_mean: float | None = None,
    tau_prior_sd: float = 1.5,
    prefer_decel_prior: bool = False,
    dis_prior: tuple[float, float, float, float] | None = None,
    seed: int = 0,
    prior_by_spheroid: dict[str, dict] | None = None,
) -> dict:
    """Cross-fitted training-only uncertainty calibration at spheroid level.

    If prior_by_spheroid is provided, each calibration spheroid is predicted
    with condition priors fitted after excluding that spheroid. Residuals are
    aggregated by independent spheroid, never by treating frames as replicates.
    A finite-sample 90% conformal scale is returned only when the registered
    minimum of ten independent calibration spheroids is met.
    """
    if not train_items:
        raise ValueError("at least one calibration spheroid is required")
    if prior_by_spheroid is not None:
        expected = {
            f"{item.get('condition')}/{item.get('spheroid')}"
            for item in train_items
            if item.get("condition") is not None and item.get("spheroid") is not None
        }
        missing = expected.difference(prior_by_spheroid)
        if missing:
            raise ValueError(
                "cross-fitted calibration priors missing for: " + ", ".join(sorted(missing))
            )
        if len(expected) != len(train_items):
            raise ValueError("every calibration spheroid must have condition and spheroid IDs")

    discrepancy_by_spheroid = []

    # Pass 1: estimate horizon-specific model discrepancy from cross-fitted
    # predictions. Each calibration spheroid is excluded from its own prior.
    for idx_s, dat in enumerate(train_items):
        short_res_sq, long_res_sq = [], []
        short_raw_var, long_raw_var = [], []
        item_prior = _calibration_prior_for_item(
            dat,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            tau_prior_mean=tau_prior_mean,
            tau_prior_sd=tau_prior_sd,
            prefer_decel_prior=prefer_decel_prior,
            dis_prior=dis_prior,
            prior_by_spheroid=prior_by_spheroid,
        )
        t = dat["t_h"]
        rc = dat["r_core_px"]
        re = dat["r_extent_px"]
        rho_c = rc / rc[0]
        twin = CancerSpheroidTwin(
            t,
            rc,
            re,
            sigma_core_px=dat.get("sigma_core_px"),
            sigma_extent_px=dat.get("sigma_extent_px"),
            extent_censored=dat.get("extent_censored"),
            **item_prior,
            conformal_scale=1.0,
            calibrated=False,
            seed=seed + idx_s,
        )
        for k0 in origins:
            if k0 >= t.size - 1:
                continue
            rec = twin.step(k0)
            t_fut = np.asarray(rec["future_t_h"], dtype=float)
            h_arr = t_fut - t[k0]
            truth = rho_c[k0 + 1 :]
            pred = np.asarray(rec["rho_core_mean"], dtype=float)
            sm = np.asarray(rec["sigma_meas_rho"], dtype=float)
            sp_arr = np.asarray(rec["sigma_param_rho"], dtype=float)
            raw_sd = np.maximum(np.sqrt(sm**2 + sp_arr**2), 1e-4)
            err = truth - pred
            for ih, h in enumerate(h_arr):
                if h <= 4.0:
                    short_res_sq.append(float(err[ih] ** 2))
                    short_raw_var.append(float(raw_sd[ih] ** 2))
                else:
                    long_res_sq.append(float(err[ih] ** 2))
                    long_raw_var.append(float(raw_sd[ih] ** 2))
        discrepancy_by_spheroid.append(
            {
                "short_res_sq": short_res_sq,
                "long_res_sq": long_res_sq,
                "short_raw_var": short_raw_var,
                "long_raw_var": long_raw_var,
            }
        )

    def _estimate_discrepancy(exclude_index: int | None = None) -> tuple[float, float]:
        """Estimate horizon discrepancy without the excluded calibration spheroid."""
        selected = [
            item
            for index, item in enumerate(discrepancy_by_spheroid)
            if index != exclude_index
        ]
        short_err = [value for item in selected for value in item["short_res_sq"]]
        long_err = [value for item in selected for value in item["long_res_sq"]]
        short_var = [value for item in selected for value in item["short_raw_var"]]
        long_var = [value for item in selected for value in item["long_raw_var"]]
        disc_s = (
            float(np.sqrt(max(0.0, np.mean(short_err) - np.mean(short_var))))
            if short_err and short_var
            else 0.0
        )
        disc_l = (
            float(np.sqrt(max(0.0, np.mean(long_err) - np.mean(long_var))))
            if long_err and long_var
            else 0.0
        )
        return disc_s, disc_l

    # Final deployment discrepancy is fitted from all cross-fitted training
    # predictions. Each calibration spheroid's own score uses a leave-one-out
    # discrepancy estimate in Pass 2, avoiding self-influence on its scale.
    disc_short, disc_long = _estimate_discrepancy()

    # Pass 2: compute one block score per independent spheroid using its own
    # cross-fitted prior and a discrepancy estimate excluding that spheroid.
    comb_scores = []
    for idx_s, dat in enumerate(train_items):
        item_prior = _calibration_prior_for_item(
            dat,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            tau_prior_mean=tau_prior_mean,
            tau_prior_sd=tau_prior_sd,
            prefer_decel_prior=prefer_decel_prior,
            dis_prior=dis_prior,
            prior_by_spheroid=prior_by_spheroid,
        )
        t = dat["t_h"]
        rc = dat["r_core_px"]
        re = dat["r_extent_px"]
        rho_c = rc / rc[0]
        disc_short_loo, disc_long_loo = _estimate_discrepancy(exclude_index=idx_s)
        twin = CancerSpheroidTwin(
            t,
            rc,
            re,
            sigma_core_px=dat.get("sigma_core_px"),
            sigma_extent_px=dat.get("sigma_extent_px"),
            extent_censored=dat.get("extent_censored"),
            **item_prior,
            discrepancy_sd_by_horizon={
                "short": disc_short_loo,
                "long": disc_long_loo,
            },
            conformal_scale=1.0,
            calibrated=False,
            seed=seed + idx_s,
        )
        scores = []
        for k0 in origins:
            if k0 >= t.size - 1:
                continue
            rec = twin.step(k0)
            truth = rho_c[k0 + 1 :]
            pred = np.asarray(rec["rho_core_mean"], dtype=float)
            sm = np.asarray(rec["sigma_meas_rho"], dtype=float)
            sp_arr = np.asarray(rec["sigma_param_rho"], dtype=float)
            sd_arr = np.asarray(rec["sigma_disc_rho"], dtype=float)
            comb_sd = np.maximum(np.sqrt(sm**2 + sp_arr**2 + sd_arr**2), 1e-4)
            z = np.abs(truth - pred) / (1.6448536 * comb_sd)
            scores.extend(z.tolist())
        if scores:
            comb_scores.append(float(np.quantile(scores, 0.90)))

    n_sph = len(comb_scores)
    conf_scale, sufficient, conformal_rank = _spheroid_block_conformal_scale(
        comb_scores, coverage=0.90, min_units=10
    )
    return {
        "discrepancy_sd_by_horizon": {"short": disc_short, "long": disc_long},
        "conformal_scale": conf_scale,
        "n_calibration_spheroids": n_sph,
        "sufficient_for_90_conformal": sufficient,
        "conformal_rank": conformal_rank,
        "calibration_status": (
            "cross_fitted_spheroid_block_conformal"
            if sufficient
            else "cross_fitted_discrepancy_only_insufficient_spheroids"
        ),
        "priors_cross_fitted": prior_by_spheroid is not None,
        "discrepancy_scores_cross_fitted": True,
    }


def counterfactual_compare(
    condition_model: ConditionResponseModel,
    t_future: np.ndarray,
    baseline_treatment: str = "control",
    target_treatments: Sequence[str] | None = None,
) -> dict:
    """Retrospective in-vitro condition counterfactuals within one verified stratum."""
    if baseline_treatment not in condition_model.treatments:
        raise ValueError(
            f"baseline treatment {baseline_treatment!r} not in {condition_model.treatments}"
        )
    targets = (
        [t for t in condition_model.treatments if t != baseline_treatment]
        if target_treatments is None
        else list(target_treatments)
    )
    tt = np.asarray(t_future, dtype=float)
    b_mean, _ = condition_model.prior_for_treatment(baseline_treatment)
    b_rho = onset_linear_rho(tt, b_mean[0], b_mean[1])
    b_t10, b_cens, b_stat = compute_t10_h(b_mean[0], b_mean[1], horizon_h=float(tt[-1]))
    comparisons = {}
    for tr in targets:
        if tr not in condition_model.treatments:
            continue
        t_mean, _ = condition_model.prior_for_treatment(tr)
        t_rho = onset_linear_rho(tt, t_mean[0], t_mean[1])
        t_t10, t_cens, t_stat = compute_t10_h(t_mean[0], t_mean[1], horizon_h=float(tt[-1]))
        comparisons[tr] = {
            "v0_per_h": float(np.exp(t_mean[0])),
            "v0_ratio_vs_baseline": float(np.exp(t_mean[0] - b_mean[0])),
            "t0_h": float(t_mean[1]),
            "t10_h": t_t10,
            "t10_censored": t_cens,
            "t10_status": t_stat,
            "rho_core_pred": t_rho.tolist(),
            "delta_rho_vs_baseline": (t_rho - b_rho).tolist(),
        }
    return {
        "scope": "retrospective_in_vitro_counterfactual_not_clinical",
        "cell_line": condition_model.cell_line,
        "matrix_type": condition_model.matrix_type,
        "causal_claim_allowed": condition_model.causal_claim_allowed,
        "batch_confounded": condition_model.batch_confounded,
        "limitation_note": condition_model.limitation_note,
        "baseline": {
            "treatment": baseline_treatment,
            "v0_per_h": float(np.exp(b_mean[0])),
            "t0_h": float(b_mean[1]),
            "t10_h": b_t10,
            "t10_censored": b_cens,
            "t10_status": b_stat,
            "rho_core_pred": b_rho.tolist(),
        },
        "comparisons": comparisons,
    }
