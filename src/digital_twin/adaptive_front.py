"""Data-adaptive sequential front twin for MV3 spheroid invasion.

The model uses the best-supported Track B front law from held-out comparisons:
a saturating decelerating front. A condition prior is estimated from other
spheroids, then updated from the target's chronologically revealed core-radius
observations. Shared-baseline uncertainty from normalization is included in
the observation covariance. All parameters are effective image-derived
phenotype parameters; physical pixel calibration is not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .twin import ReplayStream

_TAU_BOUNDS = (float(np.log(0.5)), float(np.log(500.0)))
_LOG_SPEED_NORM_BOUNDS = (-12.0, 1.0)


@dataclass(frozen=True)
class AdaptiveFrontFit:
    """MAP estimate and data-only identifiability diagnostics."""

    parameters: np.ndarray
    covariance_log: np.ndarray
    data_sd_log: np.ndarray
    data_identifiable: tuple[bool, bool]
    parameter_status: tuple[str, str]
    data_rank: int
    data_condition_number: float
    at_bound: bool
    converged: bool
    objective: float
    n_observations: int


def decelerating_radius(
    t_h: np.ndarray, log_speed_per_h: float, log_tau_h: float
) -> np.ndarray:
    """Normalized radius, starting at one, for an exponentially decelerating front."""
    t = np.asarray(t_h, dtype=float)
    if t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(t < 0):
        raise ValueError("times must be a finite non-negative vector")
    speed = float(np.exp(log_speed_per_h))
    tau = float(np.exp(log_tau_h))
    return 1.0 + speed * tau * (-np.expm1(-t / tau))




def interval_front_velocity(
    t_h: np.ndarray,
    rho_front: np.ndarray,
    initial_radius_px: float,
) -> dict[str, np.ndarray]:
    """Derive interval-average radial-front speed from a normalized radius path.

    The output is an apparent image-front velocity, not individual-cell
    migration speed. Pixel/hour is available only because the input radius is
    in pixels; physical length/time requires a calibrated pixel size.
    """
    times = np.asarray(t_h, dtype=float)
    rho = np.asarray(rho_front, dtype=float)
    radius_px = float(initial_radius_px)
    if (
        times.ndim != 1
        or rho.shape != times.shape
        or times.size < 2
        or not np.all(np.isfinite(times))
        or not np.all(np.isfinite(rho))
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(
            "front times and normalized radii must be matching finite increasing vectors"
        )
    if np.any(rho <= 0):
        raise ValueError("normalized front radii must be strictly positive")
    if not np.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("initial_radius_px must be finite and positive")

    delta_t = np.diff(times)
    speed_norm = np.diff(rho) / delta_t
    return {
        "interval_midpoint_h": 0.5 * (times[:-1] + times[1:]),
        "speed_norm_per_h": speed_norm,
        "speed_px_per_h": speed_norm * radius_px,
    }

def _reflect_to_bounds(values: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    width = upper - lower
    phase = np.mod(values - lower, 2.0 * width)
    return lower + np.where(phase <= width, phase, 2.0 * width - phase)


def fit_adaptive_decelerating_parameters(
    t_h: np.ndarray,
    r_core_px: np.ndarray,
    sigma_core_px: np.ndarray | None,
    prior_log_parameters_px: np.ndarray,
    prior_sd_log: np.ndarray,
    *,
    prior_cov_log: np.ndarray | None = None,
    prior_temperature: float = 1.0,
    min_sigma_rho: float = 0.01,
    speed_identifiability_limit: float = 1.5,
    tau_identifiability_limit: float = 1.2,
) -> AdaptiveFrontFit:
    """Fit the target spheroid with a training-only population prior.

    prior_log_parameters_px contains [log(speed_px_per_h), log(tau_h)].
    The target-specific speed prior is transformed to normalized-radius units
    by subtracting log(initial_radius_px). For y_i = R_i/R_0, the covariance
    includes the shared uncertain denominator R_0:
        Cov(y) = diag((sigma_i/R_0)^2) + (sigma_0/R_0)^2 y y^T.
    The additional min_sigma_rho is a declared model/measurement noise floor.
    """
    t = np.asarray(t_h, dtype=float)
    radius = np.asarray(r_core_px, dtype=float)
    prior_log = np.asarray(prior_log_parameters_px, dtype=float)
    prior_sd = np.asarray(prior_sd_log, dtype=float)

    if t.ndim != 1 or radius.shape != t.shape or t.size < 3:
        raise ValueError("times and radii must be matching vectors with at least 3 frames")
    if (
        not np.all(np.isfinite(t))
        or not np.all(np.isfinite(radius))
        or np.any(radius <= 0)
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("times must increase and radii must be finite and positive")
    if prior_log.shape != (2,) or prior_sd.shape != (2,):
        raise ValueError("the population prior must contain two log-parameters and two SDs")
    if (
        not np.all(np.isfinite(prior_log))
        or not np.all(np.isfinite(prior_sd))
        or np.any(prior_sd <= 0)
    ):
        raise ValueError("prior parameters and SDs must be finite; SDs must be positive")
    if not np.isfinite(min_sigma_rho) or min_sigma_rho <= 0:
        raise ValueError("min_sigma_rho must be finite and positive")
    if not np.isfinite(prior_temperature) or prior_temperature <= 0:
        raise ValueError("prior_temperature must be finite and positive")

    if sigma_core_px is None:
        sigma = np.full_like(radius, 0.02 * radius[0], dtype=float)
    else:
        sigma = np.asarray(sigma_core_px, dtype=float)
        if (
            sigma.shape != radius.shape
            or not np.all(np.isfinite(sigma))
            or np.any(sigma < 0)
        ):
            raise ValueError("measurement SDs must be finite, non-negative and match radii")
        sigma = np.maximum(sigma, 0.5)

    r0 = float(radius[0])
    rho = radius / r0
    t_rel = t - t[0]
    t_obs = t_rel[1:]
    y_obs = rho[1:]
    sigma_num = sigma[1:] / r0
    sigma_den = float(sigma[0] / r0)
    covariance_y = (
        np.diag(sigma_num**2 + min_sigma_rho**2)
        + (sigma_den**2) * np.outer(y_obs, y_obs)
    )
    covariance_y = 0.5 * (covariance_y + covariance_y.T)

    jitter = 0.0
    for _ in range(8):
        try:
            chol = np.linalg.cholesky(
                covariance_y + jitter * np.eye(covariance_y.shape[0])
            )
            break
        except np.linalg.LinAlgError:
            jitter = 1e-10 if jitter == 0.0 else jitter * 10.0
    else:
        raise np.linalg.LinAlgError("normalized observation covariance is not positive definite")

    prior_mean = prior_log.copy()
    prior_mean[0] -= np.log(r0)
    prior_sd = np.maximum(prior_sd, np.array([0.20, 0.35], dtype=float))
    if prior_cov_log is None:
        prior_cov = np.diag(prior_sd**2)
    else:
        prior_cov = np.asarray(prior_cov_log, dtype=float)
        if (
            prior_cov.shape != (2, 2)
            or not np.all(np.isfinite(prior_cov))
            or not np.allclose(prior_cov, prior_cov.T, atol=1e-10)
        ):
            raise ValueError("prior_cov_log must be a finite symmetric 2x2 matrix")
        prior_cov = prior_cov.copy()
        prior_cov[0, 0] = max(prior_cov[0, 0], prior_sd[0] ** 2)
        prior_cov[1, 1] = max(prior_cov[1, 1], prior_sd[1] ** 2)
        prior_cov = 0.5 * (prior_cov + prior_cov.T)
    # Temperature scales the complete population covariance without changing
    # its mean: <1 strengthens the training prior, >1 lets target data move it
    # more. This is selected only by inner training-fold validation.
    prior_cov *= float(prior_temperature) ** 2
    prior_jitter = 0.0
    for _ in range(8):
        try:
            prior_chol = np.linalg.cholesky(
                prior_cov + prior_jitter * np.eye(2)
            )
            break
        except np.linalg.LinAlgError:
            prior_jitter = 1e-10 if prior_jitter == 0.0 else prior_jitter * 10.0
    else:
        raise ValueError("prior_cov_log must be positive definite")

    lower = np.array([_LOG_SPEED_NORM_BOUNDS[0], _TAU_BOUNDS[0]], dtype=float)
    upper = np.array([_LOG_SPEED_NORM_BOUNDS[1], _TAU_BOUNDS[1]], dtype=float)
    prior_start = np.clip(prior_mean, lower + 1e-7, upper - 1e-7)

    observed_slope = max(float((rho[-1] - rho[0]) / max(t_rel[-1], 1e-6)), 1e-6)
    slope_start = np.clip(
        [np.log(observed_slope), prior_start[1]],
        lower + 1e-7,
        upper - 1e-7,
    )
    mid_start = np.clip(
        [np.log(observed_slope), np.log(12.0)],
        lower + 1e-7,
        upper - 1e-7,
    )

    def data_residual(parameters: np.ndarray) -> np.ndarray:
        prediction = decelerating_radius(t_obs, parameters[0], parameters[1])
        return np.linalg.solve(chol, prediction - y_obs)

    def residual(parameters: np.ndarray) -> np.ndarray:
        data_part = data_residual(parameters)
        prior_part = np.linalg.solve(prior_chol, parameters - prior_mean)
        return np.concatenate([data_part, prior_part])

    solutions = []
    for initial in (prior_start, slope_start, mid_start):
        solution = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            method="trf",
            x_scale="jac",
            max_nfev=2000,
        )
        if np.isfinite(solution.cost) and np.all(np.isfinite(solution.x)):
            solutions.append(solution)
    if not solutions:
        raise RuntimeError("adaptive decelerating parameter fit failed for all initializations")
    best = min(solutions, key=lambda item: float(item.cost))

    information = best.jac.T @ best.jac
    covariance_log = np.linalg.pinv(information, rcond=1e-10)
    covariance_log = 0.5 * (covariance_log + covariance_log.T)

    n_data = y_obs.size
    jac_data = best.jac[:n_data]
    _, singular, vt = np.linalg.svd(jac_data, full_matrices=True)
    largest = float(singular[0]) if singular.size else 0.0
    tolerance = (
        largest * np.finfo(float).eps * max(jac_data.shape) * 10.0
        if largest > 0
        else 0.0
    )
    rank = int(np.count_nonzero(singular > tolerance)) if largest > 0 else 0
    right_vectors = vt.T
    null_basis = right_vectors[:, rank:]
    null_projection = (
        np.sum(null_basis**2, axis=1)
        if null_basis.size
        else np.zeros(2, dtype=float)
    )

    data_sd = np.full(2, np.inf, dtype=float)
    condition_number = float("inf")
    if rank == 2:
        data_covariance = (vt.T * (1.0 / singular**2)) @ vt
        data_covariance = 0.5 * (data_covariance + data_covariance.T)
        data_sd = np.sqrt(np.maximum(np.diag(data_covariance), 0.0))
        condition_number = float(singular[0] / singular[-1])

    at_bound = bool(
        np.any(best.x <= lower + 1e-4) or np.any(best.x >= upper - 1e-4)
    )
    identifiable = (
        bool(
            rank == 2
            and null_projection[0] <= 1e-7
            and data_sd[0] <= speed_identifiability_limit
            and not at_bound
        ),
        bool(
            rank == 2
            and null_projection[1] <= 1e-7
            and data_sd[1] <= tau_identifiability_limit
            and not at_bound
        ),
    )
    statuses_list = []
    for index, is_identifiable in enumerate(identifiable):
        if is_identifiable:
            statuses_list.append("DATA_IDENTIFIED")
        elif (
            not np.isfinite(data_sd[index])
            or data_sd[index]
            > 3.0 * (speed_identifiability_limit, tau_identifiability_limit)[index]
            or null_projection[index] > 0.25
        ):
            statuses_list.append("UNIDENTIFIABLE")
        else:
            statuses_list.append("PRIOR_SUPPORTED")
    statuses = tuple(statuses_list)

    return AdaptiveFrontFit(
        parameters=np.asarray(best.x, dtype=float),
        covariance_log=covariance_log,
        data_sd_log=data_sd,
        data_identifiable=identifiable,
        parameter_status=statuses,
        data_rank=rank,
        data_condition_number=condition_number,
        at_bound=at_bound,
        converged=bool(best.success),
        objective=float(best.cost),
        n_observations=int(n_data),
    )


class AdaptiveDeceleratingTwin:
    """Chronological parameter-estimating twin using the validated decelerating law."""

    def __init__(
        self,
        t_h: np.ndarray,
        r_core_px: np.ndarray,
        *,
        sigma_core_px: np.ndarray | None,
        prior_log_parameters_px: np.ndarray,
        prior_sd_log: np.ndarray,
        prior_cov_log: np.ndarray | None = None,
        prior_temperature: float = 1.0,
        n_posterior_draws: int = 500,
        min_sigma_rho: float = 0.01,
        seed: int = 0,
    ) -> None:
        times = np.asarray(t_h, dtype=float)
        radii = np.asarray(r_core_px, dtype=float)
        if (
            times.ndim != 1
            or radii.shape != times.shape
            or times.size < 3
            or not np.all(np.isfinite(times))
            or not np.all(np.isfinite(radii))
            or np.any(np.diff(times) <= 0)
            or np.any(radii <= 0)
        ):
            raise ValueError("t_h and r_core_px must be finite matching series of length >= 3")
        if (
            isinstance(n_posterior_draws, (bool, np.bool_))
            or not isinstance(n_posterior_draws, (int, np.integer))
            or n_posterior_draws < 50
        ):
            raise ValueError("n_posterior_draws must be an integer of at least 50")
        self.t_h = times.copy()
        self.r0_px = float(radii[0])
        self._stream = ReplayStream(radii[:, None])
        if sigma_core_px is None:
            self.sigma_core_px = np.full_like(radii, 0.02 * self.r0_px)
        else:
            sigma = np.asarray(sigma_core_px, dtype=float)
            if (
                sigma.shape != radii.shape
                or not np.all(np.isfinite(sigma))
                or np.any(sigma < 0)
            ):
                raise ValueError("sigma_core_px must be finite, non-negative and match radii")
            self.sigma_core_px = np.maximum(sigma, 0.5)
        self.prior_log_parameters_px = np.asarray(prior_log_parameters_px, dtype=float).copy()
        self.prior_sd_log = np.asarray(prior_sd_log, dtype=float).copy()
        self.prior_cov_log = (
            None if prior_cov_log is None else np.asarray(prior_cov_log, dtype=float).copy()
        )
        self.prior_temperature = float(prior_temperature)
        if not np.isfinite(self.prior_temperature) or self.prior_temperature <= 0:
            raise ValueError("prior_temperature must be finite and positive")
        if (
            self.prior_log_parameters_px.shape != (2,)
            or self.prior_sd_log.shape != (2,)
            or not np.all(np.isfinite(self.prior_log_parameters_px))
            or not np.all(np.isfinite(self.prior_sd_log))
            or np.any(self.prior_sd_log <= 0)
        ):
            raise ValueError("prior_log_parameters_px and prior_sd_log must be finite 2-vectors")
        if self.prior_cov_log is not None and (
            self.prior_cov_log.shape != (2, 2)
            or not np.all(np.isfinite(self.prior_cov_log))
            or not np.allclose(self.prior_cov_log, self.prior_cov_log.T, atol=1e-10)
        ):
            raise ValueError("prior_cov_log must be a finite symmetric 2x2 matrix")
        if not np.isfinite(min_sigma_rho) or min_sigma_rho <= 0:
            raise ValueError("min_sigma_rho must be finite and positive")
        self.n_posterior_draws = int(n_posterior_draws)
        self.min_sigma_rho = float(min_sigma_rho)
        self._rng = np.random.default_rng(seed)
        self._revealed = -1
        self.history: list[dict] = []

    def step(self, k: int) -> dict:
        """Reveal frames through k, update the posterior once, and forecast the future."""
        if (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or k <= self._revealed
            or k >= self.t_h.size
        ):
            raise ValueError(
                f"step index {k!r} is invalid (currently revealed {self._revealed})"
            )
        for index in range(self._revealed + 1, int(k) + 1):
            self._stream.reveal(index)
        self._revealed = int(k)

        observed_radius = np.array(
            [float(self._stream.get(index)[0]) for index in range(k + 1)],
            dtype=float,
        )
        fit = fit_adaptive_decelerating_parameters(
            self.t_h[: k + 1],
            observed_radius,
            self.sigma_core_px[: k + 1],
            self.prior_log_parameters_px,
            self.prior_sd_log,
            prior_cov_log=self.prior_cov_log,
            prior_temperature=self.prior_temperature,
            min_sigma_rho=self.min_sigma_rho,
        )

        speed_norm = float(np.exp(fit.parameters[0]))
        tau_h = float(np.exp(fit.parameters[1]))
        t10 = None
        t10_censored = True
        t10_status = "asymptote_below_threshold"
        if speed_norm * tau_h > 0.10:
            candidate_t10 = float(
                -tau_h * np.log1p(-0.10 / (speed_norm * tau_h))
            )
            if np.isfinite(candidate_t10) and candidate_t10 <= float(self.t_h[-1] - self.t_h[0]):
                t10 = candidate_t10
                t10_censored = False
                t10_status = "detected_within_horizon"
            else:
                t10_status = "right_censored"
        current_rho = float(observed_radius[-1] / self.r0_px)
        future_t = self.t_h[k + 1 :]
        if future_t.size:
            lower = np.array([_LOG_SPEED_NORM_BOUNDS[0], _TAU_BOUNDS[0]])
            upper = np.array([_LOG_SPEED_NORM_BOUNDS[1], _TAU_BOUNDS[1]])
            draws = self._rng.multivariate_normal(
                fit.parameters,
                fit.covariance_log + 1e-10 * np.eye(2),
                size=self.n_posterior_draws,
                check_valid="ignore",
            )
            draws = _reflect_to_bounds(draws, lower, upper)
            predictions = np.empty((self.n_posterior_draws, future_t.size), dtype=float)
            t_now = float(self.t_h[k] - self.t_h[0])
            future_rel = future_t - self.t_h[0]
            for index, parameters in enumerate(draws):
                full_future = decelerating_radius(
                    future_rel, float(parameters[0]), float(parameters[1])
                )
                at_origin = decelerating_radius(
                    np.array([t_now]), float(parameters[0]), float(parameters[1])
                )[0]
                predictions[index] = current_rho + full_future - at_origin
            mean = np.median(predictions, axis=0)
            lower90, upper90 = np.quantile(predictions, [0.05, 0.95], axis=0)
        else:
            mean = lower90 = upper90 = np.array([], dtype=float)

        parameter_sd = np.sqrt(np.maximum(np.diag(fit.covariance_log), 0.0))
        correlation = fit.covariance_log / np.outer(
            np.maximum(parameter_sd, 1e-12), np.maximum(parameter_sd, 1e-12)
        )
        record = {
            "origin_index": int(k),
            "origin_t_h": float(self.t_h[k]),
            "n_revealed_frames": int(k + 1),
            "initial_radius_px": self.r0_px,
            "current_radius_px": float(observed_radius[-1]),
            "current_rho_core": current_rho,
            "log_speed_norm_per_h": float(fit.parameters[0]),
            "speed_norm_per_h": speed_norm,
            "speed_px_per_h": float(speed_norm * self.r0_px),
            "log_tau_dec_h": float(fit.parameters[1]),
            "tau_dec_h": tau_h,
            "t10_h": t10,
            "t10_censored": t10_censored,
            "t10_status": t10_status,
            "parameter_sd_log": parameter_sd.tolist(),
            "data_sd_log": fit.data_sd_log.tolist(),
            "parameter_corr": correlation.tolist(),
            "speed_identifiable": fit.data_identifiable[0],
            "tau_identifiable": fit.data_identifiable[1],
            "speed_status": fit.parameter_status[0],
            "tau_status": fit.parameter_status[1],
            "data_fim_rank": fit.data_rank,
            "data_fim_condition_number": fit.data_condition_number,
            "at_bound": fit.at_bound,
            "converged": fit.converged,
            "objective": fit.objective,
            "prior_temperature": self.prior_temperature,
            "n_observations": fit.n_observations,
            "future_t_h": future_t.tolist(),
            "rho_core_mean": mean.tolist(),
            "rho_core_parameter_lo90": lower90.tolist(),
            "rho_core_parameter_hi90": upper90.tolist(),
            "interval_type": "local_parameter_posterior_only_not_calibrated",
        }
        self.history.append(record)
        return record
