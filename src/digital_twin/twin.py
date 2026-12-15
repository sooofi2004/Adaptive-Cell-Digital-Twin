"""Sequential digital twin: chronological replay, POD-EnKF state and parameter updates.

A ``ReplayStream`` reveals historical frames in time order and refuses access
to frames that have not been revealed, so the assimilator cannot see the
future. The twin keeps an ensemble of augmented states
z = [POD coefficients, log D, log r, log K] and alternates forecast and
analysis steps.

Two state representations are available. ``reduced_only=True`` is the plain
POD-EnKF: each member's field is ū + Φa, so anything outside the POD span is
lost at every step. By default each member instead carries its full field u;
the analysis corrects only its POD-resolved part (u += Φ Δa) and the
parameters, while observations are predicted from the full field. On MDCK the
POD basis built from other experiments leaves a held-out reconstruction error
larger than the one-frame model error, which is why the default keeps it.

Parameters are static but uncertain: their ensemble spread shrinks as
evidence arrives; a small random-walk jitter only guards against
ensemble collapse and is not a claim that biology changes over time.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .assimilation import _apply_inverse, analysis, information_gain, predicted_covariance_reduction
from .pod import POD

# propagate(fields (N, ny, nx), phis (N, 3), n_frames) -> (N, n_frames, ny, nx)
Propagator = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


class FutureAccessError(RuntimeError):
    pass


class ReplayStream:
    """Reveals frames of one experiment strictly in chronological order."""

    def __init__(self, frames: np.ndarray):
        frames = np.asarray(frames)
        if frames.ndim < 1 or frames.shape[0] == 0:
            raise ValueError("frames must have a non-empty time axis")
        # Own an immutable-in-practice snapshot: callers must not be able to mutate
        # unrevealed observations after the replay stream has been constructed.
        self._frames = frames.copy()
        self._revealed = -1

    @property
    def n_frames(self) -> int:
        return self._frames.shape[0]

    @staticmethod
    def _validate_index(k: int, n_frames: int) -> int:
        # Python and NumPy both accept negative indices, which would otherwise let
        # get(-1) expose the final (future) frame before it has been revealed.
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
            raise TypeError("frame index must be an integer")
        k = int(k)
        if k < 0 or k >= n_frames:
            raise IndexError(f"frame index {k} outside valid range [0, {n_frames})")
        return k

    def reveal(self, k: int) -> np.ndarray:
        k = self._validate_index(k, self.n_frames)
        if k < self._revealed:
            raise ValueError(f"frame {k} already passed (revealed up to {self._revealed})")
        self._revealed = k
        return self._frames[k].copy()

    def get(self, k: int) -> np.ndarray:
        k = self._validate_index(k, self.n_frames)
        if k > self._revealed:
            raise FutureAccessError(f"frame {k} requested before reveal (now {self._revealed})")
        return self._frames[k].copy()


@functools.lru_cache(maxsize=8)
def _batched(simulate):
    # One compiled ensemble simulator per simulate function: building a new jit object for
    # every twin would recompile it for every forecast length.
    return jax.jit(jax.vmap(simulate, in_axes=(0, 0, None)), static_argnums=2)


def fd_propagator(simulate) -> Propagator:
    """Ensemble propagator from ``physics.fisher_kpp.make_simulator``."""
    batched = _batched(simulate)

    def run(fields, phis, n_frames):
        return np.asarray(batched(jnp.asarray(fields), jnp.asarray(phis), n_frames))

    return run


def operator_propagator(bundle) -> Propagator:
    """Ensemble propagator from a trained DeepONet bundle.

    Direct prediction up to the trained horizon; longer horizons chain direct
    predictions (autoregressive in blocks of the trained horizon).
    """
    from .models import deeponet as don

    H = int(bundle.horizon_frames)
    if H < 1:
        raise ValueError("operator bundle horizon_frames must be positive")
    yy, xx = np.meshgrid(bundle.y_nd, bundle.x_nd, indexing="ij")
    grids = {h: jnp.asarray(np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, h / H)], 1))
             for h in range(1, H + 1)}
    pred = jax.jit(don.predict)

    def run(fields, phis, n_frames):
        fields = np.asarray(fields, dtype=float)
        phis = np.asarray(phis, dtype=float)
        if isinstance(n_frames, (bool, np.bool_)) or not isinstance(
            n_frames, (int, np.integer)
        ):
            raise TypeError("n_frames must be an integer")
        if n_frames < 0:
            raise ValueError("n_frames must be non-negative")
        if fields.ndim != 3 or fields.shape[1:] != bundle.pod.shape \
                or not np.all(np.isfinite(fields)):
            raise ValueError("fields must be a finite ensemble of fields on the operator grid")
        if phis.shape != (fields.shape[0], 3) or not np.all(np.isfinite(phis)):
            raise ValueError("phis must contain three finite log-parameters per ensemble member")
        if n_frames == 0:
            return np.empty((fields.shape[0], 0, *fields.shape[1:]), dtype=float)
        out, cur, done = [], np.maximum(fields, 0.0), 0
        th = jnp.asarray(bundle.theta_scaler(phis))
        while done < n_frames:
            block = min(H, n_frames - done)
            a = jnp.asarray(bundle.coeffs(cur))
            frames = np.stack([np.asarray(pred(bundle.params, a, th, grids[h]))
                               for h in range(1, block + 1)], axis=1)
            if getattr(bundle, "residual", False):  # u = u_k + t̃ N
                u0 = cur.reshape(cur.shape[0], 1, -1) / bundle.scales.density
                frames = u0 + (np.arange(1, block + 1) / H)[None, :, None] * frames
            frames = np.maximum(frames * bundle.scales.density, 0.0).reshape(
                fields.shape[0], block, *fields.shape[1:])
            out.append(frames)
            cur, done = frames[:, -1], done + block
        return np.concatenate(out, axis=1)

    return run


@dataclass(frozen=True)
class TwinConfig:
    n_members: int = 40
    obs_sd: float = 300.0  # observation-error sd, density units
    inflation: float = 1.05
    param_jitter: float = 0.01  # sd of log-parameter random walk per analysis
    state_noise: float = 0.0  # initial POD-coefficient perturbation sd (density units)
    static_unresolved: bool = True  # hybrid update of the part outside the POD span
    state_update: str = "hybrid"  # "hybrid" (EnKF state update) or "insert" (see assimilate)
    seed: int = 0
    # Optional (lower, upper) log-parameter bounds. Members are projected into them after
    # each analysis and random-walk step; None leaves parameters unconstrained.
    param_bounds: tuple | None = None
    record: bool = False  # keep per-analysis diagnostics in DigitalTwin.diagnostics
    # Which log-parameters (D, r, K) the analysis and the random walk may change when
    # parameters are updated; the others stay at their prior draws.
    update_mask: tuple = (True, True, True)

    def __post_init__(self):
        if isinstance(self.n_members, (bool, np.bool_)) or not isinstance(
            self.n_members, (int, np.integer)
        ) or self.n_members < 2:
            raise ValueError("n_members must be an integer of at least two")
        if not np.isfinite(self.obs_sd) or self.obs_sd <= 0:
            raise ValueError("obs_sd must be finite and positive")
        if not np.isfinite(self.inflation) or self.inflation < 1.0:
            raise ValueError("inflation must be finite and at least one")
        for name, value in (("param_jitter", self.param_jitter), ("state_noise", self.state_noise)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.state_update not in {"hybrid", "insert"}:
            raise ValueError("state_update must be 'hybrid' or 'insert'")
        if not isinstance(self.static_unresolved, (bool, np.bool_)) or not isinstance(
            self.record, (bool, np.bool_)
        ):
            raise TypeError("static_unresolved and record must be booleans")
        if len(self.update_mask) != 3 or any(
            not isinstance(value, (bool, np.bool_)) for value in self.update_mask
        ):
            raise ValueError("update_mask must contain exactly three booleans")
        if isinstance(self.seed, (bool, np.bool_)) or not isinstance(
            self.seed, (int, np.integer)
        ) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.param_bounds is not None:
            if len(self.param_bounds) != 2:
                raise ValueError("param_bounds must be a (lower, upper) pair")
            lo, hi = (np.asarray(v, dtype=float) for v in self.param_bounds)
            if lo.shape != (3,) or hi.shape != (3,) or not np.all(np.isfinite(lo)) \
                    or not np.all(np.isfinite(hi)) or np.any(lo >= hi):
                raise ValueError("param_bounds must be finite ordered three-vectors")


class DigitalTwin:
    def __init__(self, propagate: Propagator, pod: POD, prior_mean: np.ndarray,
                 prior_sd: np.ndarray, cfg: TwinConfig, update_params: bool = True,
                 reduced_only: bool = False):
        self.propagate, self.pod, self.cfg = propagate, pod, cfg
        self.prior_mean = np.asarray(prior_mean, dtype=float)
        self.prior_sd = np.asarray(prior_sd, dtype=float)
        if self.prior_mean.shape != (3,) or self.prior_sd.shape != (3,):
            raise ValueError("prior_mean and prior_sd must contain three log-parameters")
        if not np.all(np.isfinite(self.prior_mean)) or not np.all(np.isfinite(self.prior_sd)) \
                or np.any(self.prior_sd < 0):
            raise ValueError("parameter prior means must be finite and SDs finite non-negative")
        if cfg.param_bounds is not None:
            lo, hi = (np.asarray(v, dtype=float) for v in cfg.param_bounds)
            if np.any(self.prior_mean < lo) or np.any(self.prior_mean > hi):
                raise ValueError("prior_mean must lie inside configured parameter bounds")
        if not isinstance(update_params, (bool, np.bool_)) or not isinstance(
            reduced_only, (bool, np.bool_)
        ):
            raise TypeError("update_params and reduced_only must be booleans")
        self.update_params, self.reduced_only = bool(update_params), bool(reduced_only)
        self.rng = np.random.default_rng(cfg.seed)
        self.q = pod.rank
        self.z: np.ndarray | None = None
        self.u: np.ndarray | None = None  # full member fields (default representation)
        self.time = None
        self.diagnostics: list[dict] = []

    def fields(self) -> np.ndarray:
        if self.reduced_only:
            return np.maximum(self.pod.reconstruct(self.z[:, : self.q]), 0.0)
        return np.maximum(self.u, 0.0)

    def phis(self, z=None) -> np.ndarray:
        z = self.z if z is None else z
        return z[:, self.q:]

    def _observe(self, z, u=None) -> np.ndarray:
        """Predicted observations in POD-coefficient space.

        A full observed frame y is reduced to its POD coefficients Φᵀ(y − ū);
        with orthonormal modes, white pixel noise of sd σ stays white with sd σ.
        Assimilating q coefficients instead of all pixels keeps the observation
        operator consistent with the reduced state and avoids the sampling
        noise that thousands of pixel cross-covariances add to the parameter
        update with a small ensemble (seen as divergence and parameter
        collapse in development runs).
        """
        return z[:, : self.q] if self.reduced_only else self.pod.project(u)

    def initialize(self, frame: np.ndarray, k: int) -> None:
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError("initial frame index must be a non-negative integer")
        frame = np.asarray(frame, dtype=float)
        if frame.shape != self.pod.shape or not np.all(np.isfinite(frame)):
            raise ValueError("initial frame must be finite and match the POD field shape")
        n = self.cfg.n_members
        a0 = self.pod.project(frame)
        a = a0 + self.rng.normal(0.0, self.cfg.state_noise, (n, self.q))
        phi = self._sample_prior(n)
        self.z = np.concatenate([np.broadcast_to(a, (n, self.q)), phi], axis=1)
        self.u = frame[None] + self.pod.reconstruct(a - a0) - self.pod.mean.reshape(frame.shape)
        self.time = k

    def _sample_prior(self, n: int) -> np.ndarray:
        """Draw from the parameter prior, truncated to configured physical log-bounds."""
        draws = self.prior_mean + self.prior_sd * self.rng.standard_normal((n, 3))
        if self.cfg.param_bounds is None:
            return draws
        lo, hi = (np.asarray(v, dtype=float) for v in self.cfg.param_bounds)
        # Rejection sampling preserves the specified truncated Gaussian prior; clipping
        # would create point masses at the bounds and distort parameter uncertainty.
        for j in range(3):
            outside = (draws[:, j] < lo[j]) | (draws[:, j] > hi[j])
            attempts = 0
            while np.any(outside) and attempts < 1000:
                count = int(outside.sum())
                draws[outside, j] = self.prior_mean[j] + self.prior_sd[j] * \
                    self.rng.standard_normal(count)
                outside = (draws[:, j] < lo[j]) | (draws[:, j] > hi[j])
                attempts += 1
            if np.any(outside):
                raise RuntimeError(
                    f"could not sample parameter {j} from the configured truncated prior"
                )
        return draws

    def forecast_fields(self, n_frames: int) -> np.ndarray:
        """Ensemble forecast of the next n_frames frames from the current state, (N, n, ny, nx)."""
        if isinstance(n_frames, (bool, np.bool_)) or not isinstance(
            n_frames, (int, np.integer)
        ):
            raise TypeError("n_frames must be a non-negative integer")
        if n_frames < 0:
            raise ValueError("n_frames must be non-negative")
        if n_frames == 0:
            return np.empty((self.cfg.n_members, 0, *self.pod.shape), dtype=float)
        out = np.asarray(self.propagate(self.fields(), self.phis(), int(n_frames)))
        expected = (self.cfg.n_members, int(n_frames), *self.pod.shape)
        if out.shape != expected or not np.all(np.isfinite(out)):
            raise FloatingPointError(f"propagator returned invalid output; expected {expected}")
        return out

    def advance_to(self, k: int) -> np.ndarray:
        """Forecast step to frame k; returns the forecast ensemble fields at k."""
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
            raise TypeError("frame index k must be an integer")
        n = int(k) - self.time
        if n <= 0:
            raise ValueError(f"cannot advance from {self.time} to {k}")
        frames = self.forecast_fields(n)
        self.u = frames[:, -1]
        a = self.pod.project(self.u)
        phi = self.phis()
        if self.update_params and self.cfg.param_jitter > 0:
            step = self.rng.normal(0.0, self.cfg.param_jitter, phi.shape)
            phi = self._bound(phi + step * np.asarray(self.cfg.update_mask, float))
        self.z = np.concatenate([a, phi], axis=1)
        self.time = k
        return frames[:, -1]

    def _bound(self, phi: np.ndarray) -> np.ndarray:
        if self.cfg.param_bounds is None:
            return phi
        lo, hi = self.cfg.param_bounds
        return np.clip(phi, lo, hi)

    def assimilate(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame, dtype=float)
        if frame.shape != self.pod.shape or not np.all(np.isfinite(frame)):
            raise ValueError("assimilation frame must be finite and match the POD field shape")
        y = self.pod.project(frame)
        y_pred = self._observe(self.z, self.u)
        z_new = analysis(self.z, y_pred, y, self.cfg.obs_sd, self.rng, self.cfg.inflation)
        raw_phi = z_new[:, self.q:].copy()
        if not self.update_params:
            z_new[:, self.q:] = self.z[:, self.q:]
        else:
            keep = ~np.asarray(self.cfg.update_mask, bool)
            raw_phi[:, keep] = self.z[:, self.q:][:, keep]
            z_new[:, self.q:] = self._bound(raw_phi)
        if self.cfg.record:
            self.diagnostics.append(self._diagnose(y, y_pred, z_new, raw_phi))
        if not np.all(np.isfinite(z_new)):
            raise FloatingPointError("non-finite analysis state")
        if self.cfg.state_update == "insert":
            # Observed frame replaces the state; the EnKF update is used only for the
            # parameters (their correlation with the predicted coefficients).
            if self.reduced_only:
                raise ValueError("state insertion needs full member fields")
            self.u = np.broadcast_to(frame, self.u.shape).copy()
            z_new[:, : self.q] = y
        elif not self.reduced_only:
            delta = z_new[:, : self.q] - self.z[:, : self.q]
            self.u = self.u + (delta @ self.pod.modes.T).reshape(self.u.shape)
            if self.cfg.static_unresolved:
                self._update_unresolved(frame.ravel())
            z_new[:, : self.q] = self.pod.project(self.u)
        self.z = z_new

    def _diagnose(self, y, y_pred, z_new, raw_phi) -> dict:
        """Filter-consistency diagnostics for one analysis (forecast ensemble before it).

        nis: normalised innovation squared d̄ᵀ (P_yy + R)⁻¹ d̄ / q with P_yy the inflated
        ensemble covariance of the predicted observations; ≈ 1 when forecast spread and
        observation error account for the actual innovations, ≫ 1 when they do not.
        """
        n, q, sd = y_pred.shape[0], self.q, self.cfg.obs_sd
        ya = (y_pred - y_pred.mean(0)) * self.cfg.inflation
        s = ya / (np.sqrt(n - 1) * sd)
        d = (y - y_pred.mean(0)) / sd
        nis = float(_apply_inverse(s, d[None])[0] @ d) / q
        phi_f, phi_a = self.z[:, q:], z_new[:, q:]
        cov_a = np.atleast_2d(np.cov(phi_a.T))
        eig = np.linalg.eigvalsh(cov_a)
        phi_sd = np.sqrt(np.maximum(np.diag(cov_a), 0.0))
        denom = np.outer(phi_sd, phi_sd)
        phi_corr = np.divide(cov_a, denom, out=np.zeros_like(cov_a), where=denom > 0)
        sv = np.linalg.svd(self.z[:, :q] - self.z[:, :q].mean(0), compute_uv=False)
        eff_rank = float(sv.sum() ** 2 / max((sv**2).sum(), 1e-300)) if sv.any() else 0.0
        out = {"time": int(self.time), "nis": nis,
               "innovation_rms": float(np.sqrt(np.mean((y - y_pred.mean(0)) ** 2))),
               "pred_spread_rms": float(np.sqrt(np.mean(ya**2))), "obs_sd": float(sd),
               "phi_mean": phi_a.mean(0).tolist(), "phi_sd_forecast": phi_f.std(0, ddof=1).tolist(),
               "phi_sd_analysis": phi_a.std(0, ddof=1).tolist(),
               "phi_raw_min": raw_phi.min(0).tolist(), "phi_raw_max": raw_phi.max(0).tolist(),
               "phi_increment": (phi_a.mean(0) - phi_f.mean(0)).tolist(),
               "phi_cov_eigenvalues": eig.tolist(), "phi_cov_psd": bool(eig.min() > -1e-12),
               "phi_corr": phi_corr.tolist(), "state_effective_rank": eff_rank}
        if self.cfg.param_bounds is not None:
            lo, hi = self.cfg.param_bounds
            out["members_outside_before_projection"] = int(
                np.sum(np.any((raw_phi < lo) | (raw_phi > hi), 1)))
        return out

    def _update_unresolved(self, y: np.ndarray) -> None:
        """Static Kalman update of the component outside the POD span.

        The ensemble covariance (rank ≤ N−1) cannot represent errors outside the
        POD span, so they would never be corrected. Here each pixel's unresolved
        component gets a scalar update with gain σ_u² / (σ_u² + σ_o²), where the
        background variance σ_u² is estimated from the current innovations
        (E[d⊥²] = σ_u² + σ_o²). Perturbed observations keep the analysis spread
        consistent.
        """
        n = self.u.shape[0]
        flat = self.u.reshape(n, -1)
        sd = self.cfg.obs_sd
        d = y + self.rng.normal(0.0, sd, flat.shape) - flat
        d_perp = d - (d @ self.pod.modes) @ self.pod.modes.T
        # projection removes q/n_pix of the noise variance; neglected (q << n_pix)
        var_b = max(float(np.mean(d_perp**2)) - sd**2, 0.0)
        gain = var_b / (var_b + sd**2)
        self.u = (flat + gain * d_perp).reshape(self.u.shape)

    def expected_gain(self, lookahead: int, which: str) -> np.ndarray:
        """Expected log-det covariance reduction from observing each of the next frames.

        which = "params" (identifiability-aware) or "state" (uncertainty-driven,
        POD coefficients). Uses the forecast ensemble only; no data are read.
        """
        frames = self.forecast_fields(lookahead)
        if which not in ("params", "state"):
            raise ValueError(f"unknown gain type {which!r}")
        gains = []
        for j in range(lookahead):
            z = np.concatenate([self.pod.project(frames[:, j]), self.phis()], axis=1)
            y = self._observe(z, frames[:, j])
            if which == "params":
                gains.append(predicted_covariance_reduction(z, y, self.cfg.obs_sd,
                                                            slice(self.q, None)))
            else:
                gains.append(information_gain(y, self.cfg.obs_sd))
        return np.asarray(gains)
