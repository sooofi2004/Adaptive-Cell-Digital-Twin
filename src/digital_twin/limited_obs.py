"""Limited-observation benchmark and a reduced-rank Kalman twin (Track A, Phase 7).

Measurement process
-------------------
The full MDCK frame d_k is the hidden truth. An estimator receives only
y_k = d_k[idx_k] + ε_k, where idx_k is the pixel set of the observation setting
(random pixels re-drawn at every observation time, or fixed sensor rows) and
ε_k ~ N(0, σ_add²) is simulated instrument noise. Observations exist only at
frames k ≡ 0 (mod every). Masks and noise are drawn from
``np.random.default_rng([seed, experiment, frame, tag])``, so every method sees
the same observations, independent of which origin or method asks.

``ObservationStream`` reveals observations in chronological order and refuses
any request beyond the revealed frame, and never exposes the full frame.

Prior ("climatology") from training experiments only
-----------------------------------------------------
m_t: mean over training experiments of frame t. Deviations d_j[t] − m_t of the
training frames give an orthonormal basis Φ (rank r), coefficient variances λ,
and a per-pixel variance s of the part outside span(Φ).

Static reconstruction (no memory)
---------------------------------
Bayesian estimate of the field at one time from that time's observations only:
prior N(m_t, Φ diag(λ) Φᵀ + diag(s)), likelihood N(y, σ²I) with
σ² = σ̂² + σ_add² (σ̂: training noise level). Computed exactly with the
Woodbury identity.

Reduced-rank Kalman twin
------------------------
State x = [u (full field), c (discrepancy coefficients, m), φ_open (open
log-parameters)]. Mean forecast

    u_{k+1} = F(u_k; φ) + Φ_d c_k,     c_{k+1} = μ_c + ρ ⊙ (c_k − μ_c),

with F the padded Fisher–KPP step (or the identity, as an ablation). Error
covariance P = L Ω Lᵀ + blockdiag(diag(d), 0, 0) with L = blockdiag(Φ, I, I):
a low-rank part in (POD coefficients, c, φ_open) and a diagonal part for the
field outside span(Φ). Error dynamics use a persistence tangent model for the
field (over one 20-min frame F is close to the identity) plus the known
couplings: e_a ← e_a + G e_c + Φᵀ S_φ e_φ, with G = Φᵀ Φ_d and S_φ = ∂F/∂φ by
finite differences. Process noise Q_a, q_u, Q_c and the discrepancy model
(Φ_d, μ_c, ρ) come from cross-fitted one-step residuals of the training
experiments. The analysis update of the mean is exact for this covariance
(Woodbury in observation space); the covariance update keeps the low-rank
block exact and the diagonal part per pixel, which keeps both PSD.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .twin import FutureAccessError

Z90 = 1.6448536269514722


# ---------------------------------------------------------------- observations


@dataclass(frozen=True)
class ObsSetting:
    name: str
    pattern: str            # "all" | "random" | "rows"
    fraction: float = 1.0   # random: fraction of pixels per observation time
    row_step: int = 10      # rows: every row_step-th row (offset row_step // 2)
    every: int = 1          # observation interval in frames
    sigma_add: float = 0.0  # simulated instrument noise sd (cells mm⁻²)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("observation setting name must be a non-empty string")
        if self.pattern not in {"all", "random", "rows"}:
            raise ValueError("pattern must be 'all', 'random', or 'rows'")
        for name, value in (("every", self.every), ("row_step", self.row_step)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be a positive integer")
            if value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.pattern == "random" and (
            not np.isfinite(self.fraction) or not 0.0 < self.fraction <= 1.0
        ):
            raise ValueError("random observation fraction must lie in (0, 1]")
        if not np.isfinite(self.sigma_add) or self.sigma_add < 0:
            raise ValueError("sigma_add must be finite and non-negative")

    @staticmethod
    def _shape2(shape) -> tuple[int, int]:
        if len(shape) != 2 or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0
            for v in shape
        ):
            raise ValueError("field shape must contain two positive integer dimensions")
        return int(shape[0]), int(shape[1])

    def observed(self, k: int) -> bool:
        return k % self.every == 0

    def n_obs(self, shape) -> int:
        ny, nx = self._shape2(shape)
        n = ny * nx
        if self.pattern == "all":
            return n
        if self.pattern == "random":
            return max(1, int(round(self.fraction * n)))
        rows = np.arange(self.row_step // 2, ny, self.row_step)
        count = int(rows.size * nx)
        if count < 1:
            raise ValueError("row sampling must include at least one row of pixels")
        return count

    def pixels(self, shape, seed: int, exp: int, k: int) -> np.ndarray:
        """Observed flat pixel indices at frame k; independent of the data."""
        ny, nx = self._shape2(shape)
        n = ny * nx
        if self.pattern == "all":
            return np.arange(n, dtype=int)
        if self.pattern == "random":
            rng = np.random.default_rng([int(seed), int(exp), int(k), 1])
            return np.sort(rng.choice(n, self.n_obs(shape), replace=False))
        rows = np.arange(self.row_step // 2, ny, self.row_step)
        return (rows[:, None] * nx + np.arange(nx)[None, :]).ravel()

    def budget_per_hour(self, shape, dt_h: float) -> float:
        if not np.isfinite(dt_h) or dt_h <= 0:
            raise ValueError("dt_h must be finite and positive")
        return self.n_obs(shape) / (self.every * dt_h)


def settings_from_config(entries: list[dict]) -> list[ObsSetting]:
    """Observation settings from the ``settings`` list of the Phase 7 config."""
    return [ObsSetting(**e) for e in entries]


class ObservationStream:
    """Chronological access to simulated observations of one experiment.

    The full frames stay private; observe(k) returns only pixels selected by the
    observation setting after frame k has been revealed. The stream owns a snapshot
    so external mutation cannot alter unrevealed data.
    """

    def __init__(self, frames: np.ndarray, setting: ObsSetting, seed: int, exp: int):
        frames = np.asarray(frames, dtype=float)
        if frames.ndim != 3 or frames.shape[0] == 0 or min(frames.shape[1:]) <= 0:
            raise ValueError("frames must have shape (time, height, width) with non-empty axes")
        if not np.all(np.isfinite(frames)):
            raise ValueError("frames must contain only finite values")
        if not isinstance(setting, ObsSetting):
            raise TypeError("setting must be an ObsSetting")
        for name, value in (("seed", seed), ("experiment index", exp)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer")
        if seed < 0 or exp < 0:
            raise ValueError("seed and experiment index must be non-negative")
        if setting.n_obs(frames.shape[1:]) < 1:
            raise ValueError("observation setting must select at least one pixel")
        self._frames = frames.copy()
        self.setting, self.seed, self.exp = setting, int(seed), int(exp)
        self.shape = self._frames.shape[1:]
        self.n_frames = self._frames.shape[0]
        self._revealed = -1
        self.requests: list[int] = []

    @staticmethod
    def _validate_index(k: int, n_frames: int) -> int:
        # In particular, reject -1: NumPy would otherwise return the final future frame.
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
            raise TypeError("frame index must be an integer")
        k = int(k)
        if k < 0 or k >= n_frames:
            raise IndexError(f"frame index {k} outside valid range [0, {n_frames})")
        return k

    def reveal(self, k: int) -> None:
        k = self._validate_index(k, self.n_frames)
        if k < self._revealed:
            raise ValueError(f"frame {k} already passed (revealed up to {self._revealed})")
        self._revealed = k

    def observe(self, k: int):
        k = self._validate_index(k, self.n_frames)
        if k > self._revealed:
            raise FutureAccessError(f"observation {k} requested before reveal "
                                    f"(now {self._revealed})")
        self.requests.append(k)
        setting = self.setting
        if not setting.observed(k):
            return None
        idx = setting.pixels(self.shape, self.seed, self.exp, k)
        values = self._frames[k].ravel()[idx].copy()
        if setting.sigma_add > 0:
            values += np.random.default_rng([self.seed, self.exp, k, 2]).normal(
                0.0, setting.sigma_add, idx.size)
        return idx.copy(), values


# ---------------------------------------------------------------- prior


@dataclass(frozen=True)
class Climatology:
    means: np.ndarray      # (T, n) time-specific training mean
    basis: np.ndarray      # (n, r) orthonormal
    lam: np.ndarray        # (r,) coefficient variances
    s_out: np.ndarray      # (n,) variance outside span(basis)

    def prior_var(self) -> np.ndarray:
        return (self.basis**2) @ self.lam + self.s_out


def climatology(train_frames: list[np.ndarray], rank: int) -> Climatology:
    """Time-specific mean and deviation statistics from training experiments only."""
    if not train_frames:
        raise ValueError("at least one training experiment is required")
    arrays = [np.asarray(f, dtype=float) for f in train_frames]
    if any(f.ndim != 3 or f.shape[0] == 0 for f in arrays):
        raise ValueError("each training experiment must have shape (time, height, width)")
    shape = arrays[0].shape
    if any(f.shape != shape for f in arrays):
        raise ValueError("training experiments must share the same time and spatial shape")
    if any(not np.all(np.isfinite(f)) for f in arrays):
        raise ValueError("training experiments must contain only finite values")
    if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)):
        raise TypeError("POD rank must be an integer")
    if rank < 1:
        raise ValueError("POD rank must be positive")
    stack = np.stack([f.reshape(f.shape[0], -1) for f in arrays])
    means = stack.mean(0)
    dev = (stack - means[None]).reshape(-1, stack.shape[-1])
    _, singular, vt = np.linalg.svd(dev, full_matrices=False)
    total = float(np.sum(singular**2))
    if not np.isfinite(total) or total <= np.finfo(float).eps:
        raise ValueError("training experiments have no resolvable between-experiment variation")
    q = min(int(rank), min(vt.shape))
    basis = vt[:q].T
    coef = dev @ basis
    lam = coef.var(0, ddof=1) if coef.shape[0] > 1 else np.zeros(q)
    rest = dev - coef @ basis.T
    s_out = np.maximum(np.mean(rest**2, 0), 1e-6)
    return Climatology(means, basis, lam, s_out)


def _woodbury_parts(U, Om, D):
    """Return (W, M) with W = Uᵀ D⁻¹ U and M = I + Ω W for S = U Ω Uᵀ + diag(D)."""
    Ud = U / D[:, None]
    W = U.T @ Ud
    M = np.eye(Om.shape[0]) + Om @ W
    return Ud, W, M


def _solve_S(v, U, Om, D, Ud, M):
    """S⁻¹ v for S = U Ω Uᵀ + diag(D) (Woodbury, without inverting Ω)."""
    vd = v / D
    return vd - Ud @ np.linalg.solve(M, Om @ (U.T @ vd))


def static_reconstruction(clim: Climatology, t: int, idx: np.ndarray, y: np.ndarray,
                          r_var: float) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and pointwise variance of the field at frame t from (idx, y) only."""
    if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, np.integer)):
        raise TypeError("frame index t must be an integer")
    if t < 0 or t >= clim.means.shape[0]:
        raise IndexError("frame index t is outside the climatology")
    idx = np.asarray(idx)
    y = np.asarray(y, dtype=float)
    n_pix = clim.means.shape[1]
    if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or idx.dtype == np.bool_:
        raise TypeError("observation indices must be a one-dimensional integer array")
    if y.shape != idx.shape or not np.all(np.isfinite(y)):
        raise ValueError("observations must be finite and match the observation indices")
    if idx.size and (idx.min() < 0 or idx.max() >= n_pix):
        raise IndexError("observation index is outside the field")
    if np.unique(idx).size != idx.size:
        raise ValueError("observation indices must be unique")
    if not np.isfinite(r_var) or r_var <= 0:
        raise ValueError("observation variance r_var must be finite and positive")
    m = clim.means[t]
    U = clim.basis[idx]
    Om = np.diag(clim.lam)
    D = clim.s_out[idx] + r_var
    Ud, W, M = _woodbury_parts(U, Om, D)
    w = _solve_S(y - m[idx], U, Om, D, Ud, M)
    z = Om @ (U.T @ w)
    mean = m + clim.basis @ z
    mean[idx] += clim.s_out[idx] * w
    Om_a = Om - Om @ (W - W @ np.linalg.solve(M, Om @ W)) @ Om
    var = (clim.basis @ Om_a * clim.basis).sum(1) + clim.s_out
    diag_sinv = 1.0 / D - np.einsum("ij,jk,ik->i", Ud, np.linalg.solve(M, Om), Ud)
    var[idx] -= clim.s_out[idx] ** 2 * diag_sinv
    return mean, np.maximum(var, 0.0)


# ---------------------------------------------------------------- process model


@dataclass
class ProcessModel:
    """Training-only error model of the one-step forecast (see module docstring)."""

    dynamics: str                 # "fkpp" | "identity"
    Q_a: np.ndarray               # (r, r)
    q_u: np.ndarray               # (n,)
    disc_basis: np.ndarray | None = None   # (n, m)
    mu_c: np.ndarray | None = None
    rho: np.ndarray | None = None
    var_c: np.ndarray | None = None

    @property
    def m(self) -> int:
        return 0 if self.disc_basis is None else self.disc_basis.shape[1]


def one_step_residuals(sim, frames: np.ndarray, phi: np.ndarray, dynamics: str) -> np.ndarray:
    """d[k+1] − F(d[k]) for k = 0..T−2, flattened (T−1, n)."""
    frames = np.asarray(frames, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if dynamics not in {"identity", "fkpp"}:
        raise ValueError("dynamics must be 'identity' or 'fkpp'")
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError("frames must contain at least two 2-D observations")
    if not np.all(np.isfinite(frames)) or not np.all(np.isfinite(phi)):
        raise ValueError("frames and parameters must be finite")
    if dynamics == "identity":
        nxt = frames[:-1]
    else:
        nxt = np.stack([np.asarray(sim(frames[k], phi, 1))[0]
                        for k in range(frames.shape[0] - 1)])
    return (frames[1:] - nxt).reshape(frames.shape[0] - 1, -1)


def process_model(residuals: list[np.ndarray], basis: np.ndarray, dynamics: str,
                  n_disc: int = 0) -> ProcessModel:
    """Estimate a training-only error model; zero-variance AR directions get rho=0."""
    if dynamics not in {"identity", "fkpp"}:
        raise ValueError("dynamics must be 'identity' or 'fkpp'")
    if not residuals:
        raise ValueError("at least one residual series is required")
    series = [np.asarray(r, dtype=float) for r in residuals]
    if any(r.ndim != 2 or r.shape[0] < 1 for r in series):
        raise ValueError("each residual series must have shape (time, pixels) with time >= 1")
    n_pix = series[0].shape[1]
    if n_pix < 1 or any(r.shape[1] != n_pix for r in series):
        raise ValueError("all residual series must have the same non-zero pixel dimension")
    if any(not np.all(np.isfinite(r)) for r in series):
        raise ValueError("residual series must contain only finite values")
    B = np.asarray(basis, dtype=float)
    if B.ndim != 2 or B.shape[0] != n_pix or not np.all(np.isfinite(B)):
        raise ValueError("basis must have shape (pixels, rank) and be finite")
    if not np.allclose(B.T @ B, np.eye(B.shape[1]), atol=1e-6):
        raise ValueError("basis columns must be orthonormal")
    if isinstance(n_disc, (bool, np.bool_)) or not isinstance(n_disc, (int, np.integer)):
        raise TypeError("n_disc must be a non-negative integer")
    if n_disc < 0 or n_disc > min(sum(r.shape[0] for r in series), n_pix):
        raise ValueError("n_disc exceeds the available residual rank")
    R = np.concatenate(series)
    if n_disc:
        _, _, vt = np.linalg.svd(R, full_matrices=False)
        Pd = vt[:n_disc].T
        cs = [r @ Pd for r in series]
        c_all = np.concatenate(cs)
        mu = c_all.mean(0)
        var = c_all.var(0)
        # The AR(1) fit is in discrepancy-coefficient space (n_disc), not
        # pixel space. Using the full residual series here broadcasts the
        # coefficient mean against every pixel and estimates the wrong model.
        num = sum(((c[1:] - mu) * (c[:-1] - mu)).sum(0) for c in cs)
        den = sum(((c[:-1] - mu) ** 2).sum(0) for c in cs)
        rho = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-14)
        rho = np.clip(rho, 0.0, 0.99)
        R = R - (c_all @ Pd.T)
    else:
        Pd = mu = rho = var = None
    qa = R @ B
    Q_a = qa.T @ qa / R.shape[0]
    Q_a = 0.5 * (Q_a + Q_a.T)
    q_u = np.maximum(np.mean((R - qa @ B.T) ** 2, 0), 1e-6)
    return ProcessModel(dynamics, Q_a, q_u, Pd, mu, rho, var)


# ---------------------------------------------------------------- Kalman twin


@dataclass
class KFConfig:
    open_params: tuple[bool, bool, bool] = (False, False, False)
    use_process_noise: bool = True
    param_prior_sd: np.ndarray | None = None      # (3,) log-parameter prior SD
    param_bounds: tuple[np.ndarray, np.ndarray] | None = None
    fd_step: float = 0.01
    # Optional orthonormal basis of allowed parameter-update directions (3, rank).
    # In this mode the full three-dimensional prior covariance is retained, while
    # parameter-mean updates and posterior information are restricted to this span.
    parameter_basis: np.ndarray | None = None

    def __post_init__(self):
        if len(self.open_params) != 3 or any(not isinstance(v, (bool, np.bool_))
                                             for v in self.open_params):
            raise ValueError("open_params must contain exactly three booleans")
        if not isinstance(self.use_process_noise, (bool, np.bool_)):
            raise TypeError("use_process_noise must be boolean")
        if not np.isfinite(self.fd_step) or self.fd_step <= 0:
            raise ValueError("fd_step must be finite and positive")
        if self.parameter_basis is not None:
            basis = np.asarray(self.parameter_basis, dtype=float)
            if basis.ndim != 2 or basis.shape[0] != 3 or basis.shape[1] > 3 \
                    or not np.all(np.isfinite(basis)):
                raise ValueError("parameter_basis must have shape (3, rank<=3) and be finite")
            if basis.shape[1] and not np.allclose(
                basis.T @ basis, np.eye(basis.shape[1]), atol=1e-8
            ):
                raise ValueError("parameter_basis columns must be orthonormal")
            if any(self.open_params):
                raise ValueError("open_params and parameter_basis are mutually exclusive")
        if self.param_prior_sd is not None:
            sd = np.asarray(self.param_prior_sd, dtype=float)
            if sd.shape != (3,) or not np.all(np.isfinite(sd)) or np.any(sd <= 0):
                raise ValueError("param_prior_sd must contain three finite positive values")
        if self.param_bounds is not None:
            if len(self.param_bounds) != 2:
                raise ValueError("param_bounds must be a (lower, upper) pair")
            lo, hi = (np.asarray(v, dtype=float) for v in self.param_bounds)
            if lo.shape != (3,) or hi.shape != (3,) or not np.all(np.isfinite(lo)) \
                    or not np.all(np.isfinite(hi)) or np.any(lo >= hi):
                raise ValueError("param_bounds must be finite ordered three-vectors")


@dataclass
class KalmanTwin:
    sim: object
    clim: Climatology
    pm: ProcessModel
    phi0: np.ndarray              # (3,) log-parameters (prior mean)
    r_var: float                  # observation error variance
    shape: tuple                  # field shape (ny, nx)
    cfg: KFConfig = field(default_factory=KFConfig)
    diagnostics: list = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.cfg, KFConfig):
            raise TypeError("cfg must be a KFConfig instance")
        if self.pm.dynamics not in {"identity", "fkpp"}:
            raise ValueError("process dynamics must be 'identity' or 'fkpp'")
        if self.pm.dynamics == "fkpp" and not callable(self.sim):
            raise TypeError("sim must be callable for Fisher-KPP dynamics")
        raw_shape = tuple(self.shape)
        if len(raw_shape) != 2 or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0
            for v in raw_shape
        ):
            raise ValueError("shape must contain two positive integer spatial dimensions")
        self.shape = tuple(int(v) for v in raw_shape)
        self.phi0 = np.asarray(self.phi0, dtype=float)
        n_pix = int(np.prod(self.shape))
        clim_means = np.asarray(self.clim.means, dtype=float)
        clim_basis = np.asarray(self.clim.basis, dtype=float)
        clim_lam = np.asarray(self.clim.lam, dtype=float)
        clim_s_out = np.asarray(self.clim.s_out, dtype=float)
        if clim_means.ndim != 2 or clim_means.shape[1] != n_pix:
            raise ValueError("climatology mean shape is incompatible with the field shape")
        if clim_basis.ndim != 2 or clim_basis.shape[0] != n_pix:
            raise ValueError("climatology basis shape is incompatible with the field shape")
        r = clim_basis.shape[1]
        if r < 1:
            raise ValueError("climatology must contain at least one POD mode")
        if clim_means.shape[0] < 1:
            raise ValueError("climatology must contain at least one time point")
        if clim_lam.shape != (r,) or clim_s_out.shape != (n_pix,):
            raise ValueError("climatology variance shapes are inconsistent with its basis")
        if not all(np.all(np.isfinite(x)) for x in
                   (clim_means, clim_basis, clim_lam, clim_s_out)):
            raise ValueError("climatology arrays must be finite")
        if np.any(clim_lam < 0) or np.any(clim_s_out < 0):
            raise ValueError("climatology variances must be non-negative")
        if not np.allclose(clim_basis.T @ clim_basis, np.eye(r), atol=1e-6):
            raise ValueError("climatology basis columns must be orthonormal")
        if self.phi0.shape != (3,) or not np.all(np.isfinite(self.phi0)):
            raise ValueError("phi0 must contain three finite log-parameters")
        if not np.isfinite(self.r_var) or self.r_var <= 0:
            raise ValueError("r_var must be finite and positive")
        self.pm.Q_a = np.asarray(self.pm.Q_a, dtype=float)
        self.pm.q_u = np.asarray(self.pm.q_u, dtype=float)
        if self.pm.Q_a.shape != (r, r) or self.pm.q_u.shape != (n_pix,):
            raise ValueError("process-noise shapes are incompatible with the field and POD")
        if not np.all(np.isfinite(self.pm.Q_a)) or not np.all(np.isfinite(self.pm.q_u)) \
                or np.any(self.pm.q_u < 0):
            raise ValueError("process-noise values must be finite with non-negative variances")
        self.pm.Q_a = 0.5 * (self.pm.Q_a + self.pm.Q_a.T)
        q_eigenvalues = np.linalg.eigvalsh(self.pm.Q_a)
        q_scale = max(float(np.max(np.abs(q_eigenvalues))), np.finfo(float).tiny)
        if q_eigenvalues[0] < -1e-8 * q_scale:
            raise ValueError("POD process-noise covariance must be positive semidefinite")
        if self.pm.m:
            self.pm.disc_basis = np.asarray(self.pm.disc_basis, dtype=float)
            self.pm.mu_c = np.asarray(self.pm.mu_c, dtype=float)
            self.pm.rho = np.asarray(self.pm.rho, dtype=float)
            self.pm.var_c = np.asarray(self.pm.var_c, dtype=float)
            if self.pm.disc_basis.shape != (n_pix, self.pm.m) \
                    or self.pm.mu_c.shape != (self.pm.m,) \
                    or self.pm.rho.shape != (self.pm.m,) or self.pm.var_c.shape != (self.pm.m,):
                raise ValueError("discrepancy model shapes are inconsistent")
            if not all(np.all(np.isfinite(x)) for x in
                       (self.pm.disc_basis, self.pm.mu_c, self.pm.rho, self.pm.var_c)):
                raise ValueError("discrepancy model must be finite")
            if not np.allclose(
                self.pm.disc_basis.T @ self.pm.disc_basis,
                np.eye(self.pm.m), atol=1e-6
            ):
                raise ValueError("discrepancy basis columns must be orthonormal")
            if np.any(np.abs(self.pm.rho) >= 1.0) or np.any(self.pm.var_c < 0):
                raise ValueError(
                    "discrepancy AR coefficients must be stable and variances non-negative"
                )
        self.clim = Climatology(clim_means, clim_basis, clim_lam, clim_s_out)
        self.subspace_mode = self.cfg.parameter_basis is not None
        needs_parameter_prior = self.subspace_mode or any(self.cfg.open_params)
        if needs_parameter_prior and self.cfg.param_prior_sd is None:
            raise ValueError("param_prior_sd is required when parameter updates are enabled")
        if self.cfg.param_bounds is not None:
            lo, hi = (np.asarray(v, dtype=float) for v in self.cfg.param_bounds)
            if np.any(self.phi0 < lo) or np.any(self.phi0 > hi):
                raise ValueError("phi0 must lie inside the configured parameter bounds")
        if self.subspace_mode:
            basis = np.asarray(self.cfg.parameter_basis, dtype=float)
            if basis.ndim != 2 or basis.shape[0] != 3 or basis.shape[1] > 3 \
                    or not np.all(np.isfinite(basis)):
                raise ValueError("parameter_basis must have shape (3, rank), rank <= 3")
            if basis.shape[1] and not np.allclose(
                    basis.T @ basis, np.eye(basis.shape[1]), atol=1e-8):
                raise ValueError("parameter_basis columns must be orthonormal")
            # Complete the selected orthonormal directions to an orthogonal 3x3
            # transform. Filter coordinates are eta = Q.T @ ((phi - phi0) / prior_sd).
            # Only the first q coordinates are updated; the complement remains frozen.
            self.parameter_transform, _ = np.linalg.qr(
                np.column_stack([basis, np.eye(3)]), mode="complete")
            self.active_rank = basis.shape[1]
            self.open = np.arange(3)
            p = 3
        else:
            self.open = np.flatnonzero(self.cfg.open_params)
            self.parameter_basis = np.eye(3)[:, self.open]
            self.parameter_transform = np.eye(3)
            self.active_rank = len(self.open)
            p = len(self.open)
        r, m = self.clim.basis.shape[1], self.pm.m
        self.r, self.m, self.p = r, m, p
        self.G = (self.clim.basis.T @ self.pm.disc_basis) if m else np.zeros((r, 0))
        self.s_cap = self.clim.s_out.copy()

    # state ---------------------------------------------------------------
    def initialize(self, t: int = 0) -> None:
        if isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, np.integer)):
            raise TypeError("initial frame t must be an integer")
        if t < 0 or t >= self.clim.means.shape[0]:
            raise IndexError("initial frame t is outside the training climatology")
        r, m, p = self.r, self.m, self.p
        self.u = self.clim.means[t].copy()
        self.c = self.pm.mu_c.copy() if m else np.zeros(0)
        self.phi = np.asarray(self.phi0, dtype=float).copy()
        if self.subspace_mode:
            self.param_coords = np.zeros(3, dtype=float)
        Om = np.zeros((r + m + p, r + m + p))
        Om[:r, :r] = np.diag(self.clim.lam)
        if m:
            Om[r:r + m, r:r + m] = np.diag(self.pm.var_c)
        if p:
            if self.subspace_mode:
                # Unit prior covariance in the whitened orthogonal parameter coordinates.
                Om[r + m:, r + m:] = np.eye(3)
            else:
                Om[r + m:, r + m:] = np.diag(self.cfg.param_prior_sd[self.open] ** 2)
        self.Om = Om
        self.d = self.clim.s_out.copy()
        self.k = t

    def _step_mean(self, u, c, phi):
        if self.pm.dynamics == "identity":
            nxt = u.copy()
        else:
            nxt = np.asarray(self.sim(u.reshape(self.shape), phi, 1))[0].ravel()
        if self.m:
            nxt = nxt + self.pm.disc_basis @ c
            c = self.pm.mu_c + self.pm.rho * (c - self.pm.mu_c)
        return np.maximum(nxt, 0.0), c

    def _sensitivity(self, u, phi):
        """Φᵀ ∂F/∂φ_i, using bound-aware finite differences in log-parameter space."""
        if self.pm.dynamics == "identity":
            n_cols = 3 if self.subspace_mode else len(self.open)
            return np.zeros((self.r, n_cols))
        shape = self.shape
        phi = np.asarray(phi, dtype=float)
        base = np.asarray(self.sim(u.reshape(shape), phi, 1))[0].ravel()
        cols = []
        params = range(3) if self.subspace_mode else self.open
        bounds = self.cfg.param_bounds
        lo, hi = (bounds if bounds is not None else
                  (np.full(3, -np.inf), np.full(3, np.inf)))
        for i in params:
            step = min(self.cfg.fd_step, max((hi[i] - lo[i]) / 2.0, 0.0))
            can_forward = phi[i] + step <= hi[i]
            can_backward = phi[i] - step >= lo[i]
            if can_forward and can_backward:
                plus, minus = phi.copy(), phi.copy()
                plus[i] += step
                minus[i] -= step
                fp = np.asarray(self.sim(u.reshape(shape), plus, 1))[0].ravel()
                fm = np.asarray(self.sim(u.reshape(shape), minus, 1))[0].ravel()
                cols.append((fp - fm) / (2.0 * step))
            elif can_forward:
                plus = phi.copy()
                plus[i] += step
                fp = np.asarray(self.sim(u.reshape(shape), plus, 1))[0].ravel()
                cols.append((fp - base) / step)
            elif can_backward:
                minus = phi.copy()
                minus[i] -= step
                fm = np.asarray(self.sim(u.reshape(shape), minus, 1))[0].ravel()
                cols.append((base - fm) / step)
            else:
                cols.append(np.zeros_like(base))
        if not cols:
            return np.zeros((self.r, 0))
        jac_phi = self.clim.basis.T @ np.stack(cols, 1)
        if self.subspace_mode:
            sd = np.asarray(self.cfg.param_prior_sd, dtype=float)
            jac_eta = jac_phi @ (sd[:, None] * self.parameter_transform)
            jac_eta[:, self.active_rank:] = 0.0
            return jac_eta
        return jac_phi

    def _propagate_cov(self, Om, d, u, phi):
        r, m, p = self.r, self.m, self.p
        A = np.eye(r + m + p)
        if m:
            A[:r, r:r + m] = self.G
            A[r:r + m, r:r + m] = np.diag(self.pm.rho)
        if p:
            A[:r, r + m:] = self._sensitivity(u, phi)
        Om = A @ Om @ A.T
        if self.cfg.use_process_noise:
            Om[:r, :r] += self.pm.Q_a
            if m:
                Om[r:r + m, r:r + m] += np.diag((1 - self.pm.rho**2) * self.pm.var_c)
            d = np.minimum(d + self.pm.q_u, self.s_cap)
        return 0.5 * (Om + Om.T), d

    def forecast_step(self) -> None:
        self.Om, self.d = self._propagate_cov(self.Om, self.d, self.u, self.phi)
        self.u, self.c = self._step_mean(self.u, self.c, self.phi)
        self.k += 1

    def assimilate(self, idx: np.ndarray, y: np.ndarray) -> None:
        idx = np.asarray(idx)
        y = np.asarray(y, dtype=float)
        if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or idx.dtype == np.bool_:
            raise TypeError("observation indices must be a one-dimensional integer array")
        if idx.size == 0 or y.shape != idx.shape or not np.all(np.isfinite(y)):
            raise ValueError("assimilation requires finite observations matching non-empty indices")
        if idx.min() < 0 or idx.max() >= int(np.prod(self.shape)):
            raise IndexError("observation index is outside the field")
        if np.unique(idx).size != idx.size:
            raise ValueError("observation indices must be unique")
        r, m, p = self.r, self.m, self.p
        U = np.zeros((idx.size, r + m + p))
        U[:, :r] = self.clim.basis[idx]
        D = self.d[idx] + self.r_var
        Ud, W, M = _woodbury_parts(U, self.Om, D)
        innov = y - self.u[idx]
        s_diag = np.einsum("ij,jk,ik->i", U, self.Om, U) + D
        w = _solve_S(innov, U, self.Om, D, Ud, M)
        z = self.Om @ (U.T @ w)
        self.u = self.u + self.clim.basis @ z[:r]
        self.u[idx] += self.d[idx] * w
        self.u = np.maximum(self.u, 0.0)
        if m:
            self.c = self.c + z[r:r + m]
        if p:
            if self.subspace_mode:
                delta_coords = np.zeros(3, dtype=float)
                delta_coords[:self.active_rank] = z[r + m:r + m + self.active_rank]
                sd = np.asarray(self.cfg.param_prior_sd, dtype=float)
                delta_phi = sd * (self.parameter_transform @ delta_coords)
                if self.cfg.param_bounds is not None:
                    lo, hi = self.cfg.param_bounds
                    alpha = 1.0
                    for i, step in enumerate(delta_phi):
                        if step > 0:
                            alpha = min(alpha, max(0.0, (hi[i] - self.phi[i]) / step))
                        elif step < 0:
                            alpha = min(alpha, max(0.0, (lo[i] - self.phi[i]) / step))
                    delta_coords *= alpha
                    delta_phi *= alpha
                self.param_coords += delta_coords
                self.phi = self.phi0 + sd * (self.parameter_transform @ self.param_coords)
            else:
                raw = self.phi[self.open] + z[r + m:]
                if self.cfg.param_bounds is not None:
                    lo, hi = self.cfg.param_bounds
                    raw = np.clip(raw, lo[self.open], hi[self.open])
                self.phi = self.phi.copy()
                self.phi[self.open] = raw
        MinvOm = np.linalg.solve(M, self.Om)
        Om_a = self.Om - self.Om @ (W - W @ MinvOm @ W) @ self.Om
        self.Om = 0.5 * (Om_a + Om_a.T)
        diag_sinv = 1.0 / D - np.einsum("ij,jk,ik->i", Ud, MinvOm, Ud)
        self.d[idx] = np.maximum(self.d[idx] - self.d[idx] ** 2 * diag_sinv, 1e-9)
        ev = np.linalg.eigvalsh(self.Om)
        self.diagnostics.append({
            "k": self.k, "n_obs": int(idx.size),
            "nis": float(innov @ w / idx.size),
            "innovation_rms": float(np.sqrt(np.mean(innov**2))),
            "pred_sd_rms": float(np.sqrt(np.mean(s_diag))),
            "omega_min_eig": float(ev.min()), "omega_max_eig": float(ev.max()),
            "phi": self.phi.tolist(),
            "phi_sd": ((
                np.sqrt(np.diag(
                    np.diag(np.asarray(self.cfg.param_prior_sd, float))
                    @ self.parameter_transform
                    @ self.Om[r + m:, r + m:]
                    @ self.parameter_transform.T
                    @ np.diag(np.asarray(self.cfg.param_prior_sd, float))
                )).tolist() if self.subspace_mode else
                np.sqrt(np.diag(self.Om)[r + m:]).tolist()
            ) if p else []),
            "c": self.c.tolist()})

    def field_var(self, Om=None, d=None) -> np.ndarray:
        Om = self.Om if Om is None else Om
        d = self.d if d is None else d
        B = self.clim.basis
        return (B @ Om[:self.r, :self.r] * B).sum(1) + d

    def forecast(self, n_frames: int):
        """Mean and pointwise variance of the field for the next n_frames (no analysis)."""
        if isinstance(n_frames, (bool, np.bool_)) or not isinstance(n_frames, (int, np.integer)):
            raise TypeError("n_frames must be a non-negative integer")
        if n_frames < 0:
            raise ValueError("n_frames must be non-negative")
        u, c, Om, d = self.u.copy(), self.c.copy(), self.Om.copy(), self.d.copy()
        if n_frames == 0:
            empty = np.empty((0, u.size), dtype=float)
            return empty, empty.copy()
        means, vars_ = [], []
        for _ in range(n_frames):
            Om, d = self._propagate_cov(Om, d, u, self.phi)
            u, c = self._step_mean(u, c, self.phi)
            means.append(u)
            vars_.append(self.field_var(Om, d))
        return np.stack(means), np.stack(vars_)

    def run(self, stream: ObservationStream, origins):
        """Assimilate chronologically and forecast from each validated origin."""
        origins = list(origins)
        if not origins:
            raise ValueError("at least one forecast origin is required")
        if any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
               for k in origins):
            raise TypeError("forecast origins must be integer frame indices")
        origins = sorted(set(int(k) for k in origins))
        if origins[0] < 0 or origins[-1] >= stream.n_frames:
            raise IndexError("forecast origin lies outside the observation stream")
        last = stream.n_frames - 1
        self.initialize(0)
        out = {}
        for k in range(origins[-1] + 1):
            if k > 0:
                self.forecast_step()
            stream.reveal(k)
            observation = stream.observe(k)
            if observation is not None:
                self.assimilate(*observation)
            if k in origins:
                mean, var = self.forecast(last - k)
                out[k] = (mean, var, self.u.copy(), self.field_var())
        return out



def gaussian_interval_scores(mean, var, truth, obs_var):
    """Coverage and width of central 90 % Gaussian predictive intervals per horizon."""
    mean, var, truth = (np.asarray(x, dtype=float) for x in (mean, var, truth))
    if mean.shape != var.shape or mean.shape != truth.shape:
        raise ValueError("mean, variance, and truth must have identical shapes")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(truth)) \
            or not np.all(np.isfinite(var)) or np.any(var < 0):
        raise ValueError("predictive arrays must be finite and variance non-negative")
    if not np.isfinite(obs_var) or obs_var < 0:
        raise ValueError("obs_var must be finite and non-negative")
    sd = np.sqrt(var + obs_var)
    cov = np.mean(np.abs(truth - mean) <= Z90 * sd, axis=-1)
    return cov, 2 * Z90 * sd.mean(-1)


# ---------------------------------------------------------------- parameter gate


def parameter_gate(ident: dict, train_ids, setting: ObsSetting, shape, noise_sd: float,
                   short_window: int = 24, long_window: int = 76, ratio: float = 0.5) -> dict:
    """Decide, from training experiments only, which log-parameters the twin may update."""
    if not np.isfinite(ratio) or not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be finite and in (0, 1]")
    if not np.isfinite(noise_sd) or noise_sd <= 0:
        raise ValueError("noise_sd must be finite and positive")
    raw_ids = list(train_ids)
    if any(isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer))
           for j in raw_ids):
        raise TypeError("training experiment IDs must be integers")
    tr = [int(j) for j in raw_ids]
    if len(set(tr)) != len(tr) or len(tr) < 2:
        raise ValueError("at least two distinct training experiments are required")
    ex = {int(k): v for k, v in ident["experiments"].items()}
    missing = [j for j in tr if j not in ex]
    if missing:
        raise KeyError(f"identifiability records missing training experiments: {missing}")
    for j in tr:
        for window in (short_window, long_window):
            if str(window) not in ex[j].get("windows", {}):
                raise KeyError(f"experiment {j} has no identifiability window {window}")
    long_phi = np.asarray([ex[j]["windows"][str(long_window)]["phi"] for j in tr], dtype=float)
    short_phi = np.asarray([ex[j]["windows"][str(short_window)]["phi"] for j in tr], dtype=float)
    crlb_raw = [ex[j]["windows"][str(short_window)]["crlb_sd_log"] for j in tr]
    crlb_rows = np.asarray([
        [np.inf if value is None else value for value in row] for row in crlb_raw
    ], dtype=float)
    if long_phi.shape != (len(tr), 3) or short_phi.shape != long_phi.shape:
        raise ValueError("identifiability windows must contain three log-parameters per experiment")
    if crlb_rows.shape != (len(tr), 3) or np.any(np.isnan(crlb_rows)) \
            or np.any(crlb_rows < 0):
        raise ValueError("CRLB standard errors must be non-negative three-vectors or null")
    if not np.all(np.isfinite(long_phi)) or not np.all(np.isfinite(short_phi)):
        raise ValueError("parameter estimates must be finite")
    prior_sd = long_phi.std(0, ddof=1)
    drift = np.median(np.abs(long_phi - short_phi), 0)
    crlb = np.median(crlb_rows, 0)

    if len(shape) != 2 or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0
        for v in shape
    ):
        raise ValueError("shape must contain two positive integer dimensions")
    n_full = int(np.prod(shape))
    n_observed = setting.n_obs(shape)
    if n_observed < 1:
        raise ValueError("observation setting must select at least one pixel")
    scale = np.sqrt(n_full * setting.every / n_observed
                    * (noise_sd**2 + setting.sigma_add**2) / noise_sd**2)
    crlb_s = crlb * scale
    open_ = (drift < ratio * prior_sd) & (crlb_s < ratio * prior_sd)
    return {"open": open_.tolist(), "prior_sd": prior_sd.tolist(), "drift": drift.tolist(),
            "crlb_scaled": crlb_s.tolist(), "ratio": ratio}
