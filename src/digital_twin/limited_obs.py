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

    def observed(self, k: int) -> bool:
        return k % self.every == 0

    def n_obs(self, shape) -> int:
        n = int(np.prod(shape))
        if self.pattern == "all":
            return n
        if self.pattern == "random":
            return max(1, int(round(self.fraction * n)))
        if self.pattern == "rows":
            return len(range(self.row_step // 2, shape[0], self.row_step)) * shape[1]
        raise ValueError(self.pattern)

    def pixels(self, shape, seed: int, exp: int, k: int) -> np.ndarray:
        """Observed flat pixel indices at frame k; independent of the data."""
        n = int(np.prod(shape))
        if self.pattern == "all":
            return np.arange(n)
        if self.pattern == "random":
            rng = np.random.default_rng([seed, exp, k, 1])
            return np.sort(rng.choice(n, self.n_obs(shape), replace=False))
        if self.pattern == "rows":
            rows = np.arange(self.row_step // 2, shape[0], self.row_step)
            return (rows[:, None] * shape[1] + np.arange(shape[1])[None, :]).ravel()
        raise ValueError(self.pattern)

    def budget_per_hour(self, shape, dt_h: float) -> float:
        return self.n_obs(shape) / (self.every * dt_h)


def settings_from_config(entries: list[dict]) -> list[ObsSetting]:
    return [ObsSetting(**e) for e in entries]


class ObservationStream:
    """Chronological access to simulated observations of one experiment.

    The full frames stay private; ``observe(k)`` returns (pixel indices, values) of
    frame k only after ``reveal(k)``, and ``None`` at frames without an observation.
    """

    def __init__(self, frames: np.ndarray, setting: ObsSetting, seed: int, exp: int):
        self._frames = frames
        self.setting, self.seed, self.exp = setting, seed, exp
        self.shape = frames.shape[1:]
        self.n_frames = frames.shape[0]
        self._revealed = -1
        self.requests: list[int] = []

    def reveal(self, k: int) -> None:
        if k < self._revealed:
            raise ValueError(f"frame {k} already passed (revealed up to {self._revealed})")
        self._revealed = k

    def observe(self, k: int):
        if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 0:
            # A negative index would read from the end of the private array, i.e. the
            # last (unrevealed) frame.
            raise FutureAccessError(f"invalid observation index {k!r}")
        if k > self._revealed:
            raise FutureAccessError(f"observation {k} requested before reveal "
                                    f"(now {self._revealed})")
        self.requests.append(k)
        s = self.setting
        if not s.observed(k):
            return None
        idx = s.pixels(self.shape, self.seed, self.exp, k)
        y = self._frames[k].ravel()[idx]
        if s.sigma_add > 0:
            y = y + np.random.default_rng([self.seed, self.exp, k, 2]).normal(
                0.0, s.sigma_add, idx.size)
        return idx, y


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
    stack = np.stack([f.reshape(f.shape[0], -1) for f in train_frames])  # (J, T, n)
    means = stack.mean(0)
    dev = (stack - means[None]).reshape(-1, stack.shape[-1])
    _, s, vt = np.linalg.svd(dev, full_matrices=False)
    basis = vt[:rank].T
    coef = dev @ basis
    lam = coef.var(0) * dev.shape[0] / max(dev.shape[0] - 1, 1)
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
    if dynamics == "identity":
        nxt = frames[:-1]
    else:
        nxt = np.stack([np.asarray(sim(frames[k], phi, 1))[0] for k in range(frames.shape[0] - 1)])
    return (frames[1:] - nxt).reshape(frames.shape[0] - 1, -1)


def process_model(residuals: list[np.ndarray], basis: np.ndarray, dynamics: str,
                  n_disc: int = 0) -> ProcessModel:
    """Estimate the error model from per-experiment one-step residual series.

    With ``n_disc`` > 0 the leading uncentred residual directions become a discrepancy
    basis with an AR(1) model around their training mean; Q_a and q_u then describe the
    remainder.
    """
    R = np.concatenate(residuals)
    if n_disc:
        _, _, vt = np.linalg.svd(R, full_matrices=False)
        Pd = vt[:n_disc].T
        cs = [r @ Pd for r in residuals]
        c_all = np.concatenate(cs)
        mu = c_all.mean(0)
        var = c_all.var(0)
        num = sum(((c[1:] - mu) * (c[:-1] - mu)).sum(0) for c in cs)
        den = sum(((c[:-1] - mu) ** 2).sum(0) for c in cs)
        rho = np.clip(num / den, 0.0, 0.99)
        R = R - (c_all @ Pd.T)
    else:
        Pd = mu = rho = var = None
    qa = R @ basis
    Q_a = qa.T @ qa / R.shape[0]
    q_u = np.maximum(np.mean((R - qa @ basis.T) ** 2, 0), 1e-6)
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
        self.subspace_mode = self.cfg.parameter_basis is not None
        if self.subspace_mode:
            basis = np.asarray(self.cfg.parameter_basis, dtype=float)
            if basis.ndim != 2 or basis.shape[0] != 3 or basis.shape[1] > 3:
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
        """Φᵀ ∂F/∂φ_i for the open parameters (one-sided finite differences)."""
        shape = self.shape
        base = np.asarray(self.sim(u.reshape(shape), phi, 1))[0].ravel()
        cols = []
        params = range(3) if self.subspace_mode else self.open
        for i in params:
            ph = phi.copy()
            ph[i] += self.cfg.fd_step
            cols.append((np.asarray(self.sim(u.reshape(shape), ph, 1))[0].ravel() - base)
                        / self.cfg.fd_step)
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
        u, c, Om, d = self.u.copy(), self.c.copy(), self.Om.copy(), self.d.copy()
        means, vars_ = [], []
        for _ in range(n_frames):
            Om, d = self._propagate_cov(Om, d, u, self.phi)
            u, c = self._step_mean(u, c, self.phi)
            means.append(u)
            vars_.append(self.field_var(Om, d))
        return np.stack(means), np.stack(vars_)

    def run(self, stream: ObservationStream, origins):
        """Assimilate frames 0..max(origins) in order; forecast to the last frame at each
        origin. Returns {origin: (mean (H, n), var (H, n), analysis mean (n,), analysis
        var (n,))}."""
        last = stream.n_frames - 1
        self.initialize(0)
        out = {}
        for k in range(0, max(origins) + 1):
            if k > 0:
                self.forecast_step()
            stream.reveal(k)
            ob = stream.observe(k)
            if ob is not None:
                self.assimilate(*ob)
            if k in origins:
                mean, var = self.forecast(last - k)
                out[k] = (mean, var, self.u.copy(), self.field_var())
        return out


def gaussian_interval_scores(mean, var, truth, obs_var):
    """Coverage and width of central 90 % Gaussian predictive intervals per horizon."""
    sd = np.sqrt(var + obs_var)
    cov = np.mean(np.abs(truth - mean) <= Z90 * sd, axis=-1)
    return cov, 2 * Z90 * sd.mean(-1)


# ---------------------------------------------------------------- parameter gate


def parameter_gate(ident: dict, train_ids, setting: ObsSetting, shape, noise_sd: float,
                   short_window: int = 24, long_window: int = 76, ratio: float = 0.5) -> dict:
    """Decide, from training experiments only, which log-parameters the twin may update.

    ``ident`` is the per-experiment identifiability record of
    ``scripts/identifiability_analysis.py`` (each entry uses only its own experiment).
    A parameter opens only if both hold, with s the between-experiment SD of the
    training full-window estimates (the prior SD the twin would start from):

    * stability: median over training experiments of |φ(short) − φ(long)| < ratio · s
      (an estimate that moves with the window is not a constant to learn online);
    * information: median Cramér–Rao SD at the short window, scaled to the setting's
      observation count and noise, < ratio · s.
    """
    ex = {int(k): v for k, v in ident["experiments"].items()}
    tr = [j for j in train_ids]
    long_phi = np.array([ex[j]["windows"][str(long_window)]["phi"] for j in tr])
    short_phi = np.array([ex[j]["windows"][str(short_window)]["phi"] for j in tr])
    prior_sd = long_phi.std(0, ddof=1)
    drift = np.median(np.abs(long_phi - short_phi), 0)
    crlb = np.median([ex[j]["windows"][str(short_window)]["crlb_sd_log"] for j in tr], 0)
    n_full = int(np.prod(shape))
    scale = np.sqrt(n_full * setting.every / setting.n_obs(shape)
                    * (noise_sd**2 + setting.sigma_add**2) / noise_sd**2)
    crlb_s = crlb * scale
    open_ = (drift < ratio * prior_sd) & (crlb_s < ratio * prior_sd)
    return {"open": open_.tolist(), "prior_sd": prior_sd.tolist(), "drift": drift.tolist(),
            "crlb_scaled": crlb_s.tolist(), "ratio": ratio}
