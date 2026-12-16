"""Windowed parameter estimation with honest uncertainty (Track A, Phase 10).

Coordinates
-----------
The forward model uses φ = (log D, log r, log K). Estimation diagnostics are also
reported in front coordinates

    ψ = (log c, log ℓ, log K),   c = 2 √(D r) (minimal front speed),
                                  ℓ = √(D / r) (front length),

a fixed linear map ψ = A φ + b. Least-squares optima are identical in both; only the
conditioning and the meaning of the axes differ.

Window estimate
---------------
Given a state u_s at the window start s (an analysis that used observations ≤ s only)
and the observations (k, idx_k, y_k) for s < k ≤ o, minimise

    ½ Σ_k ‖F_{k−s}(u_s; φ)[idx_k] − y_k‖² / σ²  +  ½ ‖(φ − m)/(w · s_prior)‖²,

with a deliberately weak prior (w ≫ 1) that only keeps the problem well posed.

Information that respects residual correlation
----------------------------------------------
The Gauss–Newton information Jᵀ J / σ² treats every pixel and frame as independent.
MDCK residuals are strongly correlated in space and time (Phase 4: lag-1 0.42 and
0.86), so it overstates the information. We use the cluster-robust sandwich with
spatial tiles as clusters, each tile holding all frames of the window:

    Cov_rob = H⁻¹ Ω H⁻¹,  H = Jᵀ J,  Ω = G/(G − 1) Σ_c g_c g_cᵀ,

with g_c = Σ_{i∈c} J_iᵀ r_i the score of tile c and G the number of tiles. Temporal
correlation is absorbed completely (a tile's frames are one cluster) and spatial
correlation within a tile; correlation across tile borders is neglected. A
Newey–West sum over frame scores was tried first and rejected: at the least-squares
optimum the frame scores sum to ~0, so with ~12 frames the lag terms are negative
and the "robust" SD fell to 0.4× the naive SD even for independent noise
(test_param_estimation). I_rob = H Ω⁻¹ H is the robust information.

Identifiability decision
------------------------
With prior N(m, S), let M = S^{1/2} I S^{1/2} with eigenpairs (λ_i, v_i). Along v_i,
the data reduce the variance by a factor 1/(1 + λ_i). A direction is "informed" if
λ_i ≥ lam_min (default 1: the data are at least as informative as the prior). The
update keeps only informed directions; the others stay at the prior mean with their
prior variance. Nothing is updated by noise injection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

A_PSI = np.array([[0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.0, 1.0]])
B_PSI = np.array([np.log(2.0), 0.0, 0.0])
PSI_NAMES = ("log c", "log ℓ", "log K")


def phi_to_psi(phi):
    return np.asarray(phi, float) @ A_PSI.T + B_PSI


def psi_to_phi(psi):
    return np.linalg.solve(A_PSI, (np.asarray(psi, float) - B_PSI).T).T


def cov_phi_to_psi(cov):
    return A_PSI @ cov @ A_PSI.T


def info_phi_to_psi(info):
    ai = np.linalg.inv(A_PSI)
    return ai.T @ info @ ai


def numerical_rank(mat: np.ndarray, rtol: float = 1e-10) -> int:
    """Rank of a symmetric PSD matrix relative to its largest eigenvalue."""
    ev = np.linalg.eigvalsh(0.5 * (mat + mat.T))
    return int(np.sum(ev > rtol * max(ev.max(), 0.0))) if ev.max() > 0 else 0


def corr_from_cov(cov):
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-300))
    return cov / np.outer(sd, sd)


@dataclass
class WindowObs:
    """Observations of one window: state at the start and sparse data after it."""

    u0: np.ndarray                         # (ny, nx) state at the window start
    steps: list[int]                       # frames after the start (≥ 1), increasing
    idx: list[np.ndarray]                  # observed flat pixel indices per step
    y: list[np.ndarray]                    # observed values per step

    @property
    def n_obs(self) -> int:
        return int(sum(len(i) for i in self.idx))


def _residual_fn(sim, win: WindowObs, sigma: float):
    n = max(win.steps)
    steps = np.asarray(win.steps) - 1
    idx = [jnp.asarray(i) for i in win.idx]
    ys = [jnp.asarray(v) for v in win.y]
    u0 = jnp.asarray(win.u0)

    def per_frame(phi):
        traj = sim(u0, phi, n)
        return [(traj[s].ravel()[i] - y) / sigma for s, i, y in zip(steps, idx, ys,
                                                                     strict=True)]

    def res(phi):
        return jnp.concatenate(per_frame(phi))

    return res


@dataclass
class WindowFit:
    phi: np.ndarray
    cost: float
    sigma_hat: float
    n_obs: int
    jacobian_rank: int
    cov_naive_phi: np.ndarray
    cov_robust_phi: np.ndarray
    info_naive_phi: np.ndarray
    info_robust_phi: np.ndarray
    multistart_phi: np.ndarray            # optimum from each start
    multistart_cost: np.ndarray
    n_clusters: int
    extra: dict = field(default_factory=dict)

    @property
    def psi(self):
        return phi_to_psi(self.phi)

    def summary(self) -> dict:
        out = {}
        for name, cov, info in (("naive", self.cov_naive_phi, self.info_naive_phi),
                                ("robust", self.cov_robust_phi, self.info_robust_phi)):
            cp, cq = cov, cov_phi_to_psi(cov)
            out[name] = {
                "sd_phi": np.sqrt(np.maximum(np.diag(cp), 0)).tolist(),
                "corr_phi": corr_from_cov(cp).tolist(),
                "sd_psi": np.sqrt(np.maximum(np.diag(cq), 0)).tolist(),
                "corr_psi": corr_from_cov(cq).tolist(),
                "cond_info_phi": _cond(info),
                "cond_info_psi": _cond(info_phi_to_psi(info)),
            }
        out["robust_over_naive_sd_phi"] = (np.asarray(out["robust"]["sd_phi"])
                                           / np.asarray(out["naive"]["sd_phi"])).tolist()
        out["cov_robust_phi"] = self.cov_robust_phi.tolist()
        out["cov_naive_phi"] = self.cov_naive_phi.tolist()
        return {"phi": self.phi.tolist(), "psi": self.psi.tolist(), "cost": self.cost,
                "sigma_hat": self.sigma_hat, "n_obs": self.n_obs,
                "jacobian_rank": self.jacobian_rank, "n_clusters": self.n_clusters,
                "multistart_phi": self.multistart_phi.tolist(),
                "multistart_cost": self.multistart_cost.tolist(), **out, **self.extra}


def _cond(info):
    ev = np.linalg.eigvalsh(0.5 * (info + info.T))
    return float(ev.max() / ev.min()) if ev.min() > 0 else float("inf")


def hac_meat(scores: np.ndarray, lag: int) -> np.ndarray:
    """Newey–West estimate of Var(Σ_k g_k) from per-frame scores (T, p)."""
    g = np.asarray(scores, float)
    omega = g.T @ g
    for ell in range(1, lag + 1):
        w = 1.0 - ell / (lag + 1.0)
        c = g[ell:].T @ g[:-ell]
        omega += w * (c + c.T)
    return 0.5 * (omega + omega.T)


def fit_window(sim, win: WindowObs, sigma: float, prior_mean: np.ndarray,
               prior_sd: np.ndarray, *, bounds=None, weak: float = 10.0,
               starts: tuple = (0.0,), start_scale: float = 1.0,
               tile: int = 10, seed: int = 0, x0: np.ndarray | None = None) -> WindowFit:
    """Least-squares window estimate of φ with naive and robust uncertainty.

    ``starts`` are multipliers of ``start_scale · prior_sd`` along a seeded random
    direction (0 = the prior mean, or ``x0`` if given), used to check convergence from
    different guesses.
    """
    res = _residual_fn(sim, win, sigma)
    res_j = jax.jit(res)
    jac_j = jax.jit(jax.jacfwd(res))
    m = np.asarray(prior_mean, float)
    sw = np.asarray(prior_sd, float) * weak

    def f(p):
        return np.concatenate([np.asarray(res_j(p)), (p - m) / sw])

    def jf(p):
        return np.vstack([np.asarray(jac_j(p)), np.diag(1.0 / sw)])

    lo, hi = (np.full(3, -np.inf), np.full(3, np.inf)) if bounds is None else (
        np.asarray(bounds[0], float), np.asarray(bounds[1], float))
    rng = np.random.default_rng(seed)
    best, sols, costs = None, [], []
    for a in starts:
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        base = m if x0 is None else np.asarray(x0, float)
        xs = np.clip(base + a * start_scale * np.asarray(prior_sd) * direction, lo + 1e-9,
                     hi - 1e-9)
        out = least_squares(f, xs, jac=jf, bounds=(lo, hi), method="trf", x_scale="jac",
                            xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=200)
        sols.append(out.x)
        costs.append(out.cost)
        if best is None or out.cost < best.cost:
            best = out
    phi = best.x
    r = np.asarray(res_j(phi))
    J = np.asarray(jac_j(phi))
    n = r.size
    sigma_hat = float(np.sqrt(np.mean(r**2)) * sigma)
    # information in units of the *estimated* residual scale (naive): (Jᵀ J) σ²/σ̂²
    H = J.T @ J
    scale = (sigma / sigma_hat) ** 2
    info_naive = H * scale
    # cluster scores: spatial tiles, each containing all frames of the window
    nx = win.u0.shape[1]
    flat = np.concatenate(win.idx)
    tiles_x = -(-nx // tile)
    cluster = (flat // nx) // tile * tiles_x + (flat % nx) // tile
    labels, inverse = np.unique(cluster, return_inverse=True)
    G = labels.size
    scores = np.zeros((G, J.shape[1]))
    np.add.at(scores, inverse, J * r[:, None])
    omega = scores.T @ scores * (G / max(G - 1, 1))
    Hp = np.linalg.pinv(H, rcond=1e-12)
    cov_rob = Hp @ omega @ Hp
    cov_rob = 0.5 * (cov_rob + cov_rob.T)
    info_rob = np.linalg.pinv(cov_rob, rcond=1e-12)
    info_rob = 0.5 * (info_rob + info_rob.T)
    cov_naive = np.linalg.pinv(info_naive, rcond=1e-12)
    return WindowFit(phi=phi, cost=float(best.cost), sigma_hat=sigma_hat, n_obs=n,
                     jacobian_rank=numerical_rank(H), cov_naive_phi=cov_naive,
                     cov_robust_phi=cov_rob, info_naive_phi=info_naive,
                     info_robust_phi=info_rob, multistart_phi=np.asarray(sols),
                     multistart_cost=np.asarray(costs), n_clusters=int(G))


@dataclass(frozen=True)
class GatedPosterior:
    mean: np.ndarray        # posterior mean (φ coordinates)
    cov: np.ndarray         # posterior covariance (φ)
    lam: np.ndarray         # prior-relative information eigenvalues, descending
    directions: np.ndarray  # columns: eigen-directions in prior-whitened φ coordinates
    informed: np.ndarray    # bool per direction
    variance_ratio: np.ndarray   # posterior/prior variance per direction (1 if frozen)

    @property
    def rank(self) -> int:
        return int(self.informed.sum())


def gated_update(estimate: np.ndarray, info: np.ndarray, prior_mean: np.ndarray,
                 prior_cov: np.ndarray, lam_min: float = 1.0) -> GatedPosterior:
    """Gaussian fusion of an estimate (with information ``info``) and a prior, restricted to
    directions where the data are at least ``lam_min`` times as informative as the prior.

    Works in prior-whitened coordinates z = L⁻¹(φ − m), S = L Lᵀ. Frozen directions keep
    the prior mean and variance exactly; only observation information moves the mean.
    """
    S = 0.5 * (prior_cov + prior_cov.T)
    L = np.linalg.cholesky(S)
    M = L.T @ info @ L
    M = 0.5 * (M + M.T)
    lam, V = np.linalg.eigh(M)
    order = np.argsort(lam)[::-1]
    lam, V = np.maximum(lam[order], 0.0), V[:, order]
    informed = lam >= lam_min
    z_est = np.linalg.solve(L, np.asarray(estimate, float) - prior_mean)
    c = V.T @ z_est
    gain = np.where(informed, lam / (1.0 + lam), 0.0)
    var = np.where(informed, 1.0 / (1.0 + lam), 1.0)
    z_post = V @ (gain * c)
    mean = prior_mean + L @ z_post
    cov = L @ V @ np.diag(var) @ V.T @ L.T
    return GatedPosterior(mean, 0.5 * (cov + cov.T), lam, V, informed, var)


def bivariate_predictive(past_train: np.ndarray, future_train: np.ndarray,
                         past_est: np.ndarray, past_var: np.ndarray,
                         shrink: float = 0.5) -> tuple[np.ndarray, np.ndarray, dict]:
    """Hierarchical (empirical-Bayes) prediction of future-window coordinates.

    For each coordinate separately, training experiments give pairs (past, future)
    window estimates. Treating them as draws from a bivariate normal population, the
    held-out experiment's past estimate ``past_est`` (measurement variance
    ``past_var``) predicts its future coordinate as

        m_f + β (x − m_p),   β = ρ̃ s_f s_p / (s_p² + past_var),

    with the correlation shrunk towards zero, ρ̃ = (1 − shrink) ρ (seven training
    experiments estimate ρ poorly). Predictive variance:
    s_f² − β² (s_p² + past_var) + s_f²/n (uncertainty of the population mean).
    When past and future are unrelated across experiments, β → 0 and the forecast falls
    back to the population mean: no adaptation is claimed.
    """
    P, F = np.asarray(past_train, float), np.asarray(future_train, float)
    n = P.shape[0]
    mp, mf = P.mean(0), F.mean(0)
    sp, sf = P.std(0, ddof=1), F.std(0, ddof=1)
    rho = np.array([np.corrcoef(P[:, i], F[:, i])[0, 1] if sp[i] > 0 and sf[i] > 0 else 0.0
                    for i in range(P.shape[1])])
    rho_s = (1.0 - shrink) * rho
    denom = sp**2 + np.asarray(past_var, float)
    beta = rho_s * sf * sp / denom
    mean = mf + beta * (np.asarray(past_est, float) - mp)
    # β² (s_p² + v) = (ρ̃ s_f s_p)² / (s_p² + v): finite (0) when v = ∞ (uninformed)
    explained = (rho_s * sf * sp) ** 2 / denom
    var = np.maximum(sf**2 - explained, 0.0) + sf**2 / n
    return mean, var, {"rho": rho.tolist(), "rho_shrunk": rho_s.tolist(), "beta": beta.tolist(),
                       "mean_past": mp.tolist(), "mean_future": mf.tolist(),
                       "sd_past": sp.tolist(), "sd_future": sf.tolist()}


def profile_psi(sim, win: WindowObs, sigma: float, phi_hat: np.ndarray, i: int, grid,
                bounds=None) -> np.ndarray:
    """Profile of the least-squares cost over front coordinate ψ_i (others refitted).

    Returns ½ Σ r² per grid value of ψ_i (the same cost as ``fit_window`` without prior).
    """
    res = _residual_fn(sim, win, sigma)
    psi_hat = phi_to_psi(phi_hat)
    free = [j for j in range(3) if j != i]

    def phi_of(p_free, val):
        psi = jnp.zeros(3).at[jnp.asarray(free)].set(p_free).at[i].set(val)
        return jnp.linalg.solve(jnp.asarray(A_PSI), psi - jnp.asarray(B_PSI))

    def r2(p_free, val):
        return res(phi_of(p_free, val))

    rj = jax.jit(r2)
    jj = jax.jit(jax.jacfwd(r2))
    out, start = [], psi_hat[free]
    for val in grid:
        o = least_squares(lambda p, v=val: np.asarray(rj(p, v)), start,
                          jac=lambda p, v=val: np.asarray(jj(p, v)), method="trf",
                          x_scale="jac", max_nfev=100)
        out.append(o.cost)
        start = o.x
    return np.asarray(out)


def initial_state_covariance(sim, win: WindowObs, sigma: float, phi_hat: np.ndarray,
                             u0_samples, prior_mean: np.ndarray, prior_sd: np.ndarray, *,
                             bounds=None, weak: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Parameter covariance induced by uncertainty in the window's initial state.

    A window estimate conditions on the state at the window start. When that state is an
    analysis from sparse data, its error propagates into the parameters (synthetic
    benchmark: log D biased by ~1 at 10 % random pixels while the observation-noise
    uncertainty is ~0.15). Each sample in ``u0_samples`` is a draw from the state
    estimator's own analysis distribution (never the truth); the window is refitted from
    each, starting at ``phi_hat``. Returns (covariance of the refitted φ, the refitted φ).
    """
    ests = []
    for u0 in u0_samples:
        w = WindowObs(np.asarray(u0), win.steps, win.idx, win.y)
        f = fit_window(sim, w, sigma, prior_mean, prior_sd, bounds=bounds, weak=weak,
                       starts=(0.0,), tile=10_000, x0=phi_hat)
        ests.append(f.phi)
    ests = np.asarray(ests)
    # refits are centred on their own mean; the realised initial-state error of the
    # original fit is one more draw from the same distribution
    cov = np.cov(ests.T, ddof=1) if len(ests) > 1 else np.zeros((3, 3))
    return 0.5 * (cov + cov.T), ests


def combined_information(cov_robust: np.ndarray, cov_initial: np.ndarray) -> np.ndarray:
    """Information of the window estimate when observation-error (robust) and initial-state
    contributions are added: (Cov_rob + Cov_IC)⁻¹."""
    tot = 0.5 * (cov_robust + cov_initial + (cov_robust + cov_initial).T)
    return np.linalg.pinv(tot, rcond=1e-12)
