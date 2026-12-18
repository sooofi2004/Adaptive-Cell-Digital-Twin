"""Training of the physics-informed DeepONet on MDCK experiments.

Three loss terms, each logged separately, all in nondimensional variables:

* data: G(a_k, θ̂_e; x, y, h Δt) against observed frames k+h of training
  experiment e, with θ̂_e that experiment's least-squares Fisher–KPP fit;
* initial condition: G(a_k, θ; x, y, 0) = ũ_k(x, y);
* PDE: Fisher–KPP residual at random (x, y, Δt) for θ drawn from a box prior,
  target zero. This term is what teaches the operator how the forecast
  depends on θ, which the data alone (one θ̂ per experiment) cannot.

No spatial boundary condition is imposed (the image edge is not a physical
boundary). Scales and POD are fitted on training experiments only.

``residual=True`` uses u(x, y, t̃) = ũ_k(x, y) + t̃·N(a_k, θ; x, y, t̃): the forecast
is the current field plus a learned increment that vanishes at t̃ = 0, so the
initial condition holds exactly and the output no longer has to be rebuilt from
the POD coefficients. The PDE term is then evaluated at interior grid nodes, where
ũ_k and its finite-difference Laplacian are known: u_t = N + t̃ N_t,
Δu = Δũ_k + t̃ ΔN.

Optional diagnostics: gradient norms of each loss term (split into branch and
trunk parameters) at logging steps, and a validation forecast error on held-out
training-side experiments, used to keep the best checkpoint.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..data.mdck import DOMAIN_UM, MDCKExperiment
from ..physics.fisher_kpp import Scales
from ..pod import POD
from . import deeponet as don


def _tree_norm(tree) -> jax.Array:
    """Euclidean norm over all leaves (as optax.global_norm, without its deprecation)."""
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(tree)))

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    horizon_frames: int = 12
    steps: int = 3000
    lr: float = 1e-3
    batch_inputs: int = 16
    batch_points: int = 256
    w_data: float = 1.0
    w_ic: float = 1.0
    w_pde: float = 1.0
    seed: int = 0
    residual: bool = False
    diag_every: int = 500  # gradient-norm and validation interval (steps)

    def __post_init__(self):
        integer_options = (("horizon_frames", self.horizon_frames), ("steps", self.steps),
                           ("batch_inputs", self.batch_inputs), ("batch_points", self.batch_points))
        for name, value in integer_options:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be positive")
        if isinstance(self.diag_every, (bool, np.bool_)) or not isinstance(
            self.diag_every, (int, np.integer)
        ) or self.diag_every < 0:
            raise ValueError("diag_every must be a non-negative integer")
        if isinstance(self.seed, (bool, np.bool_)) or not isinstance(
            self.seed, (int, np.integer)
        ) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not np.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("learning rate must be finite and positive")
        weights = (self.w_data, self.w_ic, self.w_pde)
        if any(not np.isfinite(w) or w < 0 for w in weights) or not any(w > 0 for w in weights):
            raise ValueError("loss weights must be finite, non-negative and not all zero")
        if not isinstance(self.residual, (bool, np.bool_)):
            raise TypeError("residual must be boolean")


@dataclass
class OperatorBundle:
    params: dict
    cfg: don.OperatorConfig
    pod: POD
    scales: Scales
    theta_scaler: don.ThetaScaler
    theta_box: np.ndarray  # (2, 3) lower/upper log-parameters for the PDE term
    x_nd: np.ndarray  # (nx,) nondimensional grid
    y_nd: np.ndarray
    dt_h: float
    horizon_frames: int
    history: dict = field(default_factory=dict)
    residual: bool = False
    params_final: dict | None = None  # last-step parameters when ``params`` is a checkpoint

    def coeffs(self, fields):
        return self.pod.project(fields / self.scales.density)

    def forecast(self, field_now, phi, horizons_frames):
        """Direct forecast at requested integer horizons, in the experiment's density units."""
        field_now = np.asarray(field_now, dtype=float)
        phi = np.asarray(phi, dtype=float)
        h = np.atleast_1d(np.asarray(horizons_frames))
        if field_now.shape != self.pod.shape or not np.all(np.isfinite(field_now)):
            raise ValueError("field_now must be finite and match the trained spatial grid")
        if phi.shape != (3,) or not np.all(np.isfinite(phi)):
            raise ValueError("phi must contain three finite log-parameters")
        if h.ndim != 1 or not np.issubdtype(h.dtype, np.integer) or h.dtype == np.bool_:
            raise TypeError("forecast horizons must be a one-dimensional integer array")
        if np.any(h > self.horizon_frames) or np.any(h < 0):
            raise ValueError(f"horizon outside trained range 0..{self.horizon_frames}")
        if self.horizon_frames < 1:
            raise ValueError("trained operator horizon must be positive")
        yy, xx = np.meshgrid(self.y_nd, self.x_nd, indexing="ij")
        a = jnp.asarray(self.coeffs(field_now))[None]
        th = jnp.asarray(self.theta_scaler(phi))[None]
        out = []
        u0 = field_now.ravel() / self.scales.density
        for hk in h:
            if hk == 0:
                out.append(u0.copy())
                continue
            tt = np.full(xx.size, hk / self.horizon_frames)
            xyt = jnp.asarray(np.stack([xx.ravel(), yy.ravel(), tt], axis=1))
            n = np.asarray(don.predict(self.params, a, th, xyt))[0]
            out.append(u0 + tt * n if self.residual else n)
        return np.stack(out).reshape(len(h), *field_now.shape) * self.scales.density


def _laplacian_nd(f: np.ndarray, dy: float, dx: float | None = None) -> np.ndarray:
    """Five-point Laplacian for a uniform (possibly anisotropic) x-y grid.

    Boundary nodes are deliberately zero because the PDE loss is evaluated only
    at interior points where the finite-difference stencil is defined.
    """
    dx = dy if dx is None else dx
    if not np.isfinite(dx) or not np.isfinite(dy) or dx <= 0 or dy <= 0:
        raise ValueError("grid spacings must be finite and positive")
    if np.asarray(f).ndim < 2:
        raise ValueError("fields must have at least two spatial dimensions")
    f = np.asarray(f)
    lap = np.zeros_like(f)
    centre = f[..., 1:-1, 1:-1]
    dxx = (f[..., 1:-1, 2:] - 2 * centre + f[..., 1:-1, :-2]) / dx**2
    dyy = (f[..., 2:, 1:-1] - 2 * centre + f[..., :-2, 1:-1]) / dy**2
    lap[..., 1:-1, 1:-1] = dxx + dyy
    return lap


def train_operator(train: dict[int, MDCKExperiment], theta_fits: dict[int, np.ndarray],
                   pod: POD, op_cfg: don.OperatorConfig, cfg: TrainConfig,
                   val: dict[int, MDCKExperiment] | None = None) -> OperatorBundle:
    if not train:
        raise ValueError("at least one training experiment is required")
    if not isinstance(op_cfg, don.OperatorConfig) or not isinstance(cfg, TrainConfig):
        raise TypeError("op_cfg and cfg must be validated OperatorConfig and TrainConfig instances")
    missing_fits = [k for k in train if k not in theta_fits]
    if missing_fits:
        raise KeyError(f"missing parameter fits for training experiments: {missing_fits}")
    exps = list(train.values())
    e0 = exps[0]
    shape = np.asarray(e0.density).shape
    if len(shape) != 3 or shape[0] <= cfg.horizon_frames or min(shape[1:]) < 3:
        raise ValueError("training experiments need (T, ny, nx), T > horizon and ny,nx >= 3")
    for e in exps + list((val or {}).values()):
        density = np.asarray(e.density, dtype=float)
        if density.shape != shape or not np.all(np.isfinite(density)):
            raise ValueError(
                "all training and validation experiments must share one finite grid shape"
            )
        if np.asarray(e.x_um).shape != (shape[2],) or np.asarray(e.y_um).shape != (shape[1],) \
                or np.asarray(e.t_h).shape != (shape[0],):
            raise ValueError(
                "experiment coordinates and timestamps must match the density dimensions"
            )
        if not np.all(np.isfinite(e.x_um)) or not np.all(np.isfinite(e.y_um)) \
                or not np.all(np.isfinite(e.t_h)):
            raise ValueError("experiment coordinates and timestamps must be finite")
        if density.min() < 0:
            raise ValueError("cell-density fields must be non-negative")
        if not np.allclose(e.x_um, e0.x_um, rtol=0, atol=1e-8) or not np.allclose(
            e.y_um, e0.y_um, rtol=0, atol=1e-8
        ):
            raise ValueError("all experiments must share the same spatial coordinate grid")
        if not np.allclose(np.diff(e.t_h), np.diff(e0.t_h), rtol=1e-8, atol=1e-10):
            raise ValueError("all experiments must share the same frame cadence")
    dt_steps = np.diff(np.asarray(e0.t_h, dtype=float))
    if dt_steps.size < 1 or np.any(dt_steps <= 0) or not np.allclose(
        dt_steps, dt_steps[0], rtol=1e-8, atol=1e-10
    ):
        raise ValueError("training timestamps must have a uniform positive frame cadence")
    if val and set(train).intersection(val):
        raise ValueError("training and validation experiment IDs must be disjoint")
    if val and any(e.density.shape[0] <= cfg.horizon_frames for e in val.values()):
        raise ValueError("each validation experiment must contain a complete forecast horizon")
    dt_h = float(dt_steps[0])
    density_scale = float(max(np.max(e.density) for e in exps))
    scales = Scales(length=DOMAIN_UM, time=cfg.horizon_frames * dt_h, density=density_scale)
    phis = np.stack([np.asarray(theta_fits[k], dtype=float) for k in train])
    if phis.shape != (len(train), 3) or not np.all(np.isfinite(phis)):
        raise ValueError("training parameter fits must be finite three-vectors")
    margin = np.log([2.0, 2.0, 1.5])
    box = np.stack([phis.min(0) - margin, phis.max(0) + margin])
    tscale = don.ThetaScaler(box.mean(0), (box[1] - box[0]) / 2)
    x_nd, y_nd = e0.x_um / scales.length, e0.y_um / scales.length
    ny, nx = e0.density.shape[1:]
    dx_nd = float(np.diff(x_nd).mean())
    dy_nd = float(np.diff(y_nd).mean())
    if not np.allclose(np.diff(x_nd), dx_nd, rtol=1e-6, atol=1e-10) or not np.allclose(
        np.diff(y_nd), dy_nd, rtol=1e-6, atol=1e-10
    ):
        raise ValueError("DeepONet currently requires a uniform spatial grid")
    if pod.shape != (ny, nx) or pod.rank != op_cfg.n_coeffs:
        raise ValueError("POD shape and rank must match the training grid and OperatorConfig")
    if pod.modes.shape != (ny * nx, pod.rank) or not np.allclose(
        pod.modes.T @ pod.modes, np.eye(pod.rank), atol=1e-6
    ):
        raise ValueError("POD modes must be finite orthonormal columns on the training grid")
    fields = np.stack([e.density / scales.density for e in exps])  # (E, T, ny, nx)
    expected_mean = fields.reshape(-1, ny * nx).mean(0)
    if pod.mean.shape != expected_mean.shape or not np.allclose(
        pod.mean, expected_mean, rtol=1e-5, atol=1e-7
    ):
        raise ValueError(
            "POD must be fitted on the training fields after the same density normalisation"
        )
    coeffs = np.stack([pod.project(e.density / scales.density) for e in exps])
    th_data = tscale(phis)
    n_e, n_t = fields.shape[:2]
    H = cfg.horizon_frames
    fields_j, coeffs_j, th_data_j = map(jnp.asarray, (fields, coeffs, th_data))
    lap_j = jnp.asarray(_laplacian_nd(fields, dy_nd, dx_nd))
    xg, yg = jnp.asarray(x_nd), jnp.asarray(y_nd)
    box_j = jnp.asarray(box)

    def losses(params, key):
        k1, k2, k3, k4, k4b, k5, k5b, k6, k7 = jax.random.split(key, 9)
        S, P = cfg.batch_inputs, cfg.batch_points
        # data term
        e = jax.random.randint(k1, (S,), 0, n_e)
        h = jax.random.randint(k2, (S,), 1, H + 1)
        k = jax.random.randint(k3, (S,), 0, n_t - h)
        iy = jax.random.randint(k4, (P,), 0, ny)
        ix = jax.random.randint(k4b, (P,), 0, nx)
        b = don.branch(params, coeffs_j[e, k], th_data_j[e])
        xy = jnp.stack([xg[ix], yg[iy]], axis=1)
        tr = jax.vmap(lambda p: jax.vmap(lambda hh: don.trunk(params, jnp.append(p, hh)))(
            jnp.arange(1, H + 1) / H))(xy)  # (P, H, latent)
        pred = jnp.einsum("sl,phl->sph", b, tr) + params["bias"]
        pred = pred[jnp.arange(S), :, h - 1]  # (S, P)
        if cfg.residual:
            pred = fields_j[e, k][:, iy, ix] + (h / H)[:, None] * pred
        target = fields_j[e, k + h][:, iy, ix]
        l_data = jnp.mean((pred - target) ** 2)
        # initial condition and PDE on input fields from training frames, θ from the box
        e2 = jax.random.randint(k5, (S,), 0, n_e)
        k2_ = jax.random.randint(k5b, (S,), 0, n_t)
        phi = box_j[0] + jax.random.uniform(k6, (S, 3)) * (box_j[1] - box_j[0])
        th = (phi - tscale.mean) / tscale.scale
        a = coeffs_j[e2, k2_]
        ca, cb, cc = scales.coefficients(phi)
        if cfg.residual:
            l_ic = jnp.zeros(())  # exact by construction
            k7a, k7b, k7c = jax.random.split(k7, 3)
            jy = jax.random.randint(k7a, (P,), 1, ny - 1)
            jx = jax.random.randint(k7b, (P,), 1, nx - 1)
            tt = jax.random.uniform(k7c, (P,))
            xyt = jnp.stack([xg[jx], yg[jy], tt], axis=1)
            n, nt, nlap = don.pde_fields(params, a, th, xyt)
            u = fields_j[e2, k2_][:, jy, jx] + tt * n
            ut = n + tt * nt
            lap = lap_j[e2, k2_][:, jy, jx] + tt * nlap
        else:
            xy0 = jnp.stack([xg[ix], yg[iy], jnp.zeros(P)], axis=1)
            l_ic = jnp.mean((don.predict(params, a, th, xy0) - fields_j[e2, k2_][:, iy, ix]) ** 2)
            lo = jnp.array([x_nd[0], y_nd[0], 0.0])
            hi = jnp.array([x_nd[-1], y_nd[-1], 1.0])
            xyt = lo + jax.random.uniform(k7, (P, 3)) * (hi - lo)
            u, ut, lap = don.pde_fields(params, a, th, xyt)
        res = ut - ca[:, None] * lap - cb[:, None] * u * (1.0 - cc[:, None] * u)
        l_pde = jnp.mean(res**2)
        total = cfg.w_data * l_data + cfg.w_ic * l_ic + cfg.w_pde * l_pde
        return total, (l_data, l_ic, l_pde)

    params = don.init_operator(jax.random.PRNGKey(cfg.seed), op_cfg)
    sched = optax.cosine_decay_schedule(cfg.lr, cfg.steps, alpha=0.05)
    opt = optax.adam(sched)
    state = opt.init(params)

    @jax.jit
    def step(params, state, key):
        (tot, parts), g = jax.value_and_grad(losses, has_aux=True)(params, key)
        upd, state = opt.update(g, state, params)
        return optax.apply_updates(params, upd), state, tot, parts

    def term_grad_norms(params, key):
        """Global, branch and trunk gradient norms of each weighted loss term."""
        out = []
        for i, w in enumerate((cfg.w_data, cfg.w_ic, cfg.w_pde)):
            g = jax.grad(lambda p, i=i: losses(p, key)[1][i])(params)
            nb = _tree_norm(g["branch"]) * w
            nt = _tree_norm(g["trunk"]) * w
            out.append(jnp.stack([jnp.sqrt(nb**2 + nt**2), nb, nt]))
        return jnp.stack(out)

    grad_norms = jax.jit(term_grad_norms)
    val_eval = _validation(val, theta_fits, train, pod, scales, tscale, x_nd, y_nd, H,
                           cfg.residual) if val else None

    hist = {"step": [], "total": [], "data": [], "ic": [], "pde": [], "grad_step": [],
            "grad_norms": [], "val_step": [], "val_rmse": []}
    key = jax.random.PRNGKey(cfg.seed + 1)
    best, best_val = params, np.inf
    t0 = time.time()
    for i in range(cfg.steps):
        key, sub = jax.random.split(key)
        if cfg.diag_every and (i % cfg.diag_every == 0 or i == cfg.steps - 1):
            hist["grad_step"].append(i)
            hist["grad_norms"].append(np.asarray(grad_norms(params, sub)).tolist())
            if val_eval is not None:
                v = val_eval(params)
                hist["val_step"].append(i)
                hist["val_rmse"].append(v)
                if v < best_val:
                    best, best_val = params, v
        params, state, tot, parts = step(params, state, sub)
        if i % 50 == 0 or i == cfg.steps - 1:
            vals = [float(v) for v in (tot, *parts)]
            if not np.all(np.isfinite(vals)):
                raise FloatingPointError(f"non-finite loss at step {i}: {vals}")
            for name, v in zip(("total", "data", "ic", "pde"), vals, strict=True):
                hist[name].append(v)
            hist["step"].append(i)
            if i % 500 == 0 or i == cfg.steps - 1:
                log.info("step %5d  total %.3e  data %.3e  ic %.3e  pde %.3e  (%.0fs)", i,
                         *vals, time.time() - t0)
    if val_eval is not None:
        v = val_eval(params)
        hist["val_step"].append(cfg.steps)
        hist["val_rmse"].append(v)
        if v < best_val:
            best, best_val = params, v
        hist["best_val_step"] = int(hist["val_step"][int(np.argmin(hist["val_rmse"]))])
    hist["seconds"] = time.time() - t0
    final = params
    chosen = best if val_eval is not None else final
    return OperatorBundle(chosen, op_cfg, pod, scales, tscale, box, x_nd, y_nd, e0.dt_h, H, hist,
                          residual=cfg.residual,
                          params_final=final if val_eval is not None else None)


def _validation(val, theta_fits, train, pod, scales, tscale, x_nd, y_nd, H, residual):
    """Validation RMSE (density units): direct forecasts at horizons 1..H from origins every
    6 frames of the validation experiments, with θ = mean of the training fits (as when
    forecasting a new experiment)."""
    phi = np.mean([theta_fits[k] for k in train], axis=0)
    th = jnp.asarray(tscale(phi))[None]
    yy, xx = np.meshgrid(y_nd, x_nd, indexing="ij")
    grids = jnp.asarray(np.stack([np.stack([xx.ravel(), yy.ravel(),
                                            np.full(xx.size, h / H)], 1)
                                  for h in range(1, H + 1)]))  # (H, n, 3)
    cases = []
    for e in val.values():
        u = e.density / scales.density
        for o in range(0, u.shape[0] - H, 6):
            cases.append((pod.project(u[o]), u[o].ravel(), u[o + 1:o + H + 1].reshape(H, -1)))
    if not cases:
        raise ValueError("validation set contains no complete operator forecast windows")
    a = jnp.asarray(np.stack([c[0] for c in cases]))
    u0 = jnp.asarray(np.stack([c[1] for c in cases]))
    target = jnp.asarray(np.stack([c[2] for c in cases]))
    tfrac = jnp.arange(1, H + 1) / H

    @jax.jit
    def rmse(params):
        b = don.branch(params, a, jnp.repeat(th, a.shape[0], 0))  # (C, L)
        t = jax.vmap(lambda g: jax.vmap(lambda p: don.trunk(params, p))(g))(grids)  # (H, n, L)
        n = jnp.einsum("cl,hnl->chn", b, t) + params["bias"]
        pred = u0[:, None] + tfrac[None, :, None] * n if residual else n
        return jnp.sqrt(jnp.mean((pred - target) ** 2)) * scales.density

    return lambda params: float(rmse(params))
