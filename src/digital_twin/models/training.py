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

    def coeffs(self, fields):
        return self.pod.project(fields / self.scales.density)

    def forecast(self, field_now, phi, horizons_frames):
        """Direct forecast of the full grid at each horizon (frames); returns density units."""
        h = np.atleast_1d(horizons_frames)
        if np.any(h > self.horizon_frames) or np.any(h < 0):
            raise ValueError(f"horizon outside trained range 0..{self.horizon_frames}")
        yy, xx = np.meshgrid(self.y_nd, self.x_nd, indexing="ij")
        a = jnp.asarray(self.coeffs(field_now))[None]
        th = jnp.asarray(self.theta_scaler(np.asarray(phi)))[None]
        out = []
        for hk in h:
            tt = np.full(xx.size, hk / self.horizon_frames)
            xyt = jnp.asarray(np.stack([xx.ravel(), yy.ravel(), tt], axis=1))
            out.append(np.asarray(don.predict(self.params, a, th, xyt))[0])
        return np.stack(out).reshape(len(h), *field_now.shape) * self.scales.density


def train_operator(train: dict[int, MDCKExperiment], theta_fits: dict[int, np.ndarray],
                   pod: POD, op_cfg: don.OperatorConfig, cfg: TrainConfig) -> OperatorBundle:
    exps = list(train.values())
    e0 = exps[0]
    scales = Scales(length=DOMAIN_UM,  # physical field-of-view width, not derived from coordinates
                    time=cfg.horizon_frames * e0.dt_h,
                    density=float(max(e.density.max() for e in exps)))
    phis = np.stack([theta_fits[k] for k in train])
    margin = np.log([2.0, 2.0, 1.5])
    box = np.stack([phis.min(0) - margin, phis.max(0) + margin])
    tscale = don.ThetaScaler(box.mean(0), (box[1] - box[0]) / 2)
    x_nd, y_nd = e0.x_um / scales.length, e0.y_um / scales.length
    ny, nx = e0.density.shape[1:]

    fields = np.stack([e.density / scales.density for e in exps])  # (E, T, ny, nx)
    coeffs = np.stack([pod.project(e.density / scales.density) for e in exps])  # (E, T, q)
    th_data = tscale(phis)
    n_e, n_t = fields.shape[:2]
    H = cfg.horizon_frames
    fields_j, coeffs_j, th_data_j = map(jnp.asarray, (fields, coeffs, th_data))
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
        target = fields_j[e, k + h][:, iy, ix]
        l_data = jnp.mean((pred - target) ** 2)
        # initial condition and PDE on input fields from training frames, θ from the box
        e2 = jax.random.randint(k5, (S,), 0, n_e)
        k2_ = jax.random.randint(k5b, (S,), 0, n_t)
        phi = box_j[0] + jax.random.uniform(k6, (S, 3)) * (box_j[1] - box_j[0])
        th = (phi - tscale.mean) / tscale.scale
        a = coeffs_j[e2, k2_]
        xy0 = jnp.stack([xg[ix], yg[iy], jnp.zeros(P)], axis=1)
        l_ic = jnp.mean((don.predict(params, a, th, xy0) - fields_j[e2, k2_][:, iy, ix]) ** 2)
        lo = jnp.array([x_nd[0], y_nd[0], 0.0])
        hi = jnp.array([x_nd[-1], y_nd[-1], 1.0])
        xyt = lo + jax.random.uniform(k7, (P, 3)) * (hi - lo)
        u, ut, lap = don.pde_fields(params, a, th, xyt)
        ca, cb, cc = scales.coefficients(phi)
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

    hist = {"step": [], "total": [], "data": [], "ic": [], "pde": []}
    key = jax.random.PRNGKey(cfg.seed + 1)
    t0 = time.time()
    for i in range(cfg.steps):
        key, sub = jax.random.split(key)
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
    hist["seconds"] = time.time() - t0
    return OperatorBundle(params, op_cfg, pod, scales, tscale, box, x_nd, y_nd, e0.dt_h, H, hist)
