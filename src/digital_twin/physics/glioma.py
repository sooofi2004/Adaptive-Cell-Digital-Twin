"""Track C physics: heterogeneous Fisher–KPP for glioma infiltration (3-D).

    c_t = ∇·(D(x) ∇c) + ρ c (1 − c),   D(x) = D_w P_wm(x) + D_g P_gm(x)

c is a latent, normalised tumour-cell density; MRI labels are thresholds of it
by assumption (enhancing/necrotic core ↔ c ≥ c_core, edema ↔ c ≥ c_edema), not
measurements of it. D_w = 10 D_g is an assumed white/grey ratio commonly used
in this literature. CSF and tissue outside the brain mask have D = 0, giving
zero flux at the brain boundary.

Time is measured in units of 1/ρ, so with one pre-operative scan the only free
quantity is the infiltration length λ = sqrt(D_w/ρ) (mm); D and ρ are not
separately identifiable. Patient parameters are never shared with Tracks A/B.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

GREY_WHITE_RATIO = 0.1


def diffusivity(wm: np.ndarray, gm: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Relative diffusivity field (white matter = 1), zero outside the brain mask."""
    return np.where(brain, wm + GREY_WHITE_RATIO * gm, 0.0).astype(np.float32)


def _div_flux(c, d, dx):
    """∇·(D∇c) with face diffusivities as arithmetic means; zero flux where D = 0."""
    out = jnp.zeros_like(c)
    for ax in range(3):
        dc = jnp.diff(c, axis=ax)
        df = 0.5 * (jnp.take(d, jnp.arange(1, d.shape[ax]), axis=ax)
                    + jnp.take(d, jnp.arange(d.shape[ax] - 1), axis=ax))
        flux = df * dc / dx**2
        pad_lo = [(0, 0)] * 3
        pad_hi = [(0, 0)] * 3
        pad_lo[ax] = (1, 0)
        pad_hi[ax] = (0, 1)
        out = out + jnp.pad(flux, pad_hi) - jnp.pad(flux, pad_lo)
    return out


def make_grower(d_rel: np.ndarray, dx: float, lam: float, c_core: float = 0.7):
    """Return grow(c0, core_target) -> (c, t): integrate until the c ≥ c_core volume
    reaches ``core_target`` voxels (or t = 200/ρ). Explicit Euler, stable step."""
    d = jnp.asarray(d_rel * lam**2)
    dt = float(min(0.9 * dx**2 / (6.0 * max(float(d.max()), 1e-6)), 0.1))
    inside = jnp.asarray(d_rel > 0)

    def step(c):
        c = c + dt * (_div_flux(c, d, dx) + c * (1.0 - c))
        return jnp.where(inside, jnp.clip(c, 0.0, 1.0), 0.0)

    @jax.jit
    def grow(c0, core_target):
        def cond(s):
            c, t = s
            return (jnp.sum(c >= c_core) < core_target) & (t < 200.0)

        def body(s):
            c, t = s
            c = jax.lax.fori_loop(0, 10, lambda _, v: step(v), c)
            return c, t + 10 * dt

        return jax.lax.while_loop(cond, body, (c0, 0.0))

    return grow


def iso_volume_plan(c: np.ndarray, volume: int, brain: np.ndarray) -> np.ndarray:
    """Plan of exactly ``volume`` voxels: the highest-c voxels inside the brain."""
    vals = np.where(brain, c, -1.0).ravel()
    idx = np.argpartition(-vals, volume - 1)[:volume]
    plan = np.zeros(vals.size, bool)
    plan[idx] = True
    return plan.reshape(c.shape)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")
