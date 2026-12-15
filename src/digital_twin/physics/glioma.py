"""Track C physics: heterogeneous Fisher-KPP for glioma infiltration (3-D).

c_t = div(D(x) grad(c)) + rho c (1-c), D(x) = Dw Pwm(x) + Dg Pgm(x).

MRI labels are thresholds of a latent, normalised tumour-cell density by
assumption, not measurements of it. Dw = 10 Dg is an assumed white/grey
ratio. CSF and tissue outside the brain mask have D = 0. Face conductivities
use the harmonic mean, so no flux crosses a face adjoining zero diffusivity.

Time is measured in units of 1/rho, so with one pre-operative scan the only
free quantity is infiltration length lambda = sqrt(Dw/rho) (mm); D and rho
are not separately identifiable. Patient parameters are never shared with
Tracks A/B.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

GREY_WHITE_RATIO = 0.1


def diffusivity(wm: np.ndarray, gm: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Relative diffusivity field (white matter = 1), zero outside brain/CSF."""
    wm, gm, brain = np.asarray(wm, dtype=float), np.asarray(gm, dtype=float), np.asarray(brain)
    if wm.ndim != 3 or gm.shape != wm.shape or brain.shape != wm.shape:
        raise ValueError("WM, GM and brain-mask volumes must have the same 3-D shape")
    if not np.all(np.isfinite(wm)) or not np.all(np.isfinite(gm)):
        raise ValueError("tissue probability maps must be finite")
    if np.any(wm < 0) or np.any(gm < 0):
        raise ValueError("tissue probability maps must be non-negative")
    if not np.all((brain == 0) | (brain == 1)):
        raise ValueError("brain mask must be binary")
    d = wm + GREY_WHITE_RATIO * gm
    return np.where(brain.astype(bool), d, 0.0).astype(np.float32)


def _div_flux(c, d, dx):
    """Conservative div(D grad(c)); zero flux across zero-diffusivity faces.

    Harmonic face diffusivity is the standard two-cell resistance average.
    It is exactly zero if either adjacent cell has D=0, preventing artificial
    loss of tumour mass across the brain/CSF boundary.
    """
    if c.ndim != 3 or d.ndim != 3 or c.shape != d.shape:
        raise ValueError("concentration and diffusivity must be matching 3-D arrays")
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError("voxel spacing dx must be finite and positive")
    out = jnp.zeros_like(c)
    for ax in range(3):
        left = jnp.take(d, jnp.arange(d.shape[ax] - 1), axis=ax)
        right = jnp.take(d, jnp.arange(1, d.shape[ax]), axis=ax)
        denom = left + right
        df = jnp.where(denom > 0, 2.0 * left * right / jnp.maximum(denom, 1e-30), 0.0)
        dc = jnp.diff(c, axis=ax)
        flux = df * dc / dx**2
        pad_lo = [(0, 0)] * 3
        pad_hi = [(0, 0)] * 3
        pad_lo[ax] = (1, 0)
        pad_hi[ax] = (0, 1)
        out = out + jnp.pad(flux, pad_hi) - jnp.pad(flux, pad_lo)
    return out


def make_grower(d_rel: np.ndarray, dx: float, lam: float, c_core: float = 0.7):
    """Build a stable 3-D grower that stops at a specified core volume.

    The returned callable raises ValueError if the requested core volume is
    impossible or the target is not reached within the 200 dimensionless-time
    limit. Failed simulations are not silently scored as if they converged.
    """
    d_rel = np.asarray(d_rel, dtype=np.float32)
    if d_rel.ndim != 3 or any(v < 1 for v in d_rel.shape):
        raise ValueError("relative diffusivity must be a non-empty 3-D volume")
    if not np.all(np.isfinite(d_rel)) or np.any(d_rel < 0):
        raise ValueError("relative diffusivity must be finite and non-negative")
    if not np.isfinite(dx) or dx <= 0 or not np.isfinite(lam) or lam <= 0:
        raise ValueError("dx and infiltration length must be finite and positive")
    if not np.isfinite(c_core) or not 0 < c_core < 1:
        raise ValueError("core threshold must lie strictly between zero and one")
    d_np = d_rel * lam**2
    if not np.any(d_np > 0):
        raise ValueError("diffusivity field contains no viable brain tissue")
    d = jnp.asarray(d_np)
    dt = float(min(0.9 * dx**2 / (6.0 * float(d_np.max())), 0.1))
    inside = jnp.asarray(d_rel > 0)
    n_inside = int(inside.sum())

    def step(c):
        c = c + dt * (_div_flux(c, d, dx) + c * (1.0 - c))
        return jnp.where(inside, jnp.clip(c, 0.0, 1.0), 0.0)

    @jax.jit
    def integrate(c0, core_target):
        def cond(state):
            c, t = state
            return (jnp.sum(c >= c_core) < core_target) & (t < 200.0)

        def body(state):
            c, t = state
            c = jax.lax.fori_loop(0, 10, lambda _, value: step(value), c)
            return c, t + 10 * dt

        return jax.lax.while_loop(cond, body, (c0, 0.0))

    def grow(c0, core_target):
        c0_np = np.asarray(c0, dtype=np.float32)
        if c0_np.shape != d_np.shape or not np.all(np.isfinite(c0_np)):
            raise ValueError("initial concentration must be finite and match diffusivity shape")
        if np.any(c0_np < 0) or np.any(c0_np > 1):
            raise ValueError("initial concentration must lie in [0, 1]")
        # Initial seeds in CSF/outside tissue are not part of the diffusing tumour field.
        c0_np = np.where(np.asarray(d_rel) > 0, c0_np, 0.0)
        if isinstance(core_target, (bool, np.bool_)) or not isinstance(
            core_target, (int, np.integer)
        ):
            raise TypeError("core_target must be an integer voxel count")
        if core_target < 1 or core_target > n_inside:
            raise ValueError("core_target must be between one and the viable-tissue voxel count")
        c, t = integrate(jnp.asarray(c0_np), int(core_target))
        c_np = np.asarray(c)
        if int(np.sum(c_np >= c_core)) < int(core_target):
            raise ValueError("glioma growth did not reach the requested core volume by t=200")
        return c, t

    return grow


def iso_volume_plan(c: np.ndarray, volume: int, brain: np.ndarray) -> np.ndarray:
    """Plan exactly volume voxels using the highest c values inside brain."""
    c, brain = np.asarray(c, dtype=float), np.asarray(brain)
    if c.ndim != 3 or brain.shape != c.shape or not np.all(np.isfinite(c)):
        raise ValueError("concentration and brain mask must be matching finite 3-D volumes")
    if not np.all((brain == 0) | (brain == 1)):
        raise ValueError("brain mask must be binary")
    n_brain = int(np.count_nonzero(brain))
    if isinstance(volume, (bool, np.bool_)) or not isinstance(volume, (int, np.integer)):
        raise TypeError("plan volume must be an integer voxel count")
    if volume < 1 or volume > n_brain:
        raise ValueError("plan volume must lie between one and the number of brain voxels")
    vals = np.where(brain, c, -np.inf).ravel()
    idx = np.argpartition(-vals, int(volume) - 1)[:int(volume)]
    plan = np.zeros(vals.size, bool)
    plan[idx] = True
    return plan.reshape(c.shape)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice overlap, returning NaN only when both masks are empty."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Dice masks must have identical shapes")
    total = int(a.sum()) + int(b.sum())
    return float(2 * np.count_nonzero(a & b) / total) if total else float("nan")
