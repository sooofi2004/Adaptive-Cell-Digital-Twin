"""Fisher–KPP reaction–diffusion for Track A (MDCK).

    u_t = D Δu + r u (1 − u / K)

Units follow the data adapter: x in µm, t in h, u in the file's density unit
(consistent with cells mm⁻², unverified). Parameters are carried as
``phi = log([D, r, K])`` so that positivity holds by construction; every
function that needs physical values exponentiates explicitly.

Nondimensionalisation with scales (L, T, U): x = L x̃, t = T t̃, u = U ũ gives

    ũ_t̃ = (D T / L²) Δ̃ũ + (r T) ũ (1 − ũ U / K)

and the dimensional residual equals (U / T) times the nondimensional one.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

PARAM_NAMES = ("D", "r", "K")


def to_physical(phi):
    """log-parameters -> (D, r, K)."""
    phi = jnp.asarray(phi)
    return jnp.exp(phi[..., 0]), jnp.exp(phi[..., 1]), jnp.exp(phi[..., 2])


def residual(u, u_t, lap_u, phi):
    """Dimensional residual R = u_t − D Δu − r u (1 − u/K); target is zero."""
    d, r, k = to_physical(phi)
    return u_t - d * lap_u - r * u * (1.0 - u / k)


@dataclass(frozen=True)
class Scales:
    """Characteristic length (µm), time (h) and density used for nondimensionalisation."""

    length: float
    time: float
    density: float

    def coefficients(self, phi):
        """Nondimensional groups (D T/L², r T, U/K)."""
        d, r, k = to_physical(phi)
        return d * self.time / self.length**2, r * self.time, self.density / k

    def residual_nd(self, u, u_t, lap_u, phi):
        """Residual in nondimensional variables; multiply by U/T for physical units."""
        a, b, c = self.coefficients(phi)
        return u_t - a * lap_u - b * u * (1.0 - c * u)


def laplacian(u, dx):
    """Five-point Laplacian of a 2-D field with zero-flux (reflecting) edges."""
    p = jnp.pad(u, 1, mode="edge")
    return (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * u) / dx**2


def stable_substeps(dt: float, dx: float, d_max: float, r_max: float) -> int:
    """Explicit-Euler substeps per output interval for diffusivity ≤ d_max, rate ≤ r_max."""
    h = min(0.9 * dx**2 / (4.0 * d_max), 0.5 / r_max)
    return int(np.ceil(dt / h))


def make_simulator(dx: float, dt: float, n_sub: int, pad: int):
    """Return ``simulate(u0, phi, n_frames) -> (n_frames, ny, nx)`` for the field of view.

    The field of view is embedded in a domain padded by ``pad`` cells of zero
    density, with zero flux at the outer edge. The image edge is not a physical
    boundary in these assays, so no condition is imposed there; the padding
    must be wide enough that the front does not reach the outer edge in the
    simulated window. ``n_sub`` must come from ``stable_substeps`` with bounds
    covering every ``phi`` passed in.
    """
    h = dt / n_sub

    def step(u, phi):
        d, r, k = to_physical(phi)
        return jnp.maximum(u + h * (d * laplacian(u, dx) + r * u * (1.0 - u / k)), 0.0)

    def advance(u, phi):
        return jax.lax.fori_loop(0, n_sub, lambda _, v: step(v, phi), u)

    def simulate(u0, phi, n_frames: int):
        big = jnp.pad(u0, pad)

        def body(u, _):
            u = advance(u, phi)
            return u, u[pad:-pad, pad:-pad] if pad else u

        _, frames = jax.lax.scan(body, big, None, length=n_frames)
        return frames

    return jax.jit(simulate, static_argnums=2)
