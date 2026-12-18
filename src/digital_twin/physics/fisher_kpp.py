"""Fisher–KPP reaction–diffusion for Track A (MDCK).

    u_t = D Δu + r u (1 − u / K)

Units follow the data adapter: x in µm, t in h, u in cells mm⁻² for MDCK.
Parameters are carried as ``phi = log([D, r, K])`` so that positivity holds by
construction; every function that needs physical values exponentiates explicitly.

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

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in (self.length, self.time, self.density)):
            raise ValueError("nondimensional scales must be finite and positive")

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
    if u.ndim != 2:
        raise ValueError("laplacian expects a two-dimensional field")
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError("dx must be finite and positive")
    p = jnp.pad(u, 1, mode="edge")
    return (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * u) / dx**2


def stable_substeps(dt: float, dx: float, d_max: float, r_max: float,
                    safety: float = 0.9) -> int:
    """Explicit-Euler substeps per output interval for diffusivity ≤ d_max, rate ≤ r_max.

    With a = h·D/dx², one forward-Euler step of the five-point scheme is

        u_i' = u_i (1 − 4a + h r (1 − u_i/K)) + a Σ_neighbours u_j.

    For 0 ≤ u ≤ K everywhere this is a convex-type combination that stays in [0, K]
    (discrete maximum principle) iff h (4 D/dx² + r) ≤ 1. Separate limits on the
    diffusion and reaction steps are not enough: before Phase 10 the rule
    h = min(0.9 dx²/(4 D_max), 0.5/r_max) allowed h (4 D_max/dx² + r_max) = 1.035 on the
    87.6 µm Track A grid, so densities could exceed K at the edge of the supported
    range (Phase 10 report §3). ``safety`` < 1 keeps a margin.
    Zero diffusion or growth removes only its corresponding constraint.
    """
    values = (dt, dx, d_max, r_max, safety)
    if any(not np.isfinite(v) for v in values):
        raise ValueError("dt, dx, d_max, r_max, and safety must be finite")
    if dt <= 0 or dx <= 0 or d_max < 0 or r_max < 0 or not 0 < safety <= 1:
        raise ValueError(
            "dt and dx must be positive; d_max and r_max non-negative; 0 < safety <= 1"
        )
    rate_bound = 4.0 * d_max / dx**2 + r_max
    if rate_bound == 0:
        return 1
    h = safety / rate_bound
    if r_max > 0:
        h = min(h, 0.5 / r_max)
    return max(1, int(np.ceil(dt / h)))


def make_simulator(dx: float, dt: float, n_sub: int, pad: int):
    """Return ``simulate(u0, phi, n_frames) -> (n_frames, ny, nx)`` for the field of view.

    The field of view is embedded in a domain padded by ``pad`` cells of zero
    density, with zero flux at the outer edge. The image edge is not a physical
    boundary in these assays, so no condition is imposed there; the padding
    must be wide enough that the front does not reach the outer edge in the
    simulated window. ``n_sub`` must come from ``stable_substeps`` with bounds
    covering every ``phi`` passed in.
    """
    if not np.isfinite(dx) or dx <= 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("dx and dt must be finite and positive")
    if isinstance(n_sub, (bool, np.bool_)) or not isinstance(n_sub, (int, np.integer)) \
            or n_sub < 1:
        raise ValueError("n_sub must be a positive integer")
    if isinstance(pad, (bool, np.bool_)) or not isinstance(pad, (int, np.integer)) or pad < 0:
        raise ValueError("pad must be a non-negative integer")
    h = dt / int(n_sub)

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
