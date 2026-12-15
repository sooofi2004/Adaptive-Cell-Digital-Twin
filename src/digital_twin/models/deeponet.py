"""Function-to-function physics-informed DeepONet.

    ũ(x̃, ỹ, t̃_k + Δt̃) = G(a_k, θ; x̃, ỹ, Δt̃) = Σ_i b_i(a_k, θ) τ_i(x̃, ỹ, Δt̃) + b_0

The branch encodes the current field through its POD coefficients ``a_k`` and
the log-parameters ``θ``; the trunk encodes the query location and forecast
horizon. All variables are nondimensional (see ``physics.fisher_kpp.Scales``).
Spatial and temporal derivatives act on the trunk only, so the PDE residual
needs one Hessian of the trunk per query point, shared across branch inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


def mlp_init(key, sizes):
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for k, m, n in zip(keys, sizes[:-1], sizes[1:], strict=True):
        params.append((jax.random.normal(k, (m, n)) * jnp.sqrt(2.0 / (m + n)), jnp.zeros(n)))
    return params


def mlp_apply(params, x, act=jnp.tanh):
    for w, b in params[:-1]:
        x = act(x @ w + b)
    w, b = params[-1]
    return x @ w + b


@dataclass(frozen=True)
class OperatorConfig:
    n_coeffs: int
    n_params: int = 3
    width: int = 128
    depth: int = 3
    latent: int = 100

    def __post_init__(self):
        for name, value in (("n_coeffs", self.n_coeffs), ("n_params", self.n_params),
                            ("width", self.width), ("depth", self.depth),
                            ("latent", self.latent)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be a positive integer")
            if value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_params != 3:
            raise ValueError("the Fisher-KPP branch requires exactly three log-parameters")


def init_operator(key, cfg: OperatorConfig):
    kb, kt = jax.random.split(key)
    hidden = [cfg.width] * cfg.depth
    return {
        "branch": mlp_init(kb, [cfg.n_coeffs + cfg.n_params, *hidden, cfg.latent]),
        "trunk": mlp_init(kt, [3, *hidden, cfg.latent]),
        "bias": jnp.zeros(()),
    }


def branch(params, coeffs, theta):
    """coeffs (..., q), theta (..., 3) standardised -> (..., latent)."""
    return mlp_apply(params["branch"], jnp.concatenate([coeffs, theta], axis=-1))


def trunk(params, xyt):
    """xyt (3,) -> (latent,)."""
    return mlp_apply(params["trunk"], xyt)


def predict(params, coeffs, theta, xyt):
    """Predictions for S inputs at P query points: (S,q), (S,3), (P,3) -> (S,P)."""
    if coeffs.ndim != 2 or theta.ndim != 2 or xyt.ndim != 2:
        raise ValueError("coeffs, theta and xyt must be two-dimensional")
    if coeffs.shape[0] != theta.shape[0] or coeffs.shape[1] < 1 or theta.shape[1] != 3:
        raise ValueError("branch inputs must have shapes (S,q) and (S,3)")
    if xyt.shape[0] < 1 or xyt.shape[1] != 3:
        raise ValueError("trunk coordinates must have shape (P,3) with P >= 1")
    b = branch(params, coeffs, theta)
    t = jax.vmap(lambda p: trunk(params, p))(xyt)
    return b @ t.T + params["bias"]


def trunk_derivatives(params, xyt):
    """Trunk value, d/dt, d²/dx² + d²/dy² at one point; each (latent,)."""
    f = lambda p: trunk(params, p)  # noqa: E731
    val = f(xyt)
    jac = jax.jacfwd(f)(xyt)  # (latent, 3)
    hess = jax.jacfwd(jax.jacrev(f))(xyt)  # (latent, 3, 3)
    return val, jac[:, 2], hess[:, 0, 0] + hess[:, 1, 1]


def pde_fields(params, coeffs, theta, xyt):
    """u, u_t, Δu at query points for each input: each (S, P), nondimensional."""
    b = branch(params, coeffs, theta)
    val, dt, lap = jax.vmap(lambda p: trunk_derivatives(params, p))(xyt)
    return b @ val.T + params["bias"], b @ dt.T, b @ lap.T


@dataclass(frozen=True)
class ThetaScaler:
    """Standardises log-parameters for the branch input."""

    mean: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        mean = np.asarray(self.mean, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        if mean.shape != (3,) or scale.shape != (3,):
            raise ValueError("theta scaler mean and scale must be three-vectors")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)) \
                or np.any(scale <= 0):
            raise ValueError("theta scaler values must be finite and scale strictly positive")
        object.__setattr__(self, "mean", mean.copy())
        object.__setattr__(self, "scale", scale.copy())

    def __call__(self, phi):
        phi = np.asarray(phi, dtype=float)
        if phi.shape[-1:] != (3,) or not np.all(np.isfinite(phi)):
            raise ValueError("log-parameter input must be finite with last dimension three")
        return (phi - self.mean) / self.scale
