"""Scenario simulation utilities for the MDCK Fisher–KPP digital twin.

The module separates a controllable simulator from the observation/assimilation
layer. Truth trajectories may include time-localised parameter interventions,
while an estimator can be given only masked, noisy observations through
ObservationStream. Units match the MDCK adapter: µm, hours, and cells mm⁻².
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .physics import fisher_kpp as fk


@dataclass(frozen=True)
class Intervention:
    """Multiplicative change applied after start_frame has been reached.

    start_frame is the state index at which the intervention starts. The new
    parameters govern the step from that frame to the next. Multipliers compound
    in chronological order.
    """

    start_frame: int
    d_multiplier: float = 1.0
    r_multiplier: float = 1.0
    k_multiplier: float = 1.0
    label: str = "intervention"


@dataclass(frozen=True)
class ScenarioTrajectory:
    """A simulated trajectory and physical parameters used for each time step."""

    frames: np.ndarray
    phi_by_step: np.ndarray
    dt_h: float
    dx_um: float
    intervention_frames: tuple[int, ...] = ()


def make_initial_condition(
    shape: tuple[int, int] = (50, 50),
    *,
    dx_um: float = 87.6,
    geometry: str = "circular",
    peak_density: float = 2200.0,
    radius_um: float = 700.0,
    center_fraction: tuple[float, float] = (0.5, 0.5),
    edge_width_um: float = 2.0 * 87.6,
) -> np.ndarray:
    """Create a smooth, non-negative synthetic colony density field.

    Supported geometries: circular, elliptical, triangular, gaussian and ring.
    This is a controllable initial condition, not a measured cell-density image.
    """
    if len(shape) != 2 or min(shape) < 4:
        raise ValueError("shape must contain two dimensions, each >= 4")
    if dx_um <= 0 or peak_density <= 0 or radius_um <= 0 or edge_width_um <= 0:
        raise ValueError("dx_um, peak_density, radius_um and edge_width_um must be positive")
    if not all(0.0 < v < 1.0 for v in center_fraction):
        raise ValueError("center_fraction coordinates must be strictly between 0 and 1")

    ny, nx = map(int, shape)
    y = (np.arange(ny) + 0.5) * dx_um
    x = (np.arange(nx) + 0.5) * dx_um
    xx, yy = np.meshgrid(x, y)
    cx, cy = center_fraction[0] * nx * dx_um, center_fraction[1] * ny * dx_um
    X, Y = (xx - cx) / radius_um, (yy - cy) / radius_um

    if geometry == "circular":
        level = np.hypot(X, Y)
        field = 1.0 / (1.0 + np.exp(np.clip(
            (level - 1.0) * radius_um / edge_width_um, -60, 60)))
    elif geometry == "elliptical":
        level = np.sqrt(X**2 + (Y / 0.7)**2)
        field = 1.0 / (1.0 + np.exp(np.clip(
            (level - 1.0) * radius_um / edge_width_um, -60, 60)))
    elif geometry == "triangular":
        level = np.maximum.reduce([
            -Y,
            (np.sqrt(3.0) * X + Y) / 2.0,
            (-np.sqrt(3.0) * X + Y) / 2.0,
        ])
        field = 1.0 / (1.0 + np.exp(np.clip(
            (level - 1.0) * radius_um / edge_width_um, -60, 60)))
    elif geometry == "gaussian":
        field = np.exp(-0.5 * (X**2 + Y**2))
    elif geometry == "ring":
        radial = np.hypot(X, Y)
        field = np.exp(-0.5 * (
            (radial - 1.0) / max(edge_width_um / radius_um, 1e-3)) ** 2)
    else:
        raise ValueError(f"unknown geometry {geometry!r}")

    out = np.asarray(peak_density * field, dtype=np.float64)
    if not np.isfinite(out).all() or out.min() < 0:
        raise RuntimeError("initial-condition generator produced invalid densities")
    return out


def make_initial_condition_like(
    reference: np.ndarray,
    *,
    dx_um: float,
    geometry: str = "circular",
    peak_density: float = 2200.0,
    radius_um: float = 700.0,
    center_fraction: tuple[float, float] = (0.5, 0.5),
    edge_width_um: float | None = None,
) -> np.ndarray:
    """Create a synthetic field on a reference field's exact spatial grid.

    The reference may be one 2-D frame or a 3-D time series. Only its final
    two spatial dimensions are used. Matching this grid is required when the
    synthetic field is assimilated by a Twin trained on that dataset.
    """
    shape = np.asarray(reference).shape
    if len(shape) not in (2, 3) or min(shape[-2:]) < 4:
        raise ValueError("reference must be a 2-D field or a 3-D time series")
    if edge_width_um is None:
        edge_width_um = 2.0 * dx_um
    return make_initial_condition(
        (int(shape[-2]), int(shape[-1])),
        dx_um=dx_um,
        geometry=geometry,
        peak_density=peak_density,
        radius_um=radius_um,
        center_fraction=center_fraction,
        edge_width_um=edge_width_um,
    )


def _parameter_schedule(
    phi: np.ndarray,
    n_future_frames: int,
    interventions: tuple[Intervention, ...] | list[Intervention],
) -> tuple[np.ndarray, tuple[int, ...]]:
    phi0 = np.asarray(phi, dtype=np.float64)
    if phi0.shape != (3,) or not np.isfinite(phi0).all():
        raise ValueError("phi must be a finite vector [log(D), log(r), log(K)]")
    if n_future_frames < 1:
        raise ValueError("n_future_frames must be >= 1")

    events = sorted(interventions, key=lambda x: x.start_frame)
    starts = [int(e.start_frame) for e in events]
    if len(starts) != len(set(starts)):
        raise ValueError("only one intervention may start at each frame")
    for event in events:
        if not 1 <= event.start_frame < n_future_frames:
            raise ValueError("intervention start_frame must be in [1, n_future_frames - 1]")
        mult = np.asarray(
            [event.d_multiplier, event.r_multiplier, event.k_multiplier], dtype=float)
        if not np.isfinite(mult).all() or np.any(mult <= 0):
            raise ValueError("intervention multipliers must be finite and positive")

    schedule = np.empty((n_future_frames, 3), dtype=np.float64)
    current = phi0.copy()
    events_by_frame = {int(e.start_frame): e for e in events}
    for step in range(n_future_frames):
        event = events_by_frame.get(step)
        if event is not None:
            current += np.log([event.d_multiplier, event.r_multiplier, event.k_multiplier])
        schedule[step] = current
    return schedule, tuple(starts)


def simulate_scenario(
    initial_field: np.ndarray,
    phi: np.ndarray,
    n_future_frames: int,
    *,
    dx_um: float,
    dt_h: float = 1.0 / 3.0,
    pad_cells: int = 12,
    interventions: tuple[Intervention, ...] | list[Intervention] = (),
) -> ScenarioTrajectory:
    """Simulate Fisher–KPP with optional piecewise-constant interventions.

    The padded computational domain is retained across intervention boundaries.
    One stable explicit time step is chosen using the largest scheduled D and r.
    Returned frames are cropped to the original field of view.
    """
    u0 = np.asarray(initial_field, dtype=np.float64)
    if u0.ndim != 2 or min(u0.shape) < 4:
        raise ValueError("initial_field must be a two-dimensional field >= 4x4")
    if not np.isfinite(u0).all() or np.any(u0 < 0):
        raise ValueError("initial_field must be finite and non-negative")
    if dx_um <= 0 or dt_h <= 0 or pad_cells < 1:
        raise ValueError("dx_um and dt_h must be positive and pad_cells >= 1")

    phi_steps, starts = _parameter_schedule(phi, n_future_frames, interventions)
    physical = np.exp(phi_steps)
    if not np.isfinite(physical).all() or np.any(physical <= 0):
        raise ValueError("scheduled physical parameters overflowed or became non-positive")
    n_sub = fk.stable_substeps(
        dt_h, dx_um, float(physical[:, 0].max()), float(physical[:, 1].max()))
    h = dt_h / n_sub
    p = int(pad_cells)
    lo, hi = p, -p
    phi_jax = jnp.asarray(phi_steps)
    u_big0 = jnp.pad(jnp.asarray(u0), ((p, p), (p, p)))

    def step(v, current_phi):
        d, growth, capacity = fk.to_physical(current_phi)
        return jnp.maximum(
            v + h * (d * fk.laplacian(v, dx_um)
                     + growth * v * (1.0 - v / capacity)),
            0.0,
        )

    def advance(v, current_phi):
        return jax.lax.fori_loop(0, n_sub, lambda _, x: step(x, current_phi), v)

    def body(v, current_phi):
        nxt = advance(v, current_phi)
        return nxt, nxt[lo:hi, lo:hi]

    run = jax.jit(lambda u, schedule: jax.lax.scan(body, u, schedule))
    _, cropped = run(u_big0, phi_jax)
    future = np.asarray(cropped, dtype=np.float64)
    frames = np.concatenate([u0[None], future], axis=0)
    if frames.shape != (n_future_frames + 1, *u0.shape):
        raise RuntimeError(f"unexpected trajectory shape {frames.shape}")
    if not np.isfinite(frames).all() or frames.min() < 0:
        raise RuntimeError("simulator produced invalid density fields")
    return ScenarioTrajectory(
        frames=frames,
        phi_by_step=phi_steps,
        dt_h=float(dt_h),
        dx_um=float(dx_um),
        intervention_frames=starts,
    )


def scatter_observations(
    shape: tuple[int, int],
    indices: np.ndarray,
    values: np.ndarray,
    *,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Map flat pixel observations back onto a 2-D field for visualisation.

    Unobserved cells are filled with fill_value. This function is for
    presentation only; the estimator continues to receive sparse index/value
    pairs and never receives the imputed display image.
    """
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("shape must contain two positive dimensions")
    idx = np.asarray(indices, dtype=int)
    obs = np.asarray(values, dtype=float)
    n = int(np.prod(shape))
    if idx.ndim != 1 or obs.ndim != 1 or idx.shape != obs.shape:
        raise ValueError("indices and values must be one-dimensional and have equal length")
    if idx.size and (idx.min() < 0 or idx.max() >= n):
        raise ValueError("observation index is outside the field")
    if np.unique(idx).size != idx.size:
        raise ValueError("observation indices must be unique")
    if not np.isfinite(obs).all():
        raise ValueError("observed values must be finite")
    flat = np.full(n, fill_value, dtype=float)
    flat[idx] = obs
    return flat.reshape(shape)


def summarise_trajectory(
    frames: np.ndarray,
    *,
    dx_um: float,
    front_threshold: float,
) -> dict[str, np.ndarray]:
    """Summarise occupied area, equivalent front radius, mass and density."""
    values = np.asarray(frames, dtype=np.float64)
    if values.ndim != 3 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("frames must be a finite, non-negative (time, y, x) array")
    if dx_um <= 0 or front_threshold < 0:
        raise ValueError("dx_um must be positive and front_threshold non-negative")
    occupied = values >= front_threshold
    area_um2 = occupied.sum(axis=(1, 2)) * dx_um**2
    radius_um = np.sqrt(area_um2 / np.pi)
    mass_cells = values.sum(axis=(1, 2)) * (dx_um / 1000.0) ** 2
    mean_density = values.mean(axis=(1, 2))
    max_density = values.max(axis=(1, 2))
    return {
        "occupied_area_mm2": area_um2 / 1e6,
        "equivalent_radius_um": radius_um,
        "integrated_density_cells": mass_cells,
        "mean_density_cells_mm2": mean_density,
        "max_density_cells_mm2": max_density,
    }


def score_scenario_forecast(
    mean: np.ndarray,
    variance: np.ndarray,
    truth: np.ndarray,
    *,
    observation_variance: float,
) -> dict[str, np.ndarray]:
    """Per-horizon RMSE, MAE, 90% Gaussian coverage and interval width.

    Truth is the simulator's hidden trajectory after the forecast origin.
    Observation variance is included only when scoring the noisy measured target.
    """
    prediction = np.asarray(mean, dtype=np.float64)
    var = np.asarray(variance, dtype=np.float64)
    target = np.asarray(truth, dtype=np.float64)
    if prediction.shape != target.shape or var.shape != target.shape or prediction.ndim != 3:
        raise ValueError("mean, variance and truth must share shape (horizon, ny, nx)")
    if observation_variance < 0 or not np.isfinite(observation_variance):
        raise ValueError("observation_variance must be finite and non-negative")
    if not (np.isfinite(prediction).all() and np.isfinite(var).all()
            and np.isfinite(target).all()) or np.any(var < 0):
        raise ValueError("forecast arrays must be finite and variance non-negative")
    error = prediction - target
    sd = np.sqrt(var + observation_variance)
    z90 = 1.6448536269514722
    return {
        "rmse": np.sqrt(np.mean(error**2, axis=(1, 2))),
        "mae": np.mean(np.abs(error), axis=(1, 2)),
        "coverage90": np.mean(np.abs(error) <= z90 * sd, axis=(1, 2)),
        "width90": 2.0 * z90 * np.mean(sd, axis=(1, 2)),
    }
