"""Proper orthogonal decomposition of snapshots: u ≈ ū + Φ a."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class POD:
    mean: np.ndarray  # (n_pix,)
    modes: np.ndarray  # (n_pix, q), orthonormal columns
    singular_values: np.ndarray  # (q,)
    energy: np.ndarray  # full cumulative explained variance
    shape: tuple[int, ...]

    def __post_init__(self):
        shape = tuple(self.shape)
        if not shape or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1
            for v in shape
        ):
            raise ValueError("POD field shape must contain positive integer dimensions")
        mean = np.asarray(self.mean, dtype=float)
        modes = np.asarray(self.modes, dtype=float)
        singular = np.asarray(self.singular_values, dtype=float)
        energy = np.asarray(self.energy, dtype=float)
        n_pix = int(np.prod(shape))
        if mean.shape != (n_pix,) or modes.ndim != 2 or modes.shape[0] != n_pix:
            raise ValueError("POD mean and mode dimensions are inconsistent with field shape")
        q = modes.shape[1]
        if q < 1 or singular.shape != (q,) or energy.ndim != 1 or energy.size < q:
            raise ValueError("POD must contain at least one mode and matching singular values")
        if not all(np.all(np.isfinite(v)) for v in (mean, modes, singular, energy)):
            raise ValueError("POD arrays must be finite")
        if np.any(singular < 0) or np.any(energy < -1e-12) or np.any(energy > 1 + 1e-8):
            raise ValueError("POD singular values and cumulative energy are out of range")
        if np.any(np.diff(energy) < -1e-10):
            raise ValueError("POD cumulative energy must be non-decreasing")
        if not np.allclose(modes.T @ modes, np.eye(q), atol=1e-6):
            raise ValueError("POD modes must have orthonormal columns")
        object.__setattr__(self, "mean", mean.copy())
        object.__setattr__(self, "modes", modes.copy())
        object.__setattr__(self, "singular_values", singular.copy())
        object.__setattr__(self, "energy", energy.copy())
        object.__setattr__(self, "shape", shape)

    @property
    def rank(self) -> int:
        return self.modes.shape[1]

    def project(self, fields: np.ndarray) -> np.ndarray:
        fields = np.asarray(fields, dtype=float)
        ndim = len(self.shape)
        if fields.ndim < ndim or tuple(fields.shape[-ndim:]) != self.shape:
            raise ValueError(f"fields must end in spatial shape {self.shape}")
        if not np.all(np.isfinite(fields)):
            raise ValueError("fields to project must be finite")
        flat = fields.reshape(*fields.shape[:-ndim], -1)
        return (flat - self.mean) @ self.modes

    def reconstruct(self, coeffs: np.ndarray) -> np.ndarray:
        coeffs = np.asarray(coeffs, dtype=float)
        if coeffs.ndim < 1 or coeffs.shape[-1] != self.rank:
            raise ValueError(f"coefficients must have final dimension {self.rank}")
        if not np.all(np.isfinite(coeffs)):
            raise ValueError("POD coefficients must be finite")
        flat = self.mean + coeffs @ self.modes.T
        return flat.reshape(*coeffs.shape[:-1], *self.shape)

    def truncate(self, q: int) -> POD:
        if isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer)):
            raise TypeError("truncation rank must be an integer")
        if q < 1 or q > self.rank:
            raise ValueError(f"truncation rank must lie in 1..{self.rank}")
        return POD(self.mean, self.modes[:, :q], self.singular_values[:q], self.energy, self.shape)


def fit_pod(snapshots: np.ndarray, rank: int | None = None, energy: float = 0.999) -> POD:
    """Fit POD on snapshots shaped (n_snapshots, *field_shape).

    Fit this basis on training experiments only. An explicit rank must not
    exceed the algebraic maximum min(n_snapshots - 1, n_pixels).
    """
    snapshots = np.asarray(snapshots, dtype=float)
    if snapshots.ndim < 2 or snapshots.shape[0] < 2 or any(v < 1 for v in snapshots.shape[1:]):
        raise ValueError("snapshots must have shape (n>=2, *non-empty field_shape)")
    if not np.all(np.isfinite(snapshots)):
        raise ValueError("POD snapshots must be finite")
    if not np.isfinite(energy) or not 0.0 < energy <= 1.0:
        raise ValueError("energy threshold must lie in (0, 1]")
    shape = snapshots.shape[1:]
    x = snapshots.reshape(snapshots.shape[0], -1)
    mean = x.mean(axis=0)
    _, singular, vt = np.linalg.svd(x - mean, full_matrices=False)
    variance = singular**2
    total = float(variance.sum())
    if not np.isfinite(total) or total <= np.finfo(float).eps:
        raise ValueError("POD snapshots contain no resolvable variation")
    cumulative = np.cumsum(variance) / total
    max_rank = min(snapshots.shape[0] - 1, x.shape[1])
    if rank is None:
        q = min(int(np.searchsorted(cumulative, energy) + 1), max_rank)
    else:
        if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)):
            raise TypeError("POD rank must be an integer")
        if rank < 1 or rank > max_rank:
            raise ValueError(f"POD rank must lie in 1..{max_rank}")
        q = int(rank)
    return POD(mean, vt[:q].T, singular[:q], cumulative, shape)
