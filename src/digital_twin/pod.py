"""Proper orthogonal decomposition of density snapshots: u ≈ ū + Φ a."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class POD:
    mean: np.ndarray  # (n_pix,)
    modes: np.ndarray  # (n_pix, q), orthonormal columns
    singular_values: np.ndarray  # (q,)
    energy: np.ndarray  # cumulative explained variance of all modes, (min(n_snap, n_pix),)
    shape: tuple[int, ...]

    @property
    def rank(self) -> int:
        return self.modes.shape[1]

    def project(self, fields: np.ndarray) -> np.ndarray:
        flat = fields.reshape(*fields.shape[: fields.ndim - len(self.shape)], -1)
        return (flat - self.mean) @ self.modes

    def reconstruct(self, coeffs: np.ndarray) -> np.ndarray:
        flat = self.mean + coeffs @ self.modes.T
        return flat.reshape(*coeffs.shape[:-1], *self.shape)

    def truncate(self, q: int) -> POD:
        return POD(self.mean, self.modes[:, :q], self.singular_values[:q], self.energy,
                   self.shape)


def fit_pod(snapshots: np.ndarray, rank: int | None = None, energy: float = 0.999) -> POD:
    """Fit on snapshots of shape (n_snap, *field_shape).

    Rank is the given ``rank`` or the smallest rank reaching the ``energy``
    fraction of variance about the mean. Call with training data only.
    """
    shape = snapshots.shape[1:]
    x = snapshots.reshape(snapshots.shape[0], -1)
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    cum = np.cumsum(s**2) / np.sum(s**2)
    q = rank if rank is not None else int(np.searchsorted(cum, energy) + 1)
    return POD(mean, vt[:q].T, s[:q], cum, shape)
