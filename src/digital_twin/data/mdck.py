"""Track A adapter: MDCK barrier-assay density fields.

The processed files ``U_total_<k>.mat`` hold one variable ``U_<k>`` of shape
``(77 * 150 * 150, 1)``. Inspection (``scripts/inspect_mdck.py``) shows the
vector is time-major: block ``i`` is frame ``i`` and, within a frame, ``x``
varies fastest. A C-order reshape to ``(T, ny, nx)`` therefore recovers the
fields with axis 1 = y and axis 2 = x.

Grid and units are verified against the dataset paper (Liu et al.,
arXiv:2309.01476) and the Zenodo record (CC BY 4.0): 20-min imaging, a
4380 µm square field of view, and nuclei counted in 58.4 µm boxes with 50 %
overlap, i.e. a 29.2 µm stride. One cell per box is 293.2 cells mm⁻², the
smallest positive value in the files, so densities are cells mm⁻². The
processed files equal the transposed frames of the official CSV export
(density(x_i, y_j)), checked frame by frame for all 616 frames.

Coordinates are cell centres, x_i = (i + ½)·L/N with L = 4380 µm and N = 150,
so the spacing is 29.2 µm and the centres run from 14.6 to 4365.4 µm. The
spacing is fixed by the box stride and by the authors' own code
(github.com/liuyue002/woundhealing at 9ec85a9: ``process_experimental_data.m``
converts grid index to µm with 29.2 and plots the field over [0, N·29.2];
``woundhealing_2d.m`` uses dx = L/N in its stencil). The half-cell offset is
an inference, not stated in the sources: 150 boxes of 58.4 µm at a 29.2 µm
stride span 4409 µm, more than the field, so the 150 samples tile [0, L] as
cells rather than spanning it endpoint to endpoint. Before protocol v2 the
loader used ``linspace(0, L, N)`` (29.396 µm spacing), which overstated
lengths by 0.67 % and fitted diffusivities by 1.35 %.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import io, ndimage

NX = NY = 150
NT = 77
DOMAIN_UM = 4380.0
FRAME_MIN = 20.0
EXPERIMENTS = tuple(range(1, 9))

# Paper and original notebook: four circular and four triangular initial conditions.
# load_experiment() re-derives the geometry from the data and refuses a mismatch.
EXPECTED_GEOMETRY = {k: ("circular" if k in (1, 2, 5, 6) else "triangular") for k in EXPERIMENTS}


@dataclass(frozen=True)
class MDCKExperiment:
    index: int
    geometry: str
    density: np.ndarray  # (T, ny, nx)
    x_um: np.ndarray  # (nx,)
    y_um: np.ndarray  # (ny,)
    t_h: np.ndarray  # (T,) hours since first frame

    @property
    def dx_um(self) -> float:
        return float(self.x_um[1] - self.x_um[0])

    @property
    def dt_h(self) -> float:
        return float(self.t_h[1] - self.t_h[0])

    def downsample(self, factor: int) -> MDCKExperiment:
        """Block-average by an integer factor; coordinates become block centres."""
        if NX % factor or NY % factor:
            raise ValueError(f"factor {factor} must divide {NX}")
        t, ny, nx = self.density.shape
        d = self.density.reshape(t, ny // factor, factor, nx // factor, factor).mean(axis=(2, 4))
        x = self.x_um.reshape(-1, factor).mean(axis=1)
        y = self.y_um.reshape(-1, factor).mean(axis=1)
        return MDCKExperiment(self.index, self.geometry, d, x, y, self.t_h)


def classify_geometry(frame: np.ndarray) -> str:
    """Circular or triangular from the occupied region of one frame.

    Uses the ratio of the largest to smallest centroid-to-boundary distance:
    about 1 for a disc and about 2 for an equilateral triangle.
    """
    mask = ndimage.binary_opening(frame > 0, iterations=2)
    boundary = mask ^ ndimage.binary_erosion(mask)
    cy, cx = ndimage.center_of_mass(mask)
    by, bx = np.nonzero(boundary)
    d = np.hypot(by - cy, bx - cx)
    return "triangular" if d.max() / d.min() > 1.5 else "circular"


def load_experiment(index: int, data_dir: str | Path) -> MDCKExperiment:
    if index not in EXPERIMENTS:
        raise ValueError(f"experiment index must be one of {EXPERIMENTS}, got {index}")
    path = Path(data_dir) / f"U_total_{index}.mat"
    raw = io.loadmat(path)[f"U_{index}"]
    if raw.shape != (NT * NY * NX, 1):
        raise ValueError(f"{path}: unexpected shape {raw.shape}")
    density = np.asarray(raw[:, 0], dtype=np.float64).reshape(NT, NY, NX)
    if not np.isfinite(density).all() or density.min() < 0:
        raise ValueError(f"{path}: non-finite or negative densities")
    geometry = classify_geometry(density[0])
    if geometry != EXPECTED_GEOMETRY[index]:
        raise ValueError(f"{path}: data look {geometry}, expected {EXPECTED_GEOMETRY[index]}")
    grid = cell_centres_um(NX)
    t_h = np.arange(NT) * FRAME_MIN / 60.0
    return MDCKExperiment(index, geometry, density, grid, grid.copy(), t_h)


def cell_centres_um(n: int = NX, extent_um: float = DOMAIN_UM) -> np.ndarray:
    """Centres of ``n`` equal cells tiling [0, extent_um]."""
    return (np.arange(n) + 0.5) * (extent_um / n)


def load_all(data_dir: str | Path, downsample: int = 1) -> dict[int, MDCKExperiment]:
    out = {}
    for k in EXPERIMENTS:
        exp = load_experiment(k, data_dir)
        out[k] = exp.downsample(downsample) if downsample > 1 else exp
    return out
