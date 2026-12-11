"""Track B adapter: MV3 spheroid invasion time-lapse (van der Net, Rahman et al., 4TU).

Source: doi:10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c (CC BY 4.0). The
release contains raw hourly bright-field time series only for MV3 spheroids
in 2.4 mg/mL collagen (control, MMP inhibitor, TGF-β); A549 and the other
matrices are present only as analysis outputs. Each spheroid folder holds
one spheroid followed over time, so the series are longitudinal.

Images are 8-bit grey (stored as identical RGB channels), 512 × 512, with
no physical pixel size in the files, so lengths are in pixels and the
observable is reported relative to the first frame.

Observation model. Bright-field intensity is not cell density. The twin
observes the projected area covered by cells, found from local texture
(cells produce intensity variation; the collagen background is smooth), as
an effective radius R = sqrt(area / π). Disseminated cells that touch the
main body count towards the area; isolated cells do not.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

CONDITIONS = {"control": "MV3_Ctrl", "mmp_inhibitor": "MV3_MMP",
              "tgf_beta": "TGF-beta full stack"}
FRAME_H = 1.0


@dataclass(frozen=True)
class SpheroidSeries:
    condition: str
    spheroid: str
    frames: np.ndarray  # (T, ny, nx) uint8
    t_h: np.ndarray


def load_series(root: str | Path, condition: str, spheroid: str) -> SpheroidSeries:
    folder = Path(root) / CONDITIONS[condition] / spheroid
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".tif", ".jpg"))
    if not files:
        raise FileNotFoundError(f"no images in {folder}")
    frames = np.stack([np.asarray(Image.open(f).convert("L")) for f in files])
    return SpheroidSeries(condition, spheroid, frames, np.arange(len(files)) * FRAME_H)


def list_spheroids(root: str | Path, condition: str) -> list[str]:
    folder = Path(root) / CONDITIONS[condition]
    return sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name.startswith("S"))


def occupied_mask(gray: np.ndarray, window: int = 7, k: float = 3.0) -> np.ndarray:
    """Cell-covered region of one bright-field frame (largest connected component).

    1. Divide by a smooth background (median of an 8× downsampled image) to
       remove uneven illumination.
    2. Local standard deviation in a ``window``-pixel box.
    3. Threshold at median + k·MAD of that map (robust to the background level).
    4. Close, fill holes and keep the largest component that does not touch
       the image border (illumination artefacts at the edge are textured too);
       if every component touches the border, keep the largest.
    """
    g = gray.astype(float) + 1.0
    small = g[::8, ::8]
    bg = ndi.zoom(ndi.median_filter(small, size=9), 8, order=1)[: g.shape[0], : g.shape[1]]
    g = g / bg
    m = ndi.uniform_filter(g, window)
    sd = np.sqrt(np.clip(ndi.uniform_filter(g * g, window) - m * m, 0.0, None))
    med = np.median(sd)
    mad = 1.4826 * np.median(np.abs(sd - med))
    mask = ndi.binary_fill_holes(ndi.binary_closing(sd > med + k * mad, iterations=3))
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = np.asarray(ndi.sum(mask, lab, range(1, n + 1)), dtype=float)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    interior = sizes.copy()
    interior[[b - 1 for b in border if b > 0]] = 0.0
    pick = interior if interior.max() > 0 else sizes
    return lab == (int(np.argmax(pick)) + 1)


def effective_radius(frames: np.ndarray, **kw) -> np.ndarray:
    """Effective radius in pixels, sqrt(area / π), per frame.

    The texture window widens the mask by about half its width (≈ 3–5 px for
    the default 7 px window, measured on synthetic discs in the tests).
    """
    return np.array([np.sqrt(occupied_mask(f, **kw).sum() / np.pi) for f in frames])


def quality_check(radius: np.ndarray, max_drop: float = 0.15) -> tuple[bool, str]:
    """Flag series whose radius drops by more than ``max_drop`` · R_0 between frames.

    A connected projected area should not shrink abruptly; such drops come from
    segmentation failures (artefacts at t = 0, or cells dispersing into
    disconnected pieces, as in the TGF-β condition). Flagged series are excluded
    from evaluation, with the reason recorded.
    """
    drop = -np.diff(radius) / radius[0]
    if drop.max() > max_drop:
        k = int(np.argmax(drop)) + 1
        return False, f"radius drops {drop.max():.0%} of R0 at frame {k}"
    return True, "ok"
