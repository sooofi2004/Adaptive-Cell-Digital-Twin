"""Track B adapter: CAGA12-GFP reporter in lung-cancer spheroids under interstitial flow.

Source: Rahman et al., 4TU doi:10.4121/971b58bd-3da6-42fc-bc6f-6b5cc978db31 (CC BY 4.0).
Spheroids in GelMA in a microfluidic chip, imaged every 5 h for 70 h under a
pressure drop (0, 20, 30 mbar) and TGF-β (0.1, 1, 10 ng/mL). The flow rate comes
from COMSOL simulations, not measurement.

Observation model. The reporter reads TGF-β/Smad transcriptional activity, not
cell number or density. The observable is the background-corrected mean GFP
intensity in a fixed region around the spheroid, normalised to t = 0 (the
authors' "Normalized" column uses the same fixed-area mean intensity). 8-bit
exports with maxima far below 255 in the inspected frames, so saturation is
not a concern for those.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import least_squares


@dataclass(frozen=True)
class ReporterSeries:
    condition: str
    label: str
    hours: np.ndarray
    normalized: np.ndarray


def parse_table(path: str | Path, condition: str) -> list[ReporterSeries]:
    """All spheroid series in one analysis spreadsheet (first sheet).

    The sheets are hand-made: each block has a spheroid label ("S1", "S3 (top)")
    above a header row containing "Hours" and "Normalized"; rows follow until
    the hours column stops being numeric. Only such blocks are read.
    """
    import pandas as pd

    df = pd.read_excel(path, sheet_name=0, header=None)
    vals = df.to_numpy(dtype=object)
    out = []
    for r, c in zip(*np.nonzero(vals == "Hours"), strict=True):
        header = [str(v).strip() for v in vals[r]]
        if "Normalized" not in header:
            continue
        cn = header.index("Normalized")
        label = next((str(vals[i, c]).strip() for i in range(r - 1, max(r - 4, -1), -1)
                      if str(vals[i, c]).strip().startswith("S")), f"row{r}")
        hours, norm = [], []
        for i in range(r + 1, vals.shape[0]):
            h, n = vals[i, c], vals[i, cn]
            if not isinstance(h, (int, float)) or not isinstance(n, (int, float)) or np.isnan(h):
                break
            hours.append(float(h))
            norm.append(float(n))
        if len(hours) >= 3:
            out.append(ReporterSeries(condition, label, np.array(hours), np.array(norm)))
    return out


def roi_signal(frames: np.ndarray, dilate: int = 15) -> np.ndarray:
    """Normalised background-corrected mean intensity in a fixed spheroid ROI.

    The ROI is the frame-0 spheroid (smoothed image above the midpoint between
    background median and 99th percentile, largest component) dilated by
    ``dilate`` pixels and held fixed; background is the median outside a wider
    dilation.
    """
    g0 = ndi.gaussian_filter(frames[0].astype(float), 4)
    bg0, hi = np.median(g0), np.percentile(g0, 99)
    lab, n = ndi.label(g0 > 0.5 * (bg0 + hi))
    if n == 0:
        raise ValueError("no spheroid found in frame 0")
    core = lab == (np.argmax(ndi.sum(np.ones_like(lab), lab, range(1, n + 1))) + 1)
    roi = ndi.binary_dilation(core, iterations=dilate)
    outside = ~ndi.binary_dilation(core, iterations=4 * dilate)
    sig = np.array([f[roi].mean() - np.median(f[outside]) for f in frames.astype(float)])
    return sig / sig[0]


def load_frames(folder: str | Path) -> np.ndarray:
    files = sorted(Path(folder).glob("*.tif"))
    return np.stack([np.asarray(Image.open(f).convert("L")) for f in files])


def kinetic(t, amp, tau):
    """First-order reporter kinetics normalised to t = 0: 1 + A (1 − e^{−t/τ})."""
    return 1.0 + amp * (1.0 - np.exp(-np.asarray(t) / tau))


def fit_kinetic(t: np.ndarray, f: np.ndarray) -> tuple[float, float, float]:
    """Least-squares (A, τ) and the fit RMSE."""
    out = least_squares(lambda p: kinetic(t, p[0], np.exp(p[1])) - f,
                        [max(f.max() - 1.0, 0.1), np.log(20.0)],
                        bounds=([0.0, np.log(0.5)], [50.0, np.log(1000.0)]))
    amp, tau = out.x[0], float(np.exp(out.x[1]))
    return float(amp), tau, float(np.sqrt(np.mean(out.fun**2)))
