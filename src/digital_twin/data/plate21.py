"""Frame-local dark object masks for the complete spheroids on control plate 21."""

import numpy as np
from scipy import ndimage as ndi


def choose_components(foreground):
    """Return original and interior-only winners. Do not silently use a clipped object."""
    lab, count = ndi.label(ndi.binary_fill_holes(foreground))
    if not count:
        raise ValueError("no resolved object")
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    original = int(sizes.argmax())
    edges = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    sizes[edges] = 0
    if not sizes.any():
        raise ValueError("no complete interior object")
    return lab == original, lab == int(sizes.argmax())


def masks(gray, fractions=(0.4,)):
    """Use the same smoothing and intensity scale as data.fadu.dark_cores."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("expected a grayscale uint8 image")
    smooth = ndi.gaussian_filter(gray.astype(float), sigma=4)
    low, high = np.percentile(smooth, [0.1, 90])
    if not high > low:
        raise ValueError("no resolved contrast")
    for f in fractions:
        if not 0 < f < 1:
            raise ValueError("invalid fractional threshold")
        yield choose_components(smooth <= low + f * (high - low))
