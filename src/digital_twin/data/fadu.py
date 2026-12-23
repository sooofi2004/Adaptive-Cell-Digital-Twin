"""Dark-core measurements for the FaDu bright-field H1 study only."""

import numpy as np
from scipy import ndimage as ndi

FRACTIONS = tuple(i / 20 for i in range(1, 13))


def largest_filled(mask):
    labels, count = ndi.label(ndi.binary_fill_holes(mask))
    if not count:
        return np.zeros_like(mask, dtype=bool)
    return labels == (1 + np.bincount(labels.ravel())[1:].argmax())


def dark_cores(gray, fractions):
    """Segment at a fraction of the smoothed image's robust intensity range."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("Expected a grayscale uint8 image")
    smooth = ndi.gaussian_filter(gray.astype(float), sigma=4)
    low, high = np.percentile(smooth, [0.1, 90])
    for fraction in fractions:
        if not 0 < fraction < 1:
            raise ValueError("Fraction must be between zero and one")
        if high <= low:
            yield np.zeros_like(gray, dtype=bool)
        else:
            yield largest_filled(smooth <= low + fraction * (high - low))


def dark_core(gray, fraction):
    """Use a fixed cutoff learned on separate training pairs."""
    return next(dark_cores(gray, [fraction]))
