"""Descriptive checks on the measured component, independent of forecast fitting."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from math import hypot, pi, sqrt
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .data import spheroids as sp
from .mv3_frames import OFFSETS, SETTINGS, read_image

NOMINAL = SETTINGS["k"]
THRESHOLDS = tuple(NOMINAL + d for d in OFFSETS)


@dataclass(frozen=True)
class MaskFrame:
    hour: int
    image: np.ndarray
    masks: dict[float, np.ndarray]


def checked_frame(root: Path, uid: str, obs: dict) -> MaskFrame:
    """Open one revealed frame and check that its pixels produced this observation."""
    condition, sid = uid.split("/")
    if condition not in sp.CONDITIONS or not re.fullmatch(r"S[0-9]+", sid) or obs["uid"] != uid:
        raise ValueError("invalid MV3 series")
    hour = int(obs["t"])
    if hour != obs["t"] or not 0 <= hour <= 25:
        raise ValueError("expected an hourly observation in the 4TU release")
    folder = root / sp.CONDITIONS[condition] / sid
    paths = [
        p for p in folder.glob(f"{sid}_s*t{hour + 1:02d}.*") if p.suffix.lower() in (".tif", ".jpg")
    ]
    if len(paths) != 1:
        raise ValueError(f"{uid} hour {hour} needs exactly one source image")
    image = read_image(paths[0])
    if hashlib.sha256(image.tobytes()).hexdigest() != obs["source"]:
        raise ValueError(f"{uid} hour {hour} differs from the measured source")
    masks = {k: sp.occupied_mask(image, window=SETTINGS["window"], k=k) for k in THRESHOLDS}
    if not np.isclose(sqrt(masks[NOMINAL].sum() / pi), obs["values"]["radius"], rtol=0, atol=1e-8):
        raise ValueError("nominal mask area disagrees with the cached measurement")
    return MaskFrame(hour, image, masks)


def overlap(previous: np.ndarray, current: np.ndarray) -> dict:
    """Compare masks without registration. An unresolved comparison stays missing."""
    if (
        previous.ndim != 2
        or previous.shape != current.shape
        or previous.dtype != bool
        or current.dtype != bool
    ):
        raise ValueError("expected matching two-dimensional Boolean masks")
    if not previous.any() or not current.any():
        return dict(iou=None, previous_retained=None, current_inside=None, shift_px=None)
    intersection = int(np.count_nonzero(previous & current))
    before = int(previous.sum())
    after = int(current.sum())
    dy, dx = np.subtract(ndi.center_of_mass(current), ndi.center_of_mass(previous))
    return dict(
        iou=intersection / (before + after - intersection),
        previous_retained=intersection / before,
        current_inside=intersection / after,
        shift_px=hypot(dy, dx),
    )


def continuity_rows(root: Path, uid: str, series: list[dict]) -> Iterator[dict]:
    """Emit one row per revealed hour and threshold, each with its own frame-zero area."""
    previous = None
    for i, obs in enumerate(series):
        if obs["t"] != i:
            raise ValueError("expected consecutive hours starting at zero")
        frame = checked_frame(root, uid, obs)
        if previous is None:
            initial = {k: int(mask.sum()) for k, mask in frame.masks.items()}
        for k, mask in frame.masks.items():
            area = int(mask.sum())
            fraction = area / initial[k] if initial[k] and area else None
            metrics = overlap(previous.masks[k], mask) if previous is not None else {}
            yield dict(uid=uid, hour=i, k=k, area_px2=area, area_fraction=fraction, **metrics)
        previous = frame
