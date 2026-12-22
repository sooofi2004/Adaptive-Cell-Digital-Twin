"""Frame-local MV3 measurements with a frozen frame-zero spatial reference."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from .data import spheroids as sp
from .spatial_phenotype import (
    SPATIAL_FEATURE_VERSION,
    measure_spatial_phenotypes,
    summarize_spatial_dynamics,
)

SETTINGS = dict(window=7, k=3.0, margin=10)
OFFSETS = (-0.5, 0.0, 0.5)
UNITS = {
    "radius": "px",
    "extent": "px",
    "occupied": "px²",
    "dispersed": "px²",
    "core": "px²",
    "speed": "px/h",
    "growth": "px²/h",
    "integrity": "A/A₀",
}
SECTORS = tuple(f"sector_{i}" for i in range(12))
UNITS.update(dict.fromkeys(SECTORS, "px"))


def finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def measure(uid: str, t: float, first: np.ndarray, image: np.ndarray) -> dict:
    """Only the reference and the current frame enter the two legacy batch APIs.

    At zero the reference is repeated to satisfy their two-image minimum.
    Discard batch QC and time derivatives. Neither copy becomes a new observation.
    """
    if (
        first.shape != image.shape
        or image.ndim != 2
        or image.dtype != np.uint8
        or first.dtype != np.uint8
        or (t == 0 and not np.array_equal(first, image))
    ):
        raise ValueError("expected matching uint8 grey images")
    pair = np.stack((first, image))
    obs, _ = sp.extract_frame_observations(pair, **SETTINGS, k_perturbations=OFFSETS)
    o = obs[-1]
    result = measure_spatial_phenotypes(pair, **SETTINGS, k_offsets=OFFSETS)
    f = result["features"]
    s = result["threshold_sensitivity_sd"]
    interior = np.prod(np.array(image.shape) - 2 * SETTINGS["margin"])
    values = {
        "radius": o.r_core_px,
        "extent": o.r_extent90_px,
        "occupied": float(interior * f["texture_positive_fraction"][-1]),
        "dispersed": float(f["dispersed_texture_area_px2"][-1]),
    }
    sd = {
        "radius": o.sigma_core_px,
        "extent": o.sigma_extent_px,
        "occupied": float(interior * s["texture_positive_fraction"][-1]),
        "dispersed": float(s["dispersed_texture_area_px2"][-1]),
    }
    for i, key in enumerate(SECTORS):
        values[key] = finite(f["sector_radius_q90_px"][-1, i])
        sd[key] = finite(s["sector_radius_q90_px"][-1, i])
    flags = []
    if o.extent_censored or result["frame_edge_clipped"][-1]:
        flags.append("edge")
    if result["frame_edge_clipped"][-1]:
        flags.append("spatial_edge")
    if o.extent_censored:
        flags.append("extent_censored")
    if result["core_touches_border"][-1]:
        flags.append("core_border")
    if not result["invasion_burden_denominator_ok"][-1]:
        flags.append("weak_denominator")
    if o.focus_score < 1:
        flags.append("poor_focus")
    return dict(
        uid=uid,
        t=float(t),
        source=hashlib.sha256(image.tobytes()).hexdigest(),
        values=values,
        sd=sd,
        flags=flags,
        version=SPATIAL_FEATURE_VERSION,
        focus=o.focus_score,
        intensity=o.mean_intensity,
        components=o.n_components,
        burden=finite(f["invasion_burden_ratio"][-1]),
        thresholds=int(result["n_thresholds_finite"]["core_area_px2"][-1]),
    )


def read_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        if im.mode not in ("L", "RGB") or im.size != (512, 512):
            raise ValueError(f"unexpected image format at {path.name}")
        return np.asarray(im.convert("L"))


def reveal(uid: str, files: Sequence[Path]) -> Iterator[dict]:
    """The next image isn't decoded until the caller requests the next observation."""
    first = None
    for i, path in enumerate(files):
        image = read_image(path)
        if first is None:
            first = image
        yield measure(uid, i * sp.FRAME_H, first, image)


def eligibility(prefix: list[dict]) -> sp.SeriesQC:
    """Make the inclusion decision once, at the first forecast origin."""
    if len(prefix) != 5:
        raise ValueError("eligibility requires only hours 0 through 4")
    return sp.classify_series_qc(
        np.array([o["values"]["radius"] for o in prefix]),
        np.array([o["values"]["extent"] for o in prefix]),
        n_components=np.array([o["components"] for o in prefix]),
        edge_clipped=np.array(["edge" in o["flags"] for o in prefix]),
        focus_scores=np.array([o["focus"] for o in prefix]),
        mean_intensities=np.array([o["intensity"] for o in prefix]),
    )


def direction(a: dict, b: dict) -> dict:
    """A low index cutoff alone cannot support a heading."""
    radii = np.array([[o["values"].get(k) for k in SECTORS] for o in (a, b)], float)
    d = summarize_spatial_dynamics(np.array([a["t"], b["t"]]), {"sector_radius_q90_px": radii})[
        "directional_front"
    ]
    p = finite(d["directionality_permutation_p"][0])
    status = d["directionality_status"][0]
    if any(censored(o) for o in (a, b)):
        status = "censored"
    elif d["subpixel_motion"][0]:
        status = "subpixel"
    ok = status == "ok"
    return dict(
        status=status,
        p=p,
        index=finite(d["directionality_index"][0]) if ok else None,
        heading_deg=finite(d["preferred_direction_deg"][0])
        if ok and p is not None and p <= 0.05
        else None,
    )


def censored(o: dict) -> bool:
    return bool({"edge", "core_border", "poor_focus"} & set(o["flags"]))


def extract_series(folder: Path) -> tuple[str, dict, list[dict]]:
    """Read the complete hourly release in filename order, failing closed on gaps."""
    import re
    from dataclasses import asdict

    cond = {v: k for k, v in sp.CONDITIONS.items()}[folder.parent.name]
    uid = f"{cond}/{folder.name}"
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".tif", ".jpg"))
    if len(paths) != 26:
        raise ValueError(f"{uid}: expected 26 hourly frames")
    numbers = [re.findall(r"\d+", p.stem) for p in paths]
    if not any(
        all(int(v) == int(col[0]) + i for i, v in enumerate(col))
        for col in zip(*numbers, strict=True)
    ):
        raise ValueError(f"{uid}: nonconsecutive or ambiguous filenames")
    stream = reveal(uid, paths)
    prefix = [next(stream) for _ in range(5)]
    qc = eligibility(prefix)
    series = prefix + list(stream) if qc.usable_for_twin else []
    return uid, asdict(qc), series
