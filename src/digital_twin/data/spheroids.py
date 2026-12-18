"""Track B adapter: MV3 spheroid invasion time-lapse (van der Net, Rahman et al., 4TU).

Source: doi:10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c (CC BY 4.0). The
release contains raw hourly bright-field time series only for MV3 spheroids
in 2.4 mg/mL collagen (control, MMP inhibitor, TGF-β); A549 and the other
matrices are present only as analysis outputs. Each spheroid folder holds
one spheroid followed over time, so the series are longitudinal.

Images are 8-bit grey (stored as identical RGB channels), 512 × 512, with
no physical pixel size in the files, so lengths are in pixels and the
observable is reported relative to the first frame.

Observation models. Bright-field intensity is not cell density. Cells are
found from local texture (cells produce intensity variation; the collagen
background is smooth). Two radii are derived:

* effective radius sqrt(area / π) of the connected cell-covered region:
  disseminated cells that touch the main body count, isolated cells do not;
* extent radius enclosing 90 % of textured pixels around the frame-0 centre,
  which still works when cells disperse into separate pieces.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

CONDITIONS = {"control": "MV3_Ctrl", "mmp_inhibitor": "MV3_MMP", "tgf_beta": "TGF-beta full stack"}
FRAME_H = 1.0
QC_CATEGORIES = (
    "valid",
    "possible_biological_disintegration",
    "segmentation_failure",
    "out_of_field_or_edge_clipping",
    "focus_or_illumination_failure",
    "uncertain_manual_review",
)


@dataclass(frozen=True)
class SpheroidSeries:
    condition: str
    spheroid: str
    frames: np.ndarray  # (T, ny, nx) uint8
    t_h: np.ndarray
    dataset_id: str = "a549_mv3_spheroids"
    source_doi: str = "10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c"
    source_version: str = "2024"
    cell_line: str = "MV3"
    matrix_type: str = "collagen"
    matrix_concentration_mg_ml: float | None = 2.4
    experiment_id: str = "unknown"
    pixel_size_um: float | None = None
    frame_paths: tuple[str, ...] = ()
    licence: str = "CC BY 4.0"

    def __post_init__(self):
        if (
            self.condition not in CONDITIONS
            or not isinstance(self.spheroid, str)
            or not self.spheroid.strip()
        ):
            raise ValueError("series must have a known condition and non-empty spheroid ID")
        frames = np.asarray(self.frames)
        times = np.asarray(self.t_h, dtype=float)
        if frames.ndim != 3 or frames.shape[0] < 2 or min(frames.shape[1:]) < 16:
            raise ValueError("frames must have shape (T>=2, height>=16, width>=16)")
        if (
            not np.issubdtype(frames.dtype, np.number)
            or not np.all(np.isfinite(frames))
            or np.any(frames < 0)
            or np.any(frames > 255)
        ):
            raise ValueError("bright-field frames must contain finite values in [0, 255]")
        if (
            times.shape != (frames.shape[0],)
            or not np.all(np.isfinite(times))
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("frame times must be finite, strictly increasing and match frames")
        object.__setattr__(self, "frames", frames.astype(np.uint8, copy=True))
        object.__setattr__(self, "t_h", times.copy())
        if self.pixel_size_um is not None and (
            not np.isfinite(self.pixel_size_um) or self.pixel_size_um <= 0
        ):
            raise ValueError("pixel_size_um must be positive when provided")


@dataclass(frozen=True)
class FrameObservation:
    """Structured per-frame phenotype observation with uncertainty and QC flags."""

    frame_index: int
    t_h: float
    r_core_px: float
    r_extent90_px: float
    rho_core: float
    rho_extent: float
    dispersion_gap: float
    sigma_core_px: float
    sigma_extent_px: float
    sigma_rho_core: float
    sigma_rho_extent: float
    n_components: int
    edge_clipped: bool
    extent_censored: bool
    focus_score: float
    mean_intensity: float
    qc_flag: str
    source_image: str = ""
    dataset_id: str = "a549_mv3_spheroids"
    cell_line: str = "MV3"
    matrix_type: str = "collagen"
    matrix_concentration_mg_ml: float | None = 2.4
    treatment: str = ""
    experiment_id: str = "unknown"
    spheroid_id: str = ""
    pixel_size_um: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SeriesQC:
    """Documented QC classification replacing binary radius-drop exclusion."""

    category: str
    usable_for_twin: bool
    reason: str
    core_drop_fraction: float
    max_drop_frame: int | None
    extent_retained_at_drop: float | None
    edge_clipped_frames: int

    def __post_init__(self):
        if self.category not in QC_CATEGORIES:
            raise ValueError(f"unknown QC category {self.category!r}")


def load_series(root: str | Path, condition: str, spheroid: str) -> SpheroidSeries:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown spheroid condition {condition!r}")
    if not isinstance(spheroid, str) or not spheroid.strip():
        raise ValueError("spheroid ID must be a non-empty string")
    folder = Path(root) / CONDITIONS[condition] / spheroid
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".tif", ".jpg"))
    if not files:
        raise FileNotFoundError(f"no images in {folder}")
    frames = np.stack([np.asarray(Image.open(f).convert("L")) for f in files])
    return SpheroidSeries(
        condition,
        spheroid,
        frames,
        np.arange(len(files)) * FRAME_H,
        frame_paths=tuple(str(f) for f in files),
    )


def list_spheroids(root: str | Path, condition: str) -> list[str]:
    folder = Path(root) / CONDITIONS[condition]
    return sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name.startswith("S"))


def textured(gray: np.ndarray, window: int = 7, k: float = 3.0) -> np.ndarray:
    """Pixels with cell-like texture (no connectivity requirement).

    1. Divide by a smooth background (median of an 8× downsampled image) to
       remove uneven illumination.
    2. Local standard deviation in a ``window``-pixel box.
    3. Threshold at median + k·MAD of that map (robust to the background level).
    """
    gray = np.asarray(gray)
    if (
        gray.ndim != 2
        or min(gray.shape) < 16
        or not np.issubdtype(gray.dtype, np.number)
        or not np.all(np.isfinite(gray))
    ):
        raise ValueError("textured expects a finite 2-D grayscale image of at least 16x16")
    if (
        isinstance(window, (bool, np.bool_))
        or not isinstance(window, (int, np.integer))
        or window < 1
        or window % 2 == 0
    ):
        raise ValueError("texture window must be a positive odd integer")
    if not np.isfinite(k) or k < 0:
        raise ValueError("texture threshold multiplier k must be finite and non-negative")
    g = gray.astype(float) + 1.0
    small = g[::8, ::8]
    bg = ndi.zoom(ndi.median_filter(small, size=9), 8, order=1)[: g.shape[0], : g.shape[1]]
    g = g / bg
    m = ndi.uniform_filter(g, window)
    sd = np.sqrt(np.clip(ndi.uniform_filter(g * g, window) - m * m, 0.0, None))
    med = np.median(sd)
    mad = 1.4826 * np.median(np.abs(sd - med))
    return sd > med + k * mad


def occupied_mask(gray: np.ndarray, window: int = 7, k: float = 3.0) -> np.ndarray:
    """Connected cell-covered region of one bright-field frame.

    Textured pixels (``textured``) are closed and hole-filled; the largest
    component that does not touch the image border is kept (illumination
    artefacts at the edge are textured too); if every component touches the
    border, the largest is kept.
    """
    mask = ndi.binary_fill_holes(ndi.binary_closing(textured(gray, window, k), iterations=3))
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = np.asarray(ndi.sum(mask, lab, range(1, n + 1)), dtype=float)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    interior = sizes.copy()
    interior[[b - 1 for b in border if b > 0]] = 0.0
    pick = interior if interior.max() > 0 else sizes
    return lab == (int(np.argmax(pick)) + 1)


def extent_radius(frames: np.ndarray, q: float = 0.9, margin: int = 10, **kw) -> np.ndarray:
    """Radius around the frame-0 spheroid centre enclosing a fraction q of textured pixels.

    Robust to cells that disperse into disconnected pieces (TGF-β). Pixels
    within ``margin`` of the image edge are ignored. The radius saturates once
    cells fill the field of view, and isolated debris inflates it; both are
    limits of this observable.
    """
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[0] < 1 or not np.all(np.isfinite(frames)):
        raise ValueError("extent_radius expects finite frames shaped (time, height, width)")
    if not np.isfinite(q) or not 0.0 < q <= 1.0:
        raise ValueError("extent quantile q must lie in (0, 1]")
    if (
        isinstance(margin, (bool, np.bool_))
        or not isinstance(margin, (int, np.integer))
        or margin < 0
    ):
        raise ValueError("margin must be a non-negative integer")
    ny, nx = frames.shape[1:]
    if 2 * margin >= min(ny, nx):
        raise ValueError("margin leaves no valid interior image region")
    mask0 = occupied_mask(frames[0], **kw)
    if not mask0.any():
        raise ValueError("frame zero has no connected spheroid mask")
    cy, cx = ndi.center_of_mass(mask0)
    yy, xx = np.mgrid[:ny, :nx]
    dist = np.hypot(yy - cy, xx - cx)
    inner = np.ones((ny, nx), bool)
    if margin:
        inner[:margin] = inner[-margin:] = False
        inner[:, :margin] = inner[:, -margin:] = False
    out = []
    for f in frames:
        d = dist[textured(f, **kw) & inner]
        out.append(np.quantile(d, q) if d.size else 0.0)
    return np.asarray(out)


def effective_radius(frames: np.ndarray, **kw) -> np.ndarray:
    """Effective radius in pixels, sqrt(area / π), per frame.

    The texture window widens the mask by about half its width (≈ 3–5 px for
    the default 7 px window, measured on synthetic discs in the tests).
    """
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[0] < 1 or not np.all(np.isfinite(frames)):
        raise ValueError("effective_radius expects finite frames shaped (time, height, width)")
    return np.array([np.sqrt(occupied_mask(f, **kw).sum() / np.pi) for f in frames])


def quality_check(radius: np.ndarray, max_drop: float = 0.15) -> tuple[bool, str]:
    """Flag series whose radius drops by more than ``max_drop`` · R_0 between frames.

    A connected projected area should not shrink abruptly; such drops come from
    segmentation failures (artefacts at t = 0, or cells dispersing into
    disconnected pieces, as in the TGF-β condition). Flagged series are excluded
    from evaluation, with the reason recorded.
    """
    radius = np.asarray(radius, dtype=float)
    if radius.ndim != 1 or radius.size < 2 or not np.all(np.isfinite(radius)):
        raise ValueError("radius quality check requires at least two finite measurements")
    if np.any(radius <= 0):
        raise ValueError("radius measurements must be strictly positive")
    if not np.isfinite(max_drop) or not 0.0 <= max_drop < 1.0:
        raise ValueError("max_drop must lie in [0, 1)")
    drop = -np.diff(radius) / radius[0]
    if drop.max() > max_drop:
        k = int(np.argmax(drop)) + 1
        return False, f"radius drops {drop.max():.0%} of R0 at frame {k}"
    return True, "ok"


def _focus_laplacian_var(gray: np.ndarray) -> float:
    g = np.asarray(gray, dtype=float)
    lap = g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2] - 4.0 * g[1:-1, 1:-1]
    return float(np.var(lap))


def classify_series_qc(
    r_core_px: np.ndarray,
    r_extent_px: np.ndarray,
    n_components: np.ndarray | None = None,
    edge_clipped: np.ndarray | None = None,
    focus_scores: np.ndarray | None = None,
    mean_intensities: np.ndarray | None = None,
    max_drop: float = 0.15,
    extent_retain_ratio: float = 0.85,
) -> SeriesQC:
    """Classify a spheroid series without discarding real biological disintegration."""
    rc = np.asarray(r_core_px, dtype=float)
    re = np.asarray(r_extent_px, dtype=float)
    if rc.ndim != 1 or re.shape != rc.shape or rc.size < 2:
        raise ValueError("core and extent radii must be matching 1-D arrays of length >= 2")
    if np.any(~np.isfinite(rc)) or np.any(~np.isfinite(re)) or np.any(rc <= 0) or np.any(re <= 0):
        return SeriesQC(
            category="segmentation_failure",
            usable_for_twin=False,
            reason="non-finite or non-positive radius measurement",
            core_drop_fraction=float("nan"),
            max_drop_frame=None,
            extent_retained_at_drop=None,
            edge_clipped_frames=int(np.sum(edge_clipped)) if edge_clipped is not None else 0,
        )

    n_clipped = int(np.sum(edge_clipped)) if edge_clipped is not None else 0
    if focus_scores is not None:
        fs = np.asarray(focus_scores, dtype=float)
        if np.any(fs < 1.0):
            return SeriesQC(
                category="focus_or_illumination_failure",
                usable_for_twin=False,
                reason="near-zero spatial focus variance detected",
                core_drop_fraction=0.0,
                max_drop_frame=None,
                extent_retained_at_drop=None,
                edge_clipped_frames=n_clipped,
            )
    if mean_intensities is not None:
        mi = np.asarray(mean_intensities, dtype=float)
        med_i = float(np.median(mi))
        if np.any(np.abs(mi[1:] - med_i) > 60.0):
            return SeriesQC(
                category="focus_or_illumination_failure",
                usable_for_twin=False,
                reason="abrupt illumination shift (>60 intensity units) after frame 0",
                core_drop_fraction=0.0,
                max_drop_frame=None,
                extent_retained_at_drop=None,
                edge_clipped_frames=n_clipped,
            )

    drops = -np.diff(rc) / rc[0]
    max_drop_val = float(np.max(drops))
    drop_frame = int(np.argmax(drops)) + 1
    if max_drop_val > max_drop:
        ext_ratio = float(re[drop_frame] / re[0])
        rebounded = float(rc[-1]) > 1.15 * float(rc[drop_frame])
        illum_spike0 = (
            mean_intensities is not None
            and drop_frame == 1
            and abs(float(mean_intensities[0]) - float(np.median(mean_intensities))) > 20.0
        )
        # Frame-1 large drop followed by recovery or illumination spike is a t=0 artefact
        if drop_frame == 1 and (ext_ratio < extent_retain_ratio or rebounded or illum_spike0):
            return SeriesQC(
                category="segmentation_failure",
                usable_for_twin=False,
                reason=(
                    f"abrupt {max_drop_val:.0%} core drop at frame 1 "
                    f"(frame-0 segmentation/illumination artefact)"
                ),
                core_drop_fraction=max_drop_val,
                max_drop_frame=drop_frame,
                extent_retained_at_drop=ext_ratio,
                edge_clipped_frames=n_clipped,
            )
        # Real biological disintegration: core shrinks while dispersed extent remains high
        comp_increase = n_components is not None and int(n_components[drop_frame]) > int(
            n_components[0]
        )
        if (
            ext_ratio >= extent_retain_ratio
            or float(re[-1] / re[0]) >= extent_retain_ratio
            or comp_increase
        ):
            return SeriesQC(
                category="possible_biological_disintegration",
                usable_for_twin=True,
                reason=(
                    f"core drops {max_drop_val:.0%} at frame {drop_frame} while extent ratio is "
                    f"{ext_ratio:.2f} (retained dispersal)"
                ),
                core_drop_fraction=max_drop_val,
                max_drop_frame=drop_frame,
                extent_retained_at_drop=ext_ratio,
                edge_clipped_frames=n_clipped,
            )
        return SeriesQC(
            category="segmentation_failure",
            usable_for_twin=False,
            reason=f"core drops {max_drop_val:.0%} at frame {drop_frame} with collapsed extent",
            core_drop_fraction=max_drop_val,
            max_drop_frame=drop_frame,
            extent_retained_at_drop=ext_ratio,
            edge_clipped_frames=n_clipped,
        )

    if n_clipped > rc.size // 2:
        return SeriesQC(
            category="out_of_field_or_edge_clipping",
            usable_for_twin=True,
            reason=f"extent reaches field-of-view margin in {n_clipped}/{rc.size} frames",
            core_drop_fraction=max(0.0, max_drop_val),
            max_drop_frame=drop_frame if max_drop_val > 0 else None,
            extent_retained_at_drop=None,
            edge_clipped_frames=n_clipped,
        )

    return SeriesQC(
        category="valid",
        usable_for_twin=True,
        reason="ok",
        core_drop_fraction=max(0.0, max_drop_val),
        max_drop_frame=drop_frame if max_drop_val > 0 else None,
        extent_retained_at_drop=None,
        edge_clipped_frames=n_clipped,
    )


def extract_frame_observations(
    frames: np.ndarray,
    t_h: np.ndarray | None = None,
    *,
    window: int = 7,
    k: float = 3.0,
    q: float = 0.9,
    margin: int = 10,
    k_perturbations: tuple[float, ...] = (-0.5, 0.0, 0.5),
    min_sigma_px: float = 0.5,
    series: SpheroidSeries | None = None,
) -> tuple[list[FrameObservation], SeriesQC]:
    """Extract core/extent radii, threshold-perturbation uncertainty, censoring, and QC."""
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError("extract_frame_observations requires (T>=2, ny, nx) frames")
    t_arr = (
        np.arange(frames.shape[0], dtype=float) * FRAME_H
        if t_h is None
        else np.asarray(t_h, dtype=float)
    )
    if t_arr.shape != (frames.shape[0],):
        raise ValueError("t_h must match number of frames")

    ny, nx = frames.shape[1:]
    inner = np.ones((ny, nx), dtype=bool)
    if margin > 0:
        inner[:margin] = inner[-margin:] = False
        inner[:, :margin] = inner[:, -margin:] = False

    mask0 = occupied_mask(frames[0], window=window, k=k)
    if not mask0.any():
        raise ValueError("frame zero has no connected spheroid mask")
    cy, cx = ndi.center_of_mass(mask0)
    yy, xx = np.mgrid[:ny, :nx]
    dist = np.hypot(yy - cy, xx - cx)

    r_core = np.empty(frames.shape[0], dtype=float)
    r_ext = np.empty(frames.shape[0], dtype=float)
    sig_core = np.empty(frames.shape[0], dtype=float)
    sig_ext = np.empty(frames.shape[0], dtype=float)
    n_comps = np.empty(frames.shape[0], dtype=int)
    clipped = np.zeros(frames.shape[0], dtype=bool)
    focus = np.empty(frames.shape[0], dtype=float)
    means = np.empty(frames.shape[0], dtype=float)

    border_ring = np.zeros((ny, nx), dtype=bool)
    ring_w = max(margin + 2, 2)
    border_ring[:ring_w, :] = border_ring[-ring_w:, :] = True
    border_ring[:, :ring_w] = border_ring[:, -ring_w:] = True
    max_in_r = max(float(min(cy, ny - 1 - cy, cx, nx - 1 - cx) - margin), 1.0)

    for i, f in enumerate(frames):
        tex = textured(f, window=window, k=k)
        mask = ndi.binary_fill_holes(ndi.binary_closing(tex, iterations=3))
        _, n_c = ndi.label(mask)
        n_comps[i] = int(n_c)
        occ = occupied_mask(f, window=window, k=k)
        r_core[i] = float(np.sqrt(occ.sum() / np.pi))
        d_in = dist[tex & inner]
        r_ext[i] = float(np.quantile(d_in, q)) if d_in.size else 0.0
        clipped[i] = bool(
            np.any(occ & border_ring)
            or (float(np.mean(tex[border_ring])) > 0.05)
            or (r_ext[i] >= 0.95 * max_in_r)
        )
        focus[i] = _focus_laplacian_var(f)
        means[i] = float(np.mean(f))

        # Threshold-sensitivity uncertainty
        c_samples, e_samples = [], []
        for dk in k_perturbations:
            kk = max(0.5, k + dk)
            occ_p = occupied_mask(f, window=window, k=kk)
            c_samples.append(float(np.sqrt(occ_p.sum() / np.pi)))
            tex_p = textured(f, window=window, k=kk)
            dp = dist[tex_p & inner]
            e_samples.append(float(np.quantile(dp, q)) if dp.size else r_ext[i])
        sig_core[i] = max(float(np.std(c_samples)), min_sigma_px)
        sig_ext[i] = max(float(np.std(e_samples)), min_sigma_px)

    qc = classify_series_qc(
        r_core,
        r_ext,
        n_components=n_comps,
        edge_clipped=clipped,
        focus_scores=focus,
        mean_intensities=means,
    )
    r0_c = max(r_core[0], 1e-6)
    r0_e = max(r_ext[0], 1e-6)
    rho_c = r_core / r0_c
    rho_e = r_ext / r0_e
    sig_rho_c = sig_core / r0_c
    sig_rho_e = sig_ext / r0_e

    obs_list: list[FrameObservation] = []
    for i in range(frames.shape[0]):
        gap = float(np.log(max(rho_e[i], 1e-6) / max(rho_c[i], 1e-6)))
        obs_list.append(
            FrameObservation(
                frame_index=i,
                t_h=float(t_arr[i]),
                r_core_px=float(r_core[i]),
                r_extent90_px=float(r_ext[i]),
                rho_core=float(rho_c[i]),
                rho_extent=float(rho_e[i]),
                dispersion_gap=gap,
                sigma_core_px=float(sig_core[i]),
                sigma_extent_px=float(sig_ext[i]),
                sigma_rho_core=float(sig_rho_c[i]),
                sigma_rho_extent=float(sig_rho_e[i]),
                n_components=int(n_comps[i]),
                edge_clipped=bool(clipped[i]),
                extent_censored=bool(clipped[i]),
                focus_score=float(focus[i]),
                mean_intensity=float(means[i]),
                qc_flag=qc.category,
                source_image=(
                    series.frame_paths[i]
                    if series is not None and i < len(series.frame_paths)
                    else ""
                ),
                dataset_id=series.dataset_id if series is not None else "a549_mv3_spheroids",
                cell_line=series.cell_line if series is not None else "MV3",
                matrix_type=series.matrix_type if series is not None else "collagen",
                matrix_concentration_mg_ml=(
                    series.matrix_concentration_mg_ml if series is not None else 2.4
                ),
                treatment=series.condition if series is not None else "",
                experiment_id=series.experiment_id if series is not None else "unknown",
                spheroid_id=series.spheroid if series is not None else "",
                pixel_size_um=series.pixel_size_um if series is not None else None,
            )
        )
    return obs_list, qc
