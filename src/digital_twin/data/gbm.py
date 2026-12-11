"""Track C adapter: PREDICT-GBM (Hugging Face, MIT licence).

Per patient: skull-stripped, atlas-aligned pre-operative MRI (1 mm isotropic),
the pre-operative tumour segmentation (1 necrosis, 2 edema, 3 enhancing), the
follow-up recurrence segmentation registered to pre-op space (1–3 as above,
4 resection cavity), tissue probability maps (WM, GM, CSF), and the benchmark's
model predictions (``*_pred``) and iso-volumetric radiotherapy plans
(``*_plan``, same volume as ``standard_plan``).

There is one pre-operative state and one post-treatment follow-up per patient,
with surgery and therapy in between, so the data support a recurrence-pattern
benchmark, not sequential assimilation. Segmentation labels are not cell
density. Nothing here is a clinical tool.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PLANS = ("standard", "gliodil", "gliomap", "lmi", "sbtc", "pinngbm", "unet")


def _load(path: Path) -> np.ndarray:
    import nibabel as nib

    return np.asarray(nib.load(str(path)).dataobj)


def load_patient(folder: str | Path) -> dict[str, np.ndarray]:
    """Volumes of one patient. Label maps are rounded to integers: some files
    store labels with a float scale factor (e.g. 1.00000002), which breaks
    exact comparisons."""
    folder = Path(folder)
    out = {name: np.rint(_load(folder / f"{name}.nii.gz")).astype(np.int16)
           for name in ("tumor_seg", "recurrence_preop", "t1c_bet_mask")}
    for tissue in ("wm", "gm", "csf"):
        out[f"{tissue}_pbmap"] = _load(folder / f"{tissue}_pbmap.nii.gz")
    for plan in PLANS:
        f = folder / f"{plan}_plan.nii.gz"
        if f.exists():
            out[f"{plan}_plan"] = _load(f) > 0
    shapes = {k: v.shape for k, v in out.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"{folder}: volumes differ in shape {shapes}")
    return out


def recurrence_coverage(patient: dict[str, np.ndarray], plan: str,
                        labels: tuple[int, ...] = (1, 3)) -> float:
    """Fraction of recurrence voxels with the given labels inside a plan volume.

    Default labels: necrosis and enhancing recurrence (the resection cavity and
    edema are excluded). Returns NaN when the patient has no such voxels.
    """
    rec = np.isin(patient["recurrence_preop"], labels)
    if not rec.any():
        return float("nan")
    return float((rec & patient[f"{plan}_plan"]).sum() / rec.sum())
