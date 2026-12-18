"""PREDICT-GBM recurrence-coverage benchmark for the heterogeneous Fisher–KPP model.

Per patient (streamed one at a time from the archive, then deleted):
1. Downsample to 2 mm; diffusivity from WM/GM maps (D_w = 10 D_g), zero
   outside the brain mask.
2. Seed at the tumour-core centroid and, for each infiltration length λ in a
   grid, grow until the simulated core (c ≥ 0.7) matches the segmented
   necrotic + enhancing volume; choose λ by Dice of c ≥ 0.25 with the whole
   pre-operative tumour (core + edema). Only the pre-operative scan is used.
3. Upsample c, take the plan of the same volume as the standard plan, and
   score the fraction of necrotic + enhancing recurrence it covers; the plans
   shipped with the dataset are scored the same way.

Not a clinical tool; recurrence labels are used only for scoring.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from digital_twin.data import gbm
from digital_twin.physics import glioma

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/datasets/LZimmer/PREDICT-GBM/resolve/main/predict_gbm.tar.gz"
LAMBDAS_MM = (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0)
C_CORE, C_EDEMA = 0.7, 0.25
log = logging.getLogger("gbm")


def down(a: np.ndarray, f: int = 2) -> np.ndarray:
    s = [n - n % f for n in a.shape]
    a = a[: s[0], : s[1], : s[2]].astype(np.float32)
    return a.reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).mean(axis=(1, 3, 5))


def up(a: np.ndarray, shape, f: int = 2) -> np.ndarray:
    u = a.repeat(f, 0).repeat(f, 1).repeat(f, 2)
    out = np.zeros(shape, np.float32)
    out[: u.shape[0], : u.shape[1], : u.shape[2]] = u[: shape[0], : shape[1], : shape[2]]
    return out


def model_patient(pt: dict) -> dict:
    seg = pt["tumor_seg"]
    brain = down(pt["t1c_bet_mask"] > 0) > 0.5
    core = down(np.isin(seg, (1, 3))) > 0.5
    whole = down(seg > 0) > 0.5
    d_rel = glioma.diffusivity(down(pt["wm_pbmap"]), down(pt["gm_pbmap"]), brain)
    idx = np.argwhere(core & brain)
    if len(idx) == 0:
        raise ValueError("no tumour core inside the brain mask")
    centre = idx[np.argmin(((idx - idx.mean(0)) ** 2).sum(1))]
    zz, yy, xx = np.ogrid[: core.shape[0], : core.shape[1], : core.shape[2]]
    r2 = (zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2
    c0 = jnp.asarray(np.where(brain, np.exp(-r2 / 4.0), 0.0).astype(np.float32))
    best, failed_lambdas = None, []
    for lam in LAMBDAS_MM:
        try:
            c, t = glioma.make_grower(d_rel, 2.0, lam, C_CORE)(c0, int(core.sum()))
        except ValueError as err:
            # A parameter candidate that cannot match the target core volume by the
            # model's time limit is invalid; continue to the remaining lambda values.
            failed_lambdas.append({"lambda_mm": lam, "reason": str(err)})
            continue
        c = np.asarray(c)
        score = glioma.dice(c >= C_EDEMA, whole)
        if not np.isfinite(score):
            failed_lambdas.append({"lambda_mm": lam, "reason": "undefined whole-tumour Dice"})
            continue
        cand = {"lambda_mm": lam, "t_rho": float(t), "dice_whole": score,
                "dice_core": glioma.dice(c >= C_CORE, core), "c": c}
        if best is None or score > best["dice_whole"]:
            best = cand
    if best is None:
        raise ValueError(
            "none of the candidate infiltration lengths reached the target core volume"
        )
    c_full = up(best.pop("c"), seg.shape)
    vol = int(pt["standard_plan"].sum())
    pt["fkpp_plan"] = glioma.iso_volume_plan(c_full, vol, pt["t1c_bet_mask"] > 0)
    best["failed_lambda_candidates"] = failed_lambdas
    return best


def score_patient(folder: Path) -> dict:
    pt = gbm.load_patient(folder)
    t0 = time.time()
    fit = model_patient(pt)
    plans = [p for p in gbm.PLANS if f"{p}_plan" in pt] + ["fkpp"]
    return {"fit": fit, "seconds": time.time() - t0,
            "recurrence_voxels": int(np.isin(pt["recurrence_preop"], (1, 3)).sum()),
            "coverage": {p: gbm.recurrence_coverage(pt, p) for p in plans}}


def stream_patients(max_patients: int, tmp: Path, skip: frozenset = frozenset()):
    """Yield folders of complete patients from the archive stream, one at a time.

    Patients in ``skip`` are read past without extraction (the archive is a
    single gzip stream, so they still have to be downloaded).
    """
    current, folder = None, None
    with urllib.request.urlopen(URL, timeout=600) as resp, \
            tarfile.open(fileobj=resp, mode="r|gz") as tar:
        n = 0
        for member in tar:
            parts = Path(member.name).parts
            if len(parts) < 3:
                continue
            pid = parts[1]
            if pid in skip:
                continue
            if pid != current:
                if current is not None:
                    yield folder
                    shutil.rmtree(folder, ignore_errors=True)
                    n += 1
                    if n >= max_patients:
                        return
                current, folder = pid, tmp / pid
            tar.extract(member, tmp, filter="data")
            src = tmp / member.name
            if src.is_file():
                folder.mkdir(parents=True, exist_ok=True)
                src.rename(folder / src.name)
        if current is not None:
            yield folder


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-patients", type=int, default=30)
    p.add_argument("--local", type=Path, help="score patient folders under this directory")
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/gbm_benchmark.json")
    p.add_argument("--resume", action="store_true",
                   help="keep results already in --out and skip those patients")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    results = (json.loads(args.out.read_text())["patients"]
               if args.resume and args.out.exists() else {})
    with tempfile.TemporaryDirectory() as tmp:
        folders = (sorted(d for d in args.local.iterdir() if d.is_dir()) if args.local
                   else stream_patients(args.max_patients, Path(tmp), frozenset(results)))
        for folder in folders:
            try:
                r = score_patient(folder)
            except (ValueError, FileNotFoundError, KeyError) as err:
                results[folder.name] = {"error": str(err)}
                log.info("%s skipped: %s", folder.name, err)
                continue
            results[folder.name] = r
            log.info("%s lambda %.0f mm dice whole %.2f core %.2f (%.0fs) coverage: %s",
                     folder.name, r["fit"]["lambda_mm"], r["fit"]["dice_whole"],
                     r["fit"]["dice_core"], r["seconds"],
                     {k: round(v, 3) for k, v in r["coverage"].items()})
            args.out.write_text(json.dumps({"lambdas_mm": LAMBDAS_MM, "c_core": C_CORE,
                                            "c_edema": C_EDEMA, "patients": results},
                                           indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
