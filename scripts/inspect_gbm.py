"""PREDICT-GBM pipeline check on the locally streamed patients (Track C).

Reports label volumes and, for each iso-volumetric radiotherapy plan shipped
with the dataset, the fraction of necrotic + enhancing recurrence it covers.
With a handful of patients this checks the adapter and metric; it is not a
benchmark result. Fetch patients with `download_datasets.py predict_gbm`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from digital_twin.data import gbm

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "data/raw/predict_gbm/predict_gbm")
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/gbm_pipeline_check.json")
    args = p.parse_args()
    res = {}
    for folder in sorted(d for d in args.root.iterdir() if d.is_dir()):
        pt = gbm.load_patient(folder)
        plans = [pl for pl in gbm.PLANS if f"{pl}_plan" in pt]
        res[folder.name] = {
            "tumor_seg_voxels": {int(v): int((pt["tumor_seg"] == v).sum()) for v in (1, 2, 3)},
            "recurrence_voxels": {int(v): int((pt["recurrence_preop"] == v).sum())
                                  for v in (1, 2, 3, 4)},
            "plan_volume_ml": {pl: float(pt[f"{pl}_plan"].sum()) / 1000 for pl in plans},
            "coverage_necrosis_enhancing": {pl: gbm.recurrence_coverage(pt, pl) for pl in plans},
        }
        print(folder.name, {k: round(v, 3) for k, v in res[folder.name]
                            ["coverage_necrosis_enhancing"].items()})
    args.out.write_text(json.dumps({"n_patients": len(res), "patients": res}, indent=1,
                                   default=lambda x: None if np.isnan(x) else x) + "\n")


if __name__ == "__main__":
    main()
