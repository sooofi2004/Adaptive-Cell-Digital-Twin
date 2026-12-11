"""Verify layout, geometry and basic statistics of the MDCK density files.

Writes a JSON summary that the audit report cites.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import io

from digital_twin.data import mdck


def roughness(field: np.ndarray) -> float:
    return float(np.abs(np.diff(field, axis=0)).mean() + np.abs(np.diff(field, axis=1)).mean())


def layout_evidence(raw: np.ndarray) -> dict:
    """Compare time-major and point-major readings of the flat vector."""
    npt = mdck.NX * mdck.NY
    time_major = raw.reshape(mdck.NT, npt)
    point_major = raw.reshape(npt, mdck.NT).T
    mid = mdck.NT // 2
    return {
        "spatial_roughness_time_major": roughness(time_major[mid].reshape(mdck.NY, mdck.NX)),
        "spatial_roughness_point_major": roughness(point_major[mid].reshape(mdck.NY, mdck.NX)),
    }


def summarise(exp: mdck.MDCKExperiment) -> dict:
    d = exp.density
    edge = np.concatenate([d[:, 0], d[:, -1], d[:, :, 0], d[:, :, -1]], axis=1)
    positive = d[d > 0]
    mass = d.sum(axis=(1, 2))
    return {
        "geometry_from_data": exp.geometry,
        "shape_t_y_x": list(d.shape),
        "min_positive": float(positive.min()),
        "max": float(d.max()),
        "occupied_fraction_first_last": [float((d[0] > 0).mean()), float((d[-1] > 0).mean())],
        "edge_occupied_fraction_first_last": [float((edge[0] > 0).mean()),
                                              float((edge[-1] > 0).mean())],
        "total_density_ratio_last_first": float(mass[-1] / mass[0]),
        "core_mean_first_mid_last": [float(d[t, 60:90, 60:90].mean()) for t in (0, 38, 76)],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/raw/mdck"))
    p.add_argument("--out", type=Path, default=Path("reports/audit/mdck_inspection.json"))
    args = p.parse_args()

    raw3 = io.loadmat(args.data_dir / "U_total_3.mat")["U_3"][:, 0]
    report = {
        "grid": {"nx": mdck.NX, "ny": mdck.NY, "nt": mdck.NT, "domain_um": mdck.DOMAIN_UM,
                 "frame_min": mdck.FRAME_MIN,
                 "source_of_grid_and_time": "original notebook constants (unverified)"},
        "layout_experiment_3": layout_evidence(raw3),
        "experiments": {k: summarise(mdck.load_experiment(k, args.data_dir))
                        for k in mdck.EXPERIMENTS},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["layout_experiment_3"], indent=2))
    for k, s in report["experiments"].items():
        print(k, s["geometry_from_data"], s["occupied_fraction_first_last"],
              "edge", s["edge_occupied_fraction_first_last"])


if __name__ == "__main__":
    main()
