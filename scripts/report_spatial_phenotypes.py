"""Print the main numbers of a Phase 16 evaluation; annotate them on GitHub Actions.

    python scripts/report_spatial_phenotypes.py [path/to/spatial_phenotypes_real_evaluation.json]
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT = (Path(__file__).resolve().parents[1]
           / "reports/experiments/phase16/spatial_phenotypes_real_evaluation.json")


def report_lines(report: dict) -> list[str]:
    validation, flags = report["validation"], report["frame_flag_counts"]
    n = flags["n_frames"]
    lines = [
        f"{report['feature_version']}: {validation['n_usable_spheroids']} of "
        f"{validation['n_audited_spheroids']} spheroids usable, {n} frames; edge-clipped "
        f"{flags['frame_edge_clipped']}, core touches border {flags['core_touches_border']}, "
        f"burden denominator too small {n - flags['invasion_burden_denominator_ok']}"
    ]
    conditions = sorted({item["condition"] for item in report["spheroids"]})
    for name in ("invasion_burden_ratio", "dispersed_texture_area_px2", "angular_occupancy_cv",
                 "front_roughness_cv"):
        parts = []
        for condition in conditions:
            items = [i for i in report["spheroids"] if i["condition"] == condition]
            kept = [i["features"][name][-1] for i in items if not i["frame_edge_clipped"][-1]]
            kept = [value for value in kept if value is not None]
            median = f"{np.median(kept):.4g}" if kept else "none"
            parts.append(f"{condition} median {median} (n={len(kept)}/{len(items)})")
        lines.append(f"last frame, not edge-clipped, {name}: " + "; ".join(parts))

    # The latest registered origin covers the longest revealed prefix.
    origin = str(max(validation["registered_origin_frames"]))
    status, p_values, high_index = Counter(), [], 0
    for item in report["spheroids"]:
        front = item["prefix_dynamics_by_origin_frame"][origin]["directional_front"]
        status.update(front["directionality_status"])
        p_values += [p for p in front["directionality_permutation_p"] if p is not None]
        high_index += sum(d is not None and d >= 0.15 for d in front["directionality_index"])
    lines.append(
        f"directionality to frame {origin}: intervals {dict(status)}; index >= 0.15 in "
        f"{high_index} of {len(p_values)}; permutation p <= 0.05 in "
        f"{sum(p <= 0.05 for p in p_values)} of {len(p_values)} (5 % expected by chance)"
    )
    return lines


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    prefix = "::notice title=Phase 16 phenotypes::" if os.environ.get("GITHUB_ACTIONS") else ""
    for line in report_lines(json.loads(path.read_text())):
        print(prefix + line)


if __name__ == "__main__":
    main()
