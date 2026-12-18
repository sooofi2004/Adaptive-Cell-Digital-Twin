"""Audit Track B cancer spheroid datasets, provenance, and raw/processed availability.

Writes a machine-readable JSON inventory and CSV table to
``reports/experiments/phase11/data_inventory.{json,csv}`` without triggering
large downloads.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data/raw/a549_mv3/MV3_collagen_2.4"
DEFAULT_OUT = ROOT / "reports/experiments/phase11"

MV3_FOLDER_MAP = {
    "control": ("MV3_Ctrl", ".tif"),
    "mmp_inhibitor": ("MV3_MMP", ".tif"),
    "tgf_beta": ("TGF-beta full stack", ".jpg"),
    "tgf_beta_truncated_tif": ("MV3_TGFbeta", ".tif"),
}


def build_inventory(raw_root: Path = DEFAULT_RAW) -> dict:
    catalog = yaml.safe_load((ROOT / "data/manifests/dataset_catalog.yaml").read_text())
    checksums = json.loads((ROOT / "data/manifests/checksums.json").read_text())
    a549_mv3_cat = catalog["a549_mv3_spheroids"]
    doi = a549_mv3_cat["doi"]
    licence = a549_mv3_cat["licence"]
    archive_meta = checksums.get("a549_mv3", {}).get("Rahman_Anouk_ECM_spheroids_2024.zip", {})

    rows: list[dict] = []

    # 1. MV3 in 2.4 mg/mL collagen (only raw image subset in the 4TU release)
    for treatment, (folder_name, expected_ext) in MV3_FOLDER_MAP.items():
        cond_dir = raw_root / folder_name
        raw_present = cond_dir.is_dir()
        spheroid_dirs = (
            sorted(p for p in cond_dir.iterdir() if p.is_dir() and p.name.startswith("S"))
            if raw_present
            else []
        )
        frame_counts = []
        dims = set()
        exts = set()
        for sdir in spheroid_dirs:
            imgs = sorted(p for p in sdir.iterdir() if p.suffix.lower() in (".tif", ".jpg"))
            frame_counts.append(len(imgs))
            if imgs:
                exts.add(imgs[0].suffix.lower())
                with Image.open(imgs[0]) as im:
                    dims.add(f"{im.size[0]}x{im.size[1]}:{im.mode}")

        is_trunc = treatment == "tgf_beta_truncated_tif"
        rows.append(
            {
                "dataset_id": "a549_mv3_spheroids",
                "source_doi": doi,
                "licence": licence,
                "cell_line": "MV3",
                "matrix_type": "collagen",
                "matrix_concentration_mg_ml": 2.4,
                "treatment": "tgf_beta" if is_trunc else treatment,
                "experiment_id": "unknown_batch_folder_only",
                "data_availability": "raw_images" if raw_present else "raw_images_not_downloaded",
                "file_format": ", ".join(sorted(exts)) if exts else expected_ext,
                "image_dimensions": ", ".join(sorted(dims)) if dims else "512x512 (manifest)",
                "n_spheroids": len(spheroid_dirs)
                if raw_present
                else (
                    4 if is_trunc else {"control": 5, "mmp_inhibitor": 7, "tgf_beta": 5}[treatment]
                ),
                "n_frames": (
                    f"{min(frame_counts)}-{max(frame_counts)}"
                    if frame_counts and min(frame_counts) != max(frame_counts)
                    else (frame_counts[0] if frame_counts else (10 if is_trunc else 26))
                ),
                "timestamp_interval_h": 1.0,
                "pixel_calibration_um": "unknown",
                "qc_status": "truncated_10_frames_excluded_from_26h_eval"
                if is_trunc
                else ("verified_on_disk" if raw_present else "verified_in_manifest_and_csv"),
                "notes": (
                    "Truncated 10-frame TIFF stack; superseded by TGF-beta full stack (26 JPG)."
                    if is_trunc
                    else "Only raw subset in 4TU archive; no batch ID or pixel scale in files."
                ),
            }
        )

    # 2. Processed-only strata documented in 4TU archive (no raw images)
    processed_only = [
        ("MV3", "collagen", 8.0, "control/treatments", "onset_time.mat only"),
        ("MV3", "GelMA", 3.0, "control/treatments", "onset_time.mat only (3wt GelMA)"),
        ("A549", "collagen", 2.4, "control/treatments", "onset_time.mat only; no raw images"),
        ("A549", "collagen", 8.0, "control/treatments", "onset_time.mat only; no raw images"),
    ]
    for cell_line, matrix, conc, treatment, note in processed_only:
        rows.append(
            {
                "dataset_id": "a549_mv3_spheroids",
                "source_doi": doi,
                "licence": licence,
                "cell_line": cell_line,
                "matrix_type": matrix,
                "matrix_concentration_mg_ml": conc,
                "treatment": treatment,
                "experiment_id": "unknown",
                "data_availability": "processed_only",
                "file_format": ".mat/.m",
                "image_dimensions": "none",
                "n_spheroids": "unknown",
                "n_frames": 0,
                "timestamp_interval_h": "unknown",
                "pixel_calibration_um": "unknown",
                "qc_status": "summary_level_only_not_for_image_twin",
                "notes": note,
            }
        )

    # 3. Check existing extracted CSV in repo
    csv_path = ROOT / "reports/experiments/spheroid_radius_px.csv"
    csv_summary = {"exists": csv_path.exists(), "rows": 0}
    if csv_path.exists():
        with csv_path.open() as f:
            csv_summary["rows"] = sum(1 for _ in csv.DictReader(f))

    return {
        "dataset_id": "a549_mv3_spheroids",
        "source_doi": doi,
        "licence": licence,
        "archive_md5": archive_meta.get("md5"),
        "archive_bytes": archive_meta.get("bytes"),
        "raw_root": str(raw_root),
        "raw_root_exists": raw_root.is_dir(),
        "extracted_radius_csv": csv_summary,
        "strata": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    inv = build_inventory(args.raw_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "data_inventory.json").write_text(json.dumps(inv, indent=2) + "\n")

    fieldnames = list(inv["strata"][0].keys())
    with (args.out_dir / "data_inventory.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(inv["strata"])

    print(
        f"Wrote {len(inv['strata'])} strata rows to {args.out_dir / 'data_inventory.csv'} "
        f"(raw_root_exists={inv['raw_root_exists']}, "
        f"extracted_csv_rows={inv['extracted_radius_csv']['rows']})"
    )


if __name__ == "__main__":
    main()
