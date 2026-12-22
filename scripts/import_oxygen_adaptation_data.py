"""Import the published melanoma-spheroid oxygen-zone measurement tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from digital_twin.oxygen_adaptation import (
    canonicalize_oxygen_measurements,
    summarize_oxygen_measurements,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FILES = ("ExpOA_WM164.xlsx", "ExpOA_WM793b.xlsx", "ExpOA_WM983b.xlsx")


def import_tables(input_dir: Path, output_csv: Path, summary_json: Path) -> dict:
    missing = [name for name in EXPECTED_FILES if not (input_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing committed oxygen-adaptation source workbook(s) in {input_dir}: {missing}"
        )

    tables = []
    header_audit = {}
    for filename in EXPECTED_FILES:
        path = input_dir / filename
        source = pd.read_excel(path, sheet_name="Sheet1", engine="openpyxl")
        header_audit[filename] = {
            "columns": [str(column) for column in source.columns],
            "keep_column_present": any(
                str(column).strip().casefold() == "keep" for column in source.columns
            ),
            "pimonidazole_inner_radius_column_present": any(
                str(column).strip().casefold() == "piminnerradius"
                for column in source.columns
            ),
        }
        try:
            canonical = canonicalize_oxygen_measurements(source, source_file=filename)
        except ValueError as exc:
            raise ValueError(f"{filename}: {exc}") from exc
        tables.append(canonical)

    combined = pd.concat(tables, ignore_index=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_csv, index=False)
    summary = summarize_oxygen_measurements(combined)
    summary["source_workbooks"] = list(EXPECTED_FILES)
    summary["source_header_audit"] = header_audit
    summary["missing_optional_fields_are_not_imputed"] = True
    summary["output_csv"] = str(output_csv)
    summary_json.write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "data/external/oxygen_adaptation/raw",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed/oxygen_adaptation_measurements.csv",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "reports/experiments/phase16/oxygen_adaptation_import_summary.json",
    )
    args = parser.parse_args()
    summary = import_tables(args.input_dir, args.output, args.summary)
    print(
        "Imported "
        f"{summary['n_source_rows']} source rows; "
        f"{summary['n_author_kept_rows']} retained by Keep==1; "
        f"{summary['n_valid_radial_order_author_kept']} passed radial-order QC; "
        f"{summary['n_valid_pimonidazole_band_author_kept']} have a valid PIM band."
    )


if __name__ == "__main__":
    main()
