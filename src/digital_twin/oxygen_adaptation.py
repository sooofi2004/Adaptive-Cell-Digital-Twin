"""Canonicalization of published tumour-spheroid oxygen-zone measurements.

The source consists of processed radial measurements, not raw microscopy images.
Derived area fractions are 2-D cross-sectional geometric proxies, not cell fractions
or 3-D volume fractions. Source Keep flags and author-specified condition/scenario
membership are preserved so excluded rows are not silently included in analysis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "CellLine",
    "Condition",
    "Day",
    "Keep",
    "OuterRadius",
    "InhibitedRadius",
    "NecroticRadius",
    "PIMOuterRadius",
)
OPTIONAL_COLUMNS = ("PIMInnerRadius",)

# Memberships are transcribed from the authors' cell-line-specific MATLAB
# analysis scripts. Condition codes may belong to more than one scenario because
# baseline measurements are shared between the scenario comparisons.
SCENARIO_CONDITION_CODES = {
    "WM164": {
        "normoxia_21pct_all_days": (17, 18, 19, 15, 16),
        "hypoxia_2pct_all_days": (1, 2, 3, 4),
        "deoxygenation_21_to_2pct_after_day2": (17, 11, 12, 13, 14),
        "reoxygenation_2_to_21pct_after_day2": (1, 5, 6, 7, 8),
        "reoxygenation_2_to_21pct_after_day4": (1, 2, 9, 10),
    },
    "WM793": {
        "normoxia_21pct_all_days": (17, 18, 19, 15, 16),
        "hypoxia_2pct_all_days": (1, 2, 3, 4),
        "deoxygenation_21_to_2pct_after_day2": (17, 11, 12, 13, 14),
        "reoxygenation_2_to_21pct_after_day2": (1, 5, 6, 7, 8),
        "reoxygenation_2_to_21pct_after_day4": (1, 2, 9, 10),
    },
    "WM983": {
        "normoxia_21pct_all_days": (17, 18, 19, 15, 16),
        "hypoxia_2pct_all_days": (1, 2, 3, 4),
        "deoxygenation_21_to_2pct_after_day2": (17, 11, 12, 13, 14),
    },
}


def _scenario_memberships(cell_line: object, condition_code: object) -> str:
    """Return all author-script scenarios containing a cell-line/condition code."""
    if pd.isna(cell_line) or pd.isna(condition_code):
        return "unmapped"
    cell_key = str(cell_line).strip()
    try:
        numeric_code = float(condition_code)
    except (TypeError, ValueError):
        return "unmapped"
    if not np.isfinite(numeric_code) or not numeric_code.is_integer():
        return "unmapped"
    code = int(numeric_code)
    memberships = [
        scenario
        for scenario, codes in SCENARIO_CONDITION_CODES.get(cell_key, {}).items()
        if code in codes
    ]
    return ";".join(memberships) if memberships else "unmapped"


def canonicalize_oxygen_measurements(
    frame: pd.DataFrame,
    *,
    source_file: str = "",
) -> pd.DataFrame:
    """Normalize source headers, preserve Keep/QC, and derive 2-D area proxies."""
    # Normalize harmless header whitespace/case differences while preserving source data.
    normalized = {str(column).strip().casefold(): column for column in frame.columns}
    source_names = {
        name: normalized.get(name.casefold())
        for name in REQUIRED_COLUMNS + OPTIONAL_COLUMNS
    }
    missing = [name for name in REQUIRED_COLUMNS if source_names[name] is None]
    if missing:
        raise ValueError(
            "oxygen-adaptation table is missing required columns: "
            f"{missing}; available columns: {list(frame.columns)!r}"
        )

    out = pd.DataFrame(index=frame.index)
    out["cell_line"] = frame[source_names["CellLine"]].astype("string").str.strip()
    out["condition_code"] = (
        frame[source_names["Condition"]].astype("string").str.strip()
    )
    # Keep the original canonical field as an alias for compatibility with the first
    # Phase 16 importer; its values remain source codes, not semantic condition labels.
    out["condition"] = out["condition_code"]
    out["time_days"] = pd.to_numeric(frame[source_names["Day"]], errors="coerce")

    keep = pd.to_numeric(frame[source_names["Keep"]], errors="coerce")
    out["source_keep_flag"] = keep
    out["included_in_author_analysis"] = keep.eq(1).fillna(False).astype(bool)

    numeric_columns = {
        "outer_radius_um": "OuterRadius",
        "inhibited_boundary_radius_um": "InhibitedRadius",
        "necrotic_core_radius_um": "NecroticRadius",
        "pimonidazole_outer_radius_um": "PIMOuterRadius",
        "pimonidazole_inner_radius_um": "PIMInnerRadius",
    }
    for canonical, source in numeric_columns.items():
        source_name = source_names[source]
        if source_name is None:
            out[canonical] = np.nan
        else:
            out[canonical] = pd.to_numeric(frame[source_name], errors="coerce")
    out["source_has_pimonidazole_inner_radius"] = source_names["PIMInnerRadius"] is not None

    for source, target in (
        ("fname", "source_filename"),
        ("ExpID", "experiment_id"),
        ("Replicate", "replicate_id"),
    ):
        source_name = normalized.get(source.casefold())
        if source_name is not None:
            out[target] = frame[source_name].astype("string")

    code_numeric = pd.to_numeric(out["condition_code"], errors="coerce")
    out["scenario_memberships"] = [
        _scenario_memberships(cell, code)
        for cell, code in zip(out["cell_line"], code_numeric, strict=True)
    ]

    out["source_file"] = source_file
    out["source_row"] = np.arange(len(frame), dtype=int)

    outer = out["outer_radius_um"].to_numpy(dtype=float)
    inhibited = out["inhibited_boundary_radius_um"].to_numpy(dtype=float)
    necrotic = out["necrotic_core_radius_um"].to_numpy(dtype=float)
    pim_outer = out["pimonidazole_outer_radius_um"].to_numpy(dtype=float)
    pim_inner = out["pimonidazole_inner_radius_um"].to_numpy(dtype=float)
    keep_mask = out["included_in_author_analysis"].to_numpy(dtype=bool)

    outer_valid = np.isfinite(outer) & (outer > 0.0)
    radial_geometry_valid = (
        outer_valid
        & np.isfinite(inhibited)
        & np.isfinite(necrotic)
        & (necrotic >= 0.0)
        & (necrotic <= inhibited)
        & (inhibited <= outer)
    )
    pimonidazole_geometry_valid = (
        outer_valid
        & np.isfinite(pim_outer)
        & np.isfinite(pim_inner)
        & (pim_inner >= 0.0)
        & (pim_inner <= pim_outer)
        & (pim_outer <= outer)
    )

    # The paper's own analysis code filters AllData.Keep == 1 before analysis.
    # Keep geometric QC separate from eligibility in that analysis cohort.
    radial_valid = keep_mask & radial_geometry_valid
    pimonidazole_valid = keep_mask & pimonidazole_geometry_valid
    out["outer_radius_valid"] = outer_valid
    out["radial_geometry_valid"] = radial_geometry_valid
    out["pimonidazole_band_geometry_valid"] = pimonidazole_geometry_valid
    out["measurement_valid"] = keep_mask & outer_valid
    out["radial_order_valid"] = radial_valid
    out["pimonidazole_band_order_valid"] = pimonidazole_valid

    derived_radial = (
        "necrotic_core_area_fraction_2d",
        "growth_inhibited_region_area_fraction_2d",
        "proliferative_rim_area_fraction_2d",
        "proliferative_rim_thickness_um",
        "inhibited_layer_thickness_um",
    )
    for name in derived_radial:
        out[name] = np.nan

    out.loc[radial_valid, "necrotic_core_area_fraction_2d"] = (
        necrotic[radial_valid] / outer[radial_valid]
    ) ** 2
    out.loc[radial_valid, "growth_inhibited_region_area_fraction_2d"] = (
        inhibited[radial_valid] ** 2 - necrotic[radial_valid] ** 2
    ) / outer[radial_valid] ** 2
    out.loc[radial_valid, "proliferative_rim_area_fraction_2d"] = (
        outer[radial_valid] ** 2 - inhibited[radial_valid] ** 2
    ) / outer[radial_valid] ** 2
    out.loc[radial_valid, "proliferative_rim_thickness_um"] = (
        outer[radial_valid] - inhibited[radial_valid]
    )
    out.loc[radial_valid, "inhibited_layer_thickness_um"] = (
        inhibited[radial_valid] - necrotic[radial_valid]
    )

    out["pimonidazole_band_area_fraction_2d"] = np.nan
    out["pimonidazole_band_width_um"] = np.nan
    out.loc[pimonidazole_valid, "pimonidazole_band_area_fraction_2d"] = (
        pim_outer[pimonidazole_valid] ** 2 - pim_inner[pimonidazole_valid] ** 2
    ) / outer[pimonidazole_valid] ** 2
    out.loc[pimonidazole_valid, "pimonidazole_band_width_um"] = (
        pim_outer[pimonidazole_valid] - pim_inner[pimonidazole_valid]
    )

    return out.reset_index(drop=True)


def summarize_oxygen_measurements(frame: pd.DataFrame) -> dict:
    """Summarize only author-kept rows, while auditing every source row."""
    required = {
        "cell_line",
        "condition_code",
        "scenario_memberships",
        "time_days",
        "outer_radius_um",
        "included_in_author_analysis",
        "radial_order_valid",
        "pimonidazole_band_order_valid",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"canonical oxygen table is missing columns: {missing}")

    metrics = (
        "outer_radius_um",
        "necrotic_core_radius_um",
        "necrotic_core_area_fraction_2d",
        "growth_inhibited_region_area_fraction_2d",
        "proliferative_rim_area_fraction_2d",
        "pimonidazole_band_area_fraction_2d",
        "proliferative_rim_thickness_um",
        "inhibited_layer_thickness_um",
    )
    included = frame.loc[frame["included_in_author_analysis"]].copy()
    groups = []
    grouped = included.groupby(
        ["cell_line", "condition_code", "time_days"], dropna=False, sort=True
    )
    for (cell_line, condition_code, day), subset in grouped:
        row = {
            "cell_line": None if pd.isna(cell_line) else str(cell_line),
            "condition_code": None if pd.isna(condition_code) else str(condition_code),
            "condition": None if pd.isna(condition_code) else str(condition_code),
            "scenario_memberships": sorted(
                set(subset["scenario_memberships"].astype(str))
            ),
            "time_days": None if pd.isna(day) else float(day),
            "n_rows_author_kept": int(len(subset)),
            "n_valid_radial_order": int(subset["radial_order_valid"].sum()),
            "n_valid_pimonidazole_band": int(subset["pimonidazole_band_order_valid"].sum()),
            "n_rows_with_pimonidazole_inner_radius_column": int(
                subset["source_has_pimonidazole_inner_radius"].sum()
            ),
        }
        for metric in metrics:
            values = pd.to_numeric(subset[metric], errors="coerce").dropna()
            row[f"{metric}_median"] = float(values.median()) if len(values) else None
        groups.append(row)

    return {
        "n_source_rows": int(len(frame)),
        "n_author_kept_rows": int(frame["included_in_author_analysis"].sum()),
        "n_excluded_by_source_keep_flag": int((~frame["included_in_author_analysis"]).sum()),
        "n_cell_lines": int(frame["cell_line"].nunique(dropna=True)),
        "n_condition_codes": int(frame["condition_code"].nunique(dropna=True)),
        "n_valid_radial_order_author_kept": int(frame["radial_order_valid"].sum()),
        "n_valid_pimonidazole_band_author_kept": int(
            frame["pimonidazole_band_order_valid"].sum()
        ),
        "n_rows_with_pimonidazole_inner_radius_column": int(
            frame["source_has_pimonidazole_inner_radius"].sum()
        ),
        "n_rows_without_pimonidazole_inner_radius_column": int(
            (~frame["source_has_pimonidazole_inner_radius"]).sum()
        ),
        "n_unmapped_scenario_rows_author_kept": int(
            (
                frame["included_in_author_analysis"]
                & frame["scenario_memberships"].eq("unmapped")
            ).sum()
        ),
        "grouped_descriptive_summaries": groups,
        "interpretation": (
            "Published processed radial measurements. Source Keep==1 inclusion is "
            "applied as in the authors' MATLAB analysis. Scenario memberships are "
            "multi-valued when baseline conditions are shared. Derived annular ratios "
            "are 2-D geometric proxies, not cell fractions or 3-D tissue volume fractions. "
            "No longitudinal trajectory or causal treatment effect is inferred."
        ),
    }
