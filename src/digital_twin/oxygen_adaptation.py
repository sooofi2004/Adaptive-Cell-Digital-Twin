"""Canonicalization of published tumour-spheroid oxygen-zone measurements.

The source consists of processed radial measurements, not raw microscopy images.
Derived area fractions are 2-D cross-sectional geometric proxies, not cell fractions
or 3-D volume fractions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "CellLine",
    "Condition",
    "Day",
    "OuterRadius",
    "InhibitedRadius",
    "NecroticRadius",
    "PIMOuterRadius",
)
OPTIONAL_COLUMNS = ("PIMInnerRadius",)


def canonicalize_oxygen_measurements(
    frame: pd.DataFrame,
    *,
    source_file: str = "",
) -> pd.DataFrame:
    """Rename source fields, validate radial nesting, and derive 2-D area proxies."""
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
    out["condition"] = frame[source_names["Condition"]].astype("string").str.strip()
    out["time_days"] = pd.to_numeric(frame[source_names["Day"]], errors="coerce")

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

    out["source_file"] = source_file
    out["source_row"] = np.arange(len(frame), dtype=int)

    outer = out["outer_radius_um"].to_numpy(dtype=float)
    inhibited = out["inhibited_boundary_radius_um"].to_numpy(dtype=float)
    necrotic = out["necrotic_core_radius_um"].to_numpy(dtype=float)
    pim_outer = out["pimonidazole_outer_radius_um"].to_numpy(dtype=float)
    pim_inner = out["pimonidazole_inner_radius_um"].to_numpy(dtype=float)

    outer_valid = np.isfinite(outer) & (outer > 0.0)
    radial_valid = (
        outer_valid
        & np.isfinite(inhibited)
        & np.isfinite(necrotic)
        & (necrotic >= 0.0)
        & (necrotic <= inhibited)
        & (inhibited <= outer)
    )
    pimonidazole_valid = (
        outer_valid
        & np.isfinite(pim_outer)
        & np.isfinite(pim_inner)
        & (pim_inner >= 0.0)
        & (pim_inner <= pim_outer)
        & (pim_outer <= outer)
    )
    out["measurement_valid"] = outer_valid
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
    """Return descriptive cell-line/condition/day summaries with validity counts."""
    required = {"cell_line", "condition", "time_days", "outer_radius_um"}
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
    groups = []
    grouped = frame.groupby(
        ["cell_line", "condition", "time_days"], dropna=False, sort=True
    )
    for (cell_line, condition, day), subset in grouped:
        row = {
            "cell_line": None if pd.isna(cell_line) else str(cell_line),
            "condition": None if pd.isna(condition) else str(condition),
            "time_days": None if pd.isna(day) else float(day),
            "n_rows": int(len(subset)),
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
        "n_rows": int(len(frame)),
        "n_cell_lines": int(frame["cell_line"].nunique(dropna=True)),
        "n_conditions": int(frame["condition"].nunique(dropna=True)),
        "n_valid_radial_order": int(frame["radial_order_valid"].sum()),
        "n_valid_pimonidazole_band": int(frame["pimonidazole_band_order_valid"].sum()),
        "n_rows_with_pimonidazole_inner_radius_column": int(
            frame["source_has_pimonidazole_inner_radius"].sum()
        ),
        "n_rows_without_pimonidazole_inner_radius_column": int(
            (~frame["source_has_pimonidazole_inner_radius"]).sum()
        ),
        "grouped_descriptive_summaries": groups,
        "interpretation": (
            "Published processed radial measurements. Derived annular ratios are 2-D "
            "geometric proxies, not cell fractions or 3-D tissue volume fractions. "
            "The output is descriptive and does not infer a longitudinal trajectory "
            "or a causal treatment effect."
        ),
    }
