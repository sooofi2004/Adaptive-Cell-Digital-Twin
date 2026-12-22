"""Tests for published oxygen-adaptation tumour-spheroid radial measurements."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digital_twin.oxygen_adaptation import (
    canonicalize_oxygen_measurements,
    summarize_oxygen_measurements,
)


def _source_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "CellLine": ["WM983", "WM164", "WM793"],
        "Condition": [8, 17, 3],
        "Day": [2, 4, 6],
        "Keep": [1, 1, 1],
        "OuterRadius": [100.0, 120.0, 90.0],
        "InhibitedRadius": [70.0, 80.0, 60.0],
        "NecroticRadius": [30.0, 40.0, 20.0],
        "PIMOuterRadius": [95.0, 110.0, 85.0],
        "PIMInnerRadius": [75.0, 90.0, 65.0],
        "fname": ["a", "b", "c"],
        "ExpID": [1, 1, 2],
        "Replicate": [1, 2, 1],
    })


def test_oxygen_radial_measurements_are_canonicalized_with_correct_2d_ratios():
    result = canonicalize_oxygen_measurements(_source_frame(), source_file="test.xlsx")
    row = result.iloc[0]
    assert row["radial_order_valid"]
    assert row["pimonidazole_band_order_valid"]
    assert row["necrotic_core_area_fraction_2d"] == pytest.approx(0.09)
    assert row["growth_inhibited_region_area_fraction_2d"] == pytest.approx(0.40)
    assert row["proliferative_rim_area_fraction_2d"] == pytest.approx(0.51)
    assert row["proliferative_rim_thickness_um"] == pytest.approx(30.0)
    assert row["inhibited_layer_thickness_um"] == pytest.approx(40.0)
    assert row["pimonidazole_band_area_fraction_2d"] == pytest.approx(0.34)
    assert row["pimonidazole_band_width_um"] == pytest.approx(20.0)
    assert row["source_file"] == "test.xlsx"


def test_invalid_radial_order_is_flagged_and_derived_values_are_not_clipped():
    source = _source_frame()
    source.loc[0, "InhibitedRadius"] = 20.0
    result = canonicalize_oxygen_measurements(source)
    assert not result.loc[0, "radial_order_valid"]
    assert np.isnan(result.loc[0, "necrotic_core_area_fraction_2d"])
    assert np.isnan(result.loc[0, "proliferative_rim_area_fraction_2d"])


def test_missing_pimonidazole_values_remain_missing_not_imputed():
    source = _source_frame()
    source.loc[1, "PIMOuterRadius"] = np.nan
    result = canonicalize_oxygen_measurements(source)
    assert not result.loc[1, "pimonidazole_band_order_valid"]
    assert np.isnan(result.loc[1, "pimonidazole_band_area_fraction_2d"])


def test_required_columns_are_enforced():
    with pytest.raises(ValueError, match="missing required columns"):
        canonicalize_oxygen_measurements(pd.DataFrame({"CellLine": ["WM983b"]}))


def test_summary_reports_validity_counts_and_group_sizes():
    result = canonicalize_oxygen_measurements(_source_frame())
    summary = summarize_oxygen_measurements(result)
    assert summary["n_source_rows"] == 3
    assert summary["n_valid_radial_order_author_kept"] == 3
    assert summary["n_valid_pimonidazole_band_author_kept"] == 3
    assert len(summary["grouped_descriptive_summaries"]) == 3



def test_absent_optional_pimonidazole_inner_radius_is_not_imputed():
    source = _source_frame().drop(columns=["PIMInnerRadius"])
    result = canonicalize_oxygen_measurements(source, source_file="no-pim-inner.xlsx")
    assert result["source_has_pimonidazole_inner_radius"].eq(False).all()
    assert result["included_in_author_analysis"].all()
    assert not result["pimonidazole_band_order_valid"].any()
    assert result["pimonidazole_band_area_fraction_2d"].isna().all()
    assert result["pimonidazole_band_width_um"].isna().all()


def test_source_headers_with_whitespace_and_case_variants_are_normalized():
    source = _source_frame().rename(columns={
        "PIMInnerRadius": " piminnerradius ",
        "OuterRadius": " outerradius ",
    })
    result = canonicalize_oxygen_measurements(source)
    assert result["source_has_pimonidazole_inner_radius"].all()
    assert result["radial_order_valid"].all()
    assert result["pimonidazole_band_order_valid"].all()



def test_source_keep_flag_is_applied_before_derived_summaries():
    source = _source_frame()
    source.loc[1, "Keep"] = 0
    result = canonicalize_oxygen_measurements(source)
    excluded = result.loc[1]
    assert not excluded["included_in_author_analysis"]
    assert excluded["radial_geometry_valid"]
    assert not excluded["radial_order_valid"]
    assert np.isnan(excluded["necrotic_core_area_fraction_2d"])
    assert not excluded["pimonidazole_band_order_valid"]
    summary = summarize_oxygen_measurements(result)
    assert summary["n_source_rows"] == 3
    assert summary["n_author_kept_rows"] == 2
    assert summary["n_excluded_by_source_keep_flag"] == 1


def test_source_condition_codes_have_nonexclusive_author_scenario_membership():
    source = _source_frame()
    result = canonicalize_oxygen_measurements(source)
    wm164 = result.loc[result["cell_line"] == "WM164"].iloc[0]
    wm983 = result.loc[result["cell_line"] == "WM983"].iloc[0]
    assert wm164["scenario_memberships"] == (
        "normoxia_21pct_all_days;deoxygenation_21_to_2pct_after_day2"
    )
    assert wm983["scenario_memberships"] == "unmapped"
