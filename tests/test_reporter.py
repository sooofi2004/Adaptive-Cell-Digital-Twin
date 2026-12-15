from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from digital_twin.data import reporter as rp

ROOT = Path(__file__).resolve().parents[1]


def test_parse_table_reads_labelled_blocks(tmp_path):
    rows = [["30mbar", "IF", None, None], ["GFP", None, None, None], ["S2", None, None, None],
            ["Hours", "S.No", "Mean", "Normalized"]]
    rows += [[h, i, 5.0 + h, 1.0 + 0.1 * h] for i, h in enumerate(range(0, 25, 5))]
    rows += [[None] * 4, ["Hour", None, "Mean", "Normalized"], ["t=0", None, 1.0, 1.0]]
    path = tmp_path / "t.xlsx"
    pd.DataFrame(rows).to_excel(path, header=False, index=False)
    out = rp.parse_table(path, "cond")
    assert len(out) == 1 and out[0].label == "S2"
    np.testing.assert_allclose(out[0].hours, [0, 5, 10, 15, 20])
    np.testing.assert_allclose(out[0].normalized, 1 + 0.1 * out[0].hours)


def test_kinetic_fit_recovers_parameters_when_saturating():
    t = np.arange(0, 71, 5.0)
    f = rp.kinetic(t, 4.0, 15.0)
    amp, tau, rmse = rp.fit_kinetic(t, f)
    assert abs(amp - 4.0) < 0.05 and abs(tau - 15.0) < 0.5 and rmse < 1e-6


def test_roi_signal_tracks_brightening_spheroid():
    yy, xx = np.mgrid[:200, :200]
    disc = np.hypot(xx - 100, yy - 100) < 30
    frames = np.stack([np.where(disc, 10 + 5 * k, 2) for k in range(4)]).astype(np.uint8)
    sig = rp.roi_signal(frames, dilate=5)
    assert sig[0] == 1.0 and np.all(np.diff(sig) > 0)


def test_reporter_kinetics_result_table_has_consistent_series_and_first_order_fits():
    import json

    from digital_twin.data.reporter import kinetic

    result_path = ROOT / "reports/experiments/reporter_kinetics.json"
    if not result_path.exists():
        pytest.skip("precomputed reporter kinetic results are not present")
    result = json.loads(result_path.read_text())
    assert result["fits"]
    for fit in result["fits"]:
        hours = np.asarray(fit["hours"], dtype=float)
        values = np.asarray(fit["normalized"], dtype=float)
        assert hours.shape == values.shape
        assert np.all(np.diff(hours) > 0)
        np.testing.assert_allclose(
            kinetic(hours, fit["A"], fit["tau_h"]),
            1.0 + fit["A"] * (1.0 - np.exp(-hours / fit["tau_h"])),
        )
        assert fit["initial_rate_per_h"] == pytest.approx(
            fit["A"] / fit["tau_h"], rel=1e-8
        )
