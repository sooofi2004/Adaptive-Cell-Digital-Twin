"""Small software cases. None represents a measured tumour."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from digital_twin.regrowth import TIMES, auc, columns, features, score_batch


def cohort(date, plate):
    rng = np.random.default_rng(42 + plate)
    n = 12
    fields = {k: rng.normal(size=n) for t in TIMES for k in columns(t)}
    return pd.DataFrame(
        dict(
            batch=date,
            plate=plate,
            well=[f"{date}-{i}" for i in range(n)],
            event=[0, 1] * 6,
            line="SAS",
            time=30,
            temperature=42.5,
            **{"dose (Gy)": np.arange(n)},
            **fields,
        )
    )


def test_pre_event_design():
    a, b = cohort("20190315", 102), cohort("20190617", 3)
    pred = score_batch(a, b)
    b["diagnosis"] = 1 - b.event
    b["event"] = 0
    b["DaysofRelapse"] = 7
    b["original_firstorder_Mean_day7"] = 999
    pd.testing.assert_frame_equal(pred, score_batch(a, b))
    b[columns(5)] = 1e3
    later = score_batch(a, b)
    np.testing.assert_array_equal(pred.day3, later.day3)
    assert not np.allclose(pred.day5, later.day5)
    with pytest.raises(ValueError):
        features(b, 7)
    with pytest.raises(ValueError):
        score_batch(a, b.assign(plate=102))


def test_auc_ties_and_arm_breakdown():
    assert auc([0, 1], [0.3, 0.3]) == 0.5
    assert auc([0, 1], [0.1, 0.9]) == 1
    assert auc([0, 1], [0.9, 0.1]) == 0
    with pytest.raises(ValueError):
        auc([0, 0], [0.1, 0.2])
    path = Path(__file__).resolve().parents[1] / "reports/experiments/growth"
    scores = pd.read_csv(path / "regrowth_predictions.csv")
    assert len(scores) == 2586 and scores.well.is_unique
    assert scores.plate.nunique() == 44 and 21 not in scores.plate.values
    assert scores.well.str.contains("20190617").all()
    assert scores.event.sum() == 1009
    for model in ["day0", "day3", "day5", "protocol"]:
        assert scores[model].between(0, 1).all()
