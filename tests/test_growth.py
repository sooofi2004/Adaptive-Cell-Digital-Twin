from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from digital_twin.growth import Archive, gompertz
from digital_twin.growth_validation import (
    calibration,
    evaluate,
    fit,
    matrices,
    outcomes,
    references,
    run_fold,
)

DATA = Path(__file__).resolve().parents[1] / "data/external/growth"
T = np.array([0, 3, 5, 7, 10, 12, 14, 17])


def example():
    return Archive.fit(T, {str(i): 100 + i + (2 + 0.3 * i) * T for i in range(8)})


def test_sequential_is_joint_gaussian():
    a = example()
    y = np.array([108, 116, 129, 130])
    g = a.start("other")
    for t, r in zip(T[:4], y, strict=True):
        g.observe(t, r)
    # Independent joint Gaussian conditioning against all measurements at once.
    cross = a.signal[:, :4]
    gain = cross @ np.linalg.inv(a.signal[:4, :4] + np.diag(a.noise[:4]))
    np.testing.assert_allclose(g.mean, a.mean + gain @ (y - a.mean[:4]))
    np.testing.assert_allclose(g.cov, a.signal - gain @ cross.T, atol=1e-10)
    assert np.linalg.eigvalsh(g.cov).min() > -1e-9
    assert g.state()["velocity"] == pytest.approx((g.mean[3] - g.mean[2]) / 2)


def test_update_after_settlement_and_reissue():
    g = example().start("abc")
    with pytest.raises(ValueError):
        g.forecast()
    assert g.observe(0, 110) == []
    issue = g.forecast()[1]
    g.forecast()[1]["prediction"] = 999
    for t, r in [(0, 111), (5, 112), (3, -1), (3, np.nan), (3, np.inf)]:
        with pytest.raises(ValueError):
            g.observe(t, r)
    g.observe(3, 121)
    new = g.forecast()[0]
    assert issue["prediction"] != new["prediction"]
    due = g.observe(5, 130)
    assert [r["prediction"] for r in due] == [issue["prediction"], new["prediction"]]
    assert all(r["error"] == r["prediction"] - 130 for r in due)


def test_inputs():
    with pytest.raises(ValueError):
        example().start("1")
    with pytest.raises(ValueError):
        Archive.fit([0, 0], {"a": [2, 1], "b": [1, 2]})
    with pytest.raises(ValueError):
        Archive.fit([0, 1], {"a": [2, np.nan], "b": [1, 2]})
    flat = Archive.fit([0, 1], {"a": [40, 40], "b": [40, 40]}).start("c")
    flat.observe(0, 40)
    assert flat.forecast()[0]["prediction"] == 40


def test_baseline_recovers_noise_free_gompertz():
    r = 100 * np.exp(0.7 * (1 - np.exp(-0.16 * T)))
    np.testing.assert_allclose(gompertz(T[:4], r[:4], T[4:]), r[4:], rtol=1e-6)


def test_units():
    assert outcomes(15, 10, 2) == dict(
        diameter_px=30, diameter_change_pct=50, area_change_pct=125, radial_speed_px_per_time=2.5
    )
    with pytest.raises(ValueError):
        outcomes(15, 10, 0)


@pytest.mark.parametrize(
    "filename,count,n_train,n_rows,origins",
    [("plate21", 60, 24, 840, [5, 7, 10, 12]), ("mv3", 15, 4, 900, [4, 8, 12, 16])],
)
def test_frames_and_splits(filename, count, n_train, n_rows, origins):
    df = pd.read_csv(DATA / (filename + ".csv"))
    meta, radii = matrices(df)
    assert len(meta) == count
    s, states, folds = evaluate(df, origins)
    assert len(s) == n_rows and s.covered.notna().all()
    assert len(states) == len(df)
    assert not s.duplicated(["uid", "origin", "target"]).any()
    assert (s.target > s.origin).all()
    assert (s.lo <= s.twin).all() and (s.hi >= s.twin).all()
    for uid, keys in folds.items():
        assert len(keys) == n_train and uid not in keys
        assert (meta.loc[keys].block != meta.loc[uid].block).all()
        assert (meta.loc[keys].group == meta.loc[uid].group).all()
    if filename == "plate21":
        np.testing.assert_allclose(np.pi * df.radius_px**2, df.area_px2)
        assert df.border.notna().all()
        assert (radii.columns == T).all()


def test_holdout_mutation_cannot_change_forecast_or_width():
    frame = pd.read_csv(DATA / "plate21.csv")

    def score(df):
        meta, r = matrices(df)
        member = "FaDu/07B"
        keys = references(meta, member)
        widths = calibration(meta.loc[keys], r.loc[keys], keys, [7])
        return pd.DataFrame(run_fold(fit(r, keys), member, r.loc[member], [7], widths)[0])

    before = score(frame)
    frame.loc[
        ((frame.block == 7) & (frame.uid != "FaDu/07B"))
        | ((frame.uid == "FaDu/07B") & (frame.time > 7)),
        "radius_px",
    ] *= 2
    after = score(frame)
    assert (before.actual != after.actual).all()
    pd.testing.assert_frame_equal(before.drop(columns="actual"), after.drop(columns="actual"))
    frame.loc[2, "pixels_sha256"] = frame.loc[1, "pixels_sha256"]
    with pytest.raises(ValueError):
        matrices(frame)


def test_growth_app():
    app = pytest.importorskip("streamlit.testing.v1")
    at = app.AppTest.from_file(str(DATA.parents[2] / "app/growth_twin.py"), default_timeout=30)
    at.run()
    assert not at.exception and len(at.metric) == 3
    before = at.metric[0].value
    at.checkbox[0].check().run()
    assert not at.exception and before == at.metric[0].value
    at.radio[0].set_value("Enter a new series").run()
    at.text_input[0].set_value("200,255,318,365").run()
    assert not at.exception and len(at.metric) == 3


def test_vignette_does_not_replace_spheroid():
    from digital_twin.data.plate21 import choose_components, masks

    frame = np.zeros((80, 80), dtype=bool)
    frame[:30, :30] = True
    frame[35:50, 35:50] = True
    frame[40, 40] = False
    original, corrected = choose_components(frame)
    assert original.sum() == 900 and corrected.sum() == 225 and corrected[40, 40]
    with pytest.raises(ValueError):
        choose_components(frame[:31, :31])
    with pytest.raises(ValueError):
        next(masks(np.zeros((10, 10), np.uint8)))


def test_primary_measurement_correction():
    df = pd.read_csv(DATA / "plate21.csv")
    replaced = df[df.border_replaced]
    assert len(replaced) == 6 and set(replaced.time) == {0} and not df.border.any()
    np.testing.assert_array_equal(df.radius_px != df.original_px, df.border_replaced)
    assert (df.low_px <= df.radius_px).all() and (df.radius_px <= df.high_px).all()
