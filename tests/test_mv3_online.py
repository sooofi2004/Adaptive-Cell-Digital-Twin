"""Prefix, fold, uncertainty, ledger and restoration invariants."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from digital_twin import mv3_frames as frames
from digital_twin.mv3_folds import fit_prior, split
from digital_twin.mv3_online import OnlineTwin, digest, replay


def frame(t, uid="control/S1"):
    values = dict(radius=40 + t, extent=55 + t, occupied=5000 + 10 * t, dispersed=10 * t)
    values.update(dict.fromkeys(frames.SECTORS, None))
    return dict(
        uid=uid,
        t=t,
        values=values,
        sd=dict.fromkeys(values, 1.0),
        flags=[],
        source=str(t),
        intensity=128,
        version=frames.SPATIAL_FEATURE_VERSION,
    )


@pytest.fixture(scope="module")
def data():
    return {f"control/S{i}": [frame(t, f"control/S{i}") for t in range(26)] for i in range(1, 6)}


@pytest.fixture(scope="module")
def prior(data):
    return fit_prior(split(data, "control/S1"), "control/S1")


def test_crossfit(data, prior):
    key = "control/S1"
    with pytest.raises(ValueError):
        fit_prior(data, key)
    for k, train in prior["inner_training"].items():
        assert k not in train and key not in train
    changed = deepcopy(data)
    changed[key][8]["values"]["extent"] = 99999
    assert prior == fit_prior(split(changed, key), key)
    assert split(data, key, True) == {}
    with pytest.raises(ValueError):
        fit_prior(split(data, key), key, True)
    with pytest.raises(ValueError):
        OnlineTwin(key, {**prior, "calibration": [key]})


def test_delayed_scoring_and_restart(tmp_path, prior):
    a = OnlineTwin("control/S1", prior)
    replay(a, map(frame, range(5)), {3: [3], 4: [1, 2, 6]})
    original = a.ledger
    a.ledger[0]["prediction"]["radius"] = 0
    assert a.ledger == original
    path = tmp_path / "state.json"
    a.save_checkpoint(path)
    with pytest.raises(ValueError):
        OnlineTwin.load_checkpoint(path, through=3)
    b = OnlineTwin.load_checkpoint(path, through=4)
    for twin in a, b:
        assert not twin.observe(frame(5.5))
        assert len(twin.observe(frame(6))) == 2
        assert all(r["target"] == 6 for r in twin.scores)
        assert twin.ledger == original
        twin.forecast([1, 3])
    assert a.checkpoint() == b.checkpoint()
    obj = json.loads(a.checkpoint())
    obj["payload"]["ledger"][0]["prediction"]["radius"] = 0
    obj["checksum"] = digest(obj["payload"])
    with pytest.raises(ValueError):
        OnlineTwin.load_checkpoint(json.dumps(obj), through=6)


def test_reveal_guard(monkeypatch, prior):
    seen = []
    monkeypatch.setattr(frames, "read_image", lambda f: seen.append(f) or f)
    monkeypatch.setattr(frames, "measure", lambda uid, t, first, current: frame(t, uid))
    a = OnlineTwin("control/S1", prior)
    stream = frames.reveal(a.uid, list(range(10)))

    def guarded():
        for i in range(6):
            if i == 5:
                assert a.ledger[0]["target"] == 5 and len(seen) == 5
            yield next(stream)

    replay(a, guarded(), {4: [1, 3]})
    assert seen == list(range(6))
    assert a.ledger[0]["sources"] == [[t, str(float(t))] for t in range(5)]
    assert len(a.scores) == 1


def test_invalid_observations_and_bounds(prior):
    a = OnlineTwin("control/S1", prior)
    with pytest.raises(ValueError):
        a.forecast([1])
    a.observe(frame(0))
    before = a.checkpoint()
    for bad in [frame(0), frame(-1), frame(1, "control/S2"), frame(2), frame(3), frame(4)]:
        if bad["t"] == 2:
            bad["values"]["radius"] = 1e-10
        if bad["t"] == 3:
            bad["sd"]["extent"] = float("nan")
        if bad["t"] == 4:
            bad["flags"] = ["poor_focus"]
        with pytest.raises(ValueError):
            a.observe(bad)
    for h in [0, -1, float("inf"), 26]:
        with pytest.raises(ValueError):
            a.forecast([1, h])
    assert a.checkpoint() == before
    edge = frame(0.5)
    edge["flags"] = ["edge"]
    a.observe(edge)
    a.observe(frame(2))
    assert a.get_state()["observed"]["speed"] is None
    assert a.get_state()["direction"]["heading_deg"] is None
    assert a.forecast([1])[0]["prediction"]["sector_0"] is None
    a.observe(frame(3))
    noisy = frame(5)
    noisy["values"]["radius"] = 1000
    a.observe(noisy)
    p = a.get_state()["filtered"]["radius"]
    assert abs(p["slope"]) <= p["bound"] and p["status"] == "bounded"


def test_frame_local_equivalence():
    y, x = np.indices((96, 96))
    rng = np.random.default_rng(42)
    images = np.array(
        [rng.normal(120, np.where(np.hypot(y - 48, x - 48) < r, 25, 1)) for r in (16, 20, 22)]
    ).astype(np.uint8)
    obs = frames.measure("control/S1", 2, images[0], images[2])
    batch = frames.measure_spatial_phenotypes(images)
    ref, _ = frames.sp.extract_frame_observations(images)
    assert obs["values"]["radius"] == ref[2].r_core_px
    assert obs["values"]["extent"] == ref[2].r_extent90_px
    assert obs["values"]["dispersed"] == batch["features"]["dispersed_texture_area_px2"][2]
    np.testing.assert_allclose(
        np.array([obs["values"][k] for k in frames.SECTORS], float),
        batch["features"]["sector_radius_q90_px"][2],
        equal_nan=True,
    )


def test_real_replay():
    path = Path(__file__).resolve().parents[1] / "data/processed/mv3_online.json"
    if not path.exists():
        pytest.skip("requires verified 4TU frames and scripts/prepare_mv3.py")
    cohort = json.loads(path.read_text())["series"]
    key = "tgf_beta/S2"
    twin = OnlineTwin(key, fit_prior(split(cohort, key), key))
    replay(twin, cohort[key][:9], {4: [1, 4, 8], 8: [1, 3, 6]})
    resumed = OnlineTwin.load_checkpoint(twin.checkpoint(), through=8)
    replay(resumed, cohort[key][9:], {12: [3]})
    assert len(resumed.scores) == 7


def _render_replay(app_dir, root):
    import sys
    from pathlib import Path

    sys.path.insert(0, app_dir)
    from mv3_replay import render

    render(Path(root))


def test_replay_app_empty_then_one_step(tmp_path, data):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "app"
    at = AppTest.from_function(_render_replay, args=(str(app), str(tmp_path)), default_timeout=45)
    at.run()
    assert at.info and not at.exception
    cache = tmp_path / "data/processed/mv3_online.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"series": data}))
    at.run()
    assert not at.exception and not at.error
    assert at.metric[0].value == "5" and at.metric[2].value == "0"
    at.button(key="online_next").click().run()
    assert not at.exception and not at.error
    assert at.metric[0].value == "6" and at.metric[2].value == "1"
    at.slider(key="online_time_control/S1").set_value(4).run()
    assert at.metric[2].value == "0"


def test_real_track_b_online():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    if not (root / "data/processed/mv3_online.json").exists():
        pytest.skip("run scripts/prepare_mv3.py after downloading 4TU")
    at = AppTest.from_file(str(root / "app/mv3_replay.py"), default_timeout=90)
    at.run()
    assert not at.error and not at.exception
    at.selectbox(key="online_uid").select("tgf_beta/S2").run()
    at.slider(key="online_time_tgf_beta/S2").set_value(8).run()
    assert at.metric[2].value == "10"
    at.button(key="online_next").click().run()
    assert at.metric[2].value == "15"
    at.selectbox(key="online_channel").select("speed").run()
    assert not at.error and not at.exception


def test_future_pixels_cannot_change_the_prefix(prior):
    a = OnlineTwin("control/S1", prior)
    b = OnlineTwin(a.uid, prior)
    series = [frame(t) for t in range(26)]
    altered = deepcopy(series)
    for o in altered[5:]:
        o["values"]["radius"] *= 5
    replay(a, series[:5], {4: [1, 6]})
    replay(b, altered[:5], {4: [1, 6]})
    assert a.checkpoint() == b.checkpoint()
    replay(a, series[5:], {})
    replay(b, altered[5:], {})
    assert a.ledger == b.ledger and a.scores != b.scores
