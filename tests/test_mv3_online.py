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
    at.selectbox(key="search_lead").select(6).run()
    assert "Hour 10" in at.metric[3].label
    assert len(at.dataframe[0].value) == 4
    at.checkbox(key="online_search").uncheck().run()
    assert len(at.metric) == 3
    at.checkbox(key="online_search").check().run()
    at.button(key="online_next").click().run()
    assert not at.exception and not at.error
    assert at.metric[0].value == "6" and at.metric[2].value == "1"
    at.checkbox(key="online_masks").check().run()
    assert not at.exception and any("4TU archive" in item.value for item in at.info)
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
    if (root / "data/raw/a549_mv3/MV3_collagen_2.4").is_dir():
        at.slider(key="online_time_tgf_beta/S2").set_value(17).run()
        at.checkbox(key="online_masks").check().run()
        assert any("no pixels" in item.value for item in at.warning)
        settled = at.metric[2].value
        at.radio(key="online_k").set_value(2.5).run()
        assert not at.warning and at.metric[2].value == settled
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


def test_decimal_target_uses_clock_time_without_nearest_matching(prior):
    twin = OnlineTwin("control/S1", prior)
    twin.observe(frame(0))
    twin.observe(frame(0.1))
    short, nearby = twin.forecast([0.2, 0.2000001])
    assert short["target"] == 0.3
    assert nearby["target"] > 0.3
    restored = OnlineTwin.load_checkpoint(twin.checkpoint(), through=0.1)
    scores = restored.observe(frame(0.3))
    assert len(scores) == 1 and scores[0]["issue_hash"] == digest(short)
    assert "speed" in scores[0]["error"]
    assert restored.observe(frame(0.3000001))[0]["issue_hash"] == digest(nearby)
    with pytest.raises(ValueError):
        twin.forecast([True])


def test_rate_scoring_requires_the_forecast_window(prior):
    twin = OnlineTwin("control/S1", prior)
    replay(twin, map(frame, range(5)), {4: [3]})
    due = twin.observe(frame(7))[0]
    assert "radius" in due["error"]
    for key in ("speed", "growth"):
        assert due["actual"][key] is None
        assert key not in due["error"]
        assert twin.get_state()["observed"][key] is not None
    twin.forecast([np.int64(1)])
    assert "speed" in twin.observe(frame(8))[0]["error"]
    assert (
        OnlineTwin.load_checkpoint(twin.checkpoint(), through=8).checkpoint() == twin.checkpoint()
    )


def test_rate_scoring_overlapping_horizons(prior):
    twin = OnlineTwin("control/S1", prior)
    replay(twin, map(frame, range(5)), {4: [1]})
    twin.observe(frame(4.5))
    twin.forecast([0.5])
    long, short = twin.observe(frame(5))
    assert "speed" not in long["error"]
    assert "speed" in short["error"]


def test_overlap_preserves_missing_and_distinguishes_shrinkage():
    from digital_twin.mv3_continuity import overlap

    a = np.zeros((10, 10), bool)
    b = a.copy()
    a[2:6, 2:6] = True
    assert overlap(a, b)["iou"] is None
    b[3:5, 3:5] = True
    assert overlap(a, b) == dict(iou=0.25, previous_retained=0.25, current_inside=1.0, shift_px=0.0)
    assert overlap(a, np.roll(a, 5, axis=0))["iou"] == 0
    with pytest.raises(ValueError):
        overlap(a, b[:5])


def test_inspection_is_prefix_only_and_checks_the_source(tmp_path, monkeypatch):
    from PIL import Image

    from digital_twin import mv3_continuity as qc

    folder = tmp_path / frames.sp.CONDITIONS["control"] / "S1"
    folder.mkdir(parents=True)
    pixels = np.random.default_rng(42).integers(0, 255, (512, 512), dtype=np.uint8)
    path = folder / "S1_s15t01.tif"
    Image.fromarray(pixels).save(path)
    obs = frame(0)
    obs["source"] = qc.hashlib.sha256(pixels.tobytes()).hexdigest()
    mask = np.zeros_like(pixels, bool)
    mask[100:120, 100:120] = True
    obs["values"]["radius"] = np.sqrt(mask.sum() / np.pi)
    monkeypatch.setattr(qc.sp, "occupied_mask", lambda *a, **kw: mask)
    rows = qc.continuity_rows(tmp_path, obs["uid"], [obs, frame(1)])
    assert [next(rows)["area_fraction"] for _ in qc.THRESHOLDS] == [1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="one source"):
        next(rows)
    with pytest.raises(ValueError, match="differs"):
        qc.checked_frame(tmp_path, obs["uid"], {**obs, "source": "incorrect"})


@pytest.fixture(scope="module")
def search_prior(data):
    uid = "control/S1"
    return fit_prior(split(data, uid), uid, search=True)


def test_search_bank_and_prefix_ranking(data, search_prior):
    from digital_twin.mv3_search import build_index, predict

    uid = "control/S1"
    training = split(data, uid)
    with pytest.raises(ValueError):
        build_index(data, uid)
    with pytest.raises(ValueError):
        build_index(training, uid, transfer=True)
    with pytest.raises(ValueError):
        build_index(dict(list(training.items())[:3]), uid)
    index = search_prior["search"]
    prefix = data[uid][:5]
    result = predict(index, prefix)
    assert [r["uid"] for r in result["matches"]] == sorted(training)
    assert all(r["distance"] == 0 for r in result["matches"])
    mutated = deepcopy(index)
    mutated["bank"]["control/S2"]["x"][5][0] += 5
    later = predict(mutated, prefix)
    assert later["matches"] == result["matches"]
    assert (
        later["forecasts"][0]["candidates"]["neighbors"]
        != (result["forecasts"][0]["candidates"]["neighbors"])
    )
    mutated["bank"]["control/S2"]["x"][4][0] += 1
    assert predict(mutated, prefix)["matches"][-1]["uid"] == "control/S2"
    contaminated = deepcopy(search_prior)
    contaminated["search"]["bank"][uid] = {}
    with pytest.raises(ValueError):
        OnlineTwin(uid, contaminated)


def test_search_ledger_and_nested_policy(data, search_prior):
    uid = "control/S1"
    modified = deepcopy(data)
    modified[uid][5]["values"]["radius"] += 100
    assert fit_prior(split(modified, uid), uid, search=True) == search_prior
    a = replay(OnlineTwin(uid, search_prior), data[uid][:5], {4: [1, 3, 4, 8, 9, 21]})
    b = replay(OnlineTwin(uid, search_prior), modified[uid][:5], {4: [1, 3, 4, 8, 9, 21]})
    assert a.checkpoint() == b.checkpoint()
    c = OnlineTwin.load_checkpoint(a.checkpoint(), through=4)
    for f in c.ledger:
        s = f["search"]
        assert s["risk"][s["model"]] == min(s["risk"].values())
        assert s["radius"] == s["candidates"][s["model"]]
        assert s["band"][0] <= s["radius"] <= s["band"][1]
        assert s["candidates"]["profile"] == pytest.approx(f["frozen"]["radius"])
        assert s["candidates"]["decelerating"] == pytest.approx(f["baseline"])
        assert s["radial"]["status"] == "updated"
    assert c.ledger[0]["search"]["risk"] == c.ledger[1]["search"]["risk"]
    before = c.ledger
    due = c.observe(modified[uid][5])[0]
    assert due["error"]["selected_radius"] == before[0]["search"]["radius"] - 145
    assert c.ledger == before and not a.scores
    assert "search" not in a.forecast([1.5])[0]
    a.observe(frame(5.5))
    assert "search" not in a.forecast([1])[0]


def test_search_rate_freezes_and_binds(data, search_prior):
    from digital_twin.mv3_search import predict

    index = search_prior["search"]
    rows = deepcopy(data["control/S1"][:5])
    rows[-1]["flags"] = ["edge"]
    assert predict(index, rows)["radial"]["status"] == "frozen"
    rows[-1]["flags"] = []
    for i, o in enumerate(rows):
        o["values"]["radius"] = 40 + 30 * i
        o["sd"]["radius"] = 0.01
    result = predict(index, rows)
    assert result["radial"]["status"] == "bounded"
    assert result["radial"]["rate"] == pytest.approx(0.24)
    rows[2]["t"] = 2.5
    with pytest.raises(ValueError):
        predict(index, rows)


def test_external_search_cohort_checks(data):
    import runpy

    script = Path(__file__).resolve().parents[1] / "scripts/evaluate_mv3_search.py"
    check = runpy.run_path(str(script))["check_external"]
    uid = "control/new"
    rows = [frame(t, uid) for t in range(26)]
    with pytest.raises(ValueError, match="overlapping source"):
        check(data, {uid: rows})
    for i, r in enumerate(rows):
        r["source"] = f"external-{i}"
    check(data, {uid: rows})
    with pytest.raises(ValueError, match="complete"):
        check(data, {uid: rows[:-1]})
    with pytest.raises(ValueError, match="overlapping IDs"):
        check(data, data)
