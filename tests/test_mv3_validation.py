"""Tests of frozen-selector comparisons and duplicate-field screening."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from digital_twin.mv3_comparison import compare
from digital_twin.mv3_folds import SCHEDULE

ROOT = Path(__file__).resolve().parents[1]


def cohort():
    rows = []
    for arm, uid, error in [("control", "A", 1), ("control", "B", 2), ("tgf_beta", "C", 4)]:
        for origin, leads in SCHEDULE.items():
            for lead in leads:
                rows.append(
                    dict(
                        uid=f"{arm}/{uid}",
                        arm=arm,
                        origin=origin,
                        target=origin + lead,
                        lead=lead,
                        r0=10,
                        actual=10,
                        selected=10 + error,
                        profile=13,
                        covered=not (origin == 4 and lead <= 6),
                    )
                )
    return pd.DataFrame(rows)


def test_paired_units_stratified_interval_and_omissions():
    data = cohort()
    summary, table = compare(data)
    assert summary["reduction"] == pytest.approx((0.2 + 0.1 - 0.1) / 3)
    assert summary["wins"] == 2
    assert summary["five_percent_gain"]
    assert summary["coverage"] == pytest.approx(0.90)
    assert summary["coverage_in_range"]
    assert not summary["arm_margin"]
    assert summary["lead_margin"]
    assert summary["all_origin_deletions_win"]
    assert summary["stratified_95"] == pytest.approx([0.1 / 3, 0.3 / 3])
    assert len(table[table.group == "omit_origin"]) == 4
    assert len(table[table.group == "omit_spheroid"]) == 3
    assert compare(data.sample(frac=1, random_state=1))[0] == summary


def test_recompute_after_deleting_origin():
    data = cohort()
    data.loc[data.origin == 12, "selected"] = 30
    summary, table = compare(data)
    assert not summary["all_origin_deletions_win"]
    assert not summary["five_percent_gain"]
    assert not summary["lead_margin"]
    row = table[(table.group == "omit_origin") & (table.level == 12)]
    assert row.reduction.item() == pytest.approx((0.2 + 0.1 - 0.1) / 3)


def test_unpaired_or_mismatched_targets_rejected():
    df = cohort()
    with pytest.raises(ValueError, match="unique"):
        compare(pd.concat([df, df.iloc[:1]]))
    with pytest.raises(ValueError, match="schedule"):
        compare(df.iloc[1:])
    with pytest.raises(ValueError, match="multiple"):
        compare(df[df.uid == "control/A"])
    with pytest.raises(ValueError, match="clock"):
        compare(df.assign(target=df.target + 1))
    with pytest.raises(ValueError, match="invalid radius"):
        compare(df.assign(profile=np.nan))
    df.loc[(df.origin == 8) & (df.lead == 1), "actual"] = 11
    with pytest.raises(ValueError, match="inconsistent"):
        compare(df)


def test_screen_checks_field_ids_pixels_and_order(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    ns = runpy.run_path(str(ROOT / "scripts/check_mv3_short_fields.py"))
    screen = ns["screen"]
    paths = [Path(f"sample_s02t{i:02}.tif") for i in range(1, 11)]
    monkeypatch.setitem(screen.__globals__, "thumbnail", lambda _: np.array([0.0, 1.0]))
    assert screen(paths, ["A"], np.array([[1.0, 0.0]]), {"03"})["distinct"]
    assert not screen(paths, ["A"], np.array([[1.0, 0.0]]), {"02"})["distinct"]
    result = screen(paths, ["A"], np.array([[0.0, 1.0]]), {"03"})
    assert not result["distinct"] and result["near_duplicate_frames"] == 10
    with pytest.raises(ValueError, match="one field"):
        screen(paths[::-1], ["A"], np.array([[1.0, 0.0]]), {"03"})


def test_external_duplicate_within_specimen():
    check = runpy.run_path(str(ROOT / "scripts/evaluate_mv3_search.py"))["check_external"]
    uid = "control/new"
    rows = [dict(uid=uid, t=i, source=str(i)) for i in range(26)]
    rows[-1]["source"] = rows[0]["source"]
    with pytest.raises(ValueError, match="repeated source"):
        check({"control/train": [dict(source="unseen")]}, {uid: rows})


def test_external_manifest_clock_and_overlap(tmp_path, monkeypatch):
    from digital_twin import mv3_external as ext

    manifest = tmp_path / "frames.csv"
    header = "study,uid,hour,image\n"
    lines = []
    for i in reversed(range(26)):
        (tmp_path / f"{i}.jpg").touch()
        lines.append(f"new-study,control/A,{i},{i}.jpg\n")
    manifest.write_text(header + "".join(lines))
    study, paths = ext.image_paths(manifest)
    assert study == "new-study"
    assert [int(p.stem) for p in paths["control/A"]] == list(range(26))
    monkeypatch.setattr(ext, "thumbnail", lambda p: np.array([0.0, 1.0]))
    import hashlib

    cache = {"audit": {}, "sha256": {"0.jpg": hashlib.sha256(b"").hexdigest()}}
    with pytest.raises(ValueError, match="possible duplicate"):
        ext.prepare_external(manifest, tmp_path, cache)
    manifest.write_text(header + "".join(lines[:-1]))
    with pytest.raises(ValueError, match="complete hours"):
        ext.image_paths(manifest)
    manifest.write_text(header + "".join(lines + [lines[-1]]))
    with pytest.raises(ValueError, match="duplicate hour"):
        ext.image_paths(manifest)
    manifest.write_text(header + "new-study,control/A,0,../outside.jpg\n")
    with pytest.raises(ValueError, match="inside"):
        ext.image_paths(manifest)
