"""External image audit. CI needs no network or raw images."""

import csv
import hashlib
import io
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
audit = runpy.run_path(str(ROOT / "scripts/evaluate_external_masks.py"))


def test_audit_identical_and_empty():
    ref = np.eye(4, dtype=np.uint8)
    match = audit["metrics"](ref.astype(bool), ref)
    assert match["dice"] == match["iou"] == 1
    assert match["absolute_px"] == 0
    miss = audit["metrics"](np.zeros_like(ref, dtype=bool), ref)
    assert miss["iou"] == miss["dice"] == miss["predicted_px"] == 0
    assert miss["error_px"] == pytest.approx(-np.sqrt(4 / np.pi))
    result = audit["summarize"]([dict(method="x", **r) for r in (match, miss)])["x"]
    assert result["empty"] == result["iou_below_half"] == 1
    assert result["absolute_pct"]["mean"] == pytest.approx(50)


def test_partial_overlap_and_wrong_component():
    ref = np.array([[1, 1, 1, 0]])
    partial = audit["metrics"](np.array([[True, False, False, True]]), ref)
    assert partial["dice"] == 2 / 5 and partial["iou"] == 1 / 4
    shifted = audit["metrics"](np.array([[False, True]]), np.array([[1, 0]]))
    assert shifted["iou"] == shifted["absolute_px"] == 0


@pytest.mark.parametrize("ref", [np.zeros((2, 2)), np.ones((3, 2)), np.full((2, 2), 255)])
def test_bad_reference(ref):
    with pytest.raises(ValueError):
        audit["metrics"](np.ones((2, 2), bool), ref)


def test_dark_baseline():
    gray = np.full((12, 12), 160, np.uint8)
    assert not audit["otsu"](gray).any()
    gray[4:9, 3:8] = gray[1, 1] = 5
    gray[5, 6] = 160
    mask = audit["otsu"](gray)
    assert mask.sum() == 25 and mask[5, 6] and not mask[1, 1]


def test_test_split_integrity(tmp_path):
    rows = audit["manifest"]()
    assert len({r["images_sha256"] for r in rows}) == 104
    path = tmp_path / "duplicate.csv"
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows[:-1] + [rows[0]])
    with pytest.raises(ValueError, match="complete"):
        audit["manifest"](path)


def test_checked_download_and_corrupt_cache(tmp_path, monkeypatch):
    stream = io.BytesIO()
    Image.new("L", (3, 2), 7).save(stream, format="PNG")
    data = stream.getvalue()
    read = audit["read_png"]
    monkeypatch.setitem(read.__globals__, "urlopen", lambda *a, **kw: io.BytesIO(data))
    row = dict(name="1_t.png", images_sha256="0" * 64, images_bytes=len(data))
    path = tmp_path / "images/1_t.png"
    with pytest.raises(ValueError, match="SHA-256"):
        read(tmp_path, row, "images", download=True)
    assert not path.exists()
    row["images_sha256"] = hashlib.sha256(data).hexdigest()
    assert (read(tmp_path, row, "images", download=True) == 7).all()
    path.write_bytes(data[::-1])
    with pytest.raises(ValueError, match="SHA-256"):
        read(tmp_path, row, "images", download=True)
    assert path.read_bytes() == data[::-1]


def test_fadu_core_and_contrast():
    gray = np.full((100, 100), 200, dtype=np.uint8)
    assert not audit["dark_core"](gray, 0.3).any()
    gray[25:75, 25:75] = 10
    dark, light = audit["dark_cores"](gray, [0.2, 0.5])
    assert dark[50, 50] and not dark[0, 0]
    assert 0 < dark.sum() < light.sum()
    with pytest.raises(ValueError):
        audit["dark_core"](gray, 1)


def test_no_validation_in_fit():
    with pytest.raises(ValueError, match="training"):
        audit["fit_cutoff"]([{"split": "validation"}], None, False)


def test_transfer_inputs_disjoint(tmp_path):
    train, valid = audit["transfer_manifest"]()
    assert len(train) == 32 and len(valid) == 108
    valid[-1]["images_sha256"] = train[0]["images_sha256"]
    path = tmp_path / "overlap.csv"
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=train[0].keys())
        writer.writeheader()
        writer.writerows(train + valid)
    with pytest.raises(ValueError, match="Repeated"):
        audit["transfer_manifest"](path)


def test_stored_measurements_match_summary():
    import json

    for follow_up in (False, True):
        path = audit["REPORT"]
        if follow_up:
            path = path / "transfer"
        summary = json.loads((path / "summary.json").read_text())
        if follow_up:
            assert (
                float(max(summary["fit"]["training_dice"], key=summary["fit"]["training_dice"].get))
                == summary["fit"]["fraction"]
            )
            summary = summary["validation"]
        with (path / "scores.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        inputs = audit["transfer_manifest"]()[1] if follow_up else audit["manifest"]()
        assert len(rows) == len(inputs) * len(summary)
        for method, result in summary.items():
            group = [r for r in rows if r["method"] == method]
            assert [r["name"] for r in group] == [r["name"] for r in inputs]
            assert sum(float(r["iou"]) < 0.5 for r in group) == result["iou_below_half"]
            for field in audit["FIELDS"]:
                values = [float(r[field]) for r in group]
                assert np.mean(values) == pytest.approx(result[field]["mean"], abs=1e-7)
                assert np.median(values) == pytest.approx(result[field]["median"], abs=1e-7)


def test_mask_view():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app/mv3_replay.py"), default_timeout=90).run()
    at.checkbox(key="external_mask_view").check().run()
    assert not at.exception and len(at.dataframe[0].value) == 104
    at.radio(key="external_mask_split").set_value("Follow-up validation · 108").run()
    assert not at.exception and len(at.dataframe[0].value) == 108
    assert at.radio(key="external_transfer_method").value == "dark core"
    at.radio(key="external_transfer_method").set_value("otsu").run()
    assert not at.exception and set(at.dataframe[0].value.method) == {"otsu"}
    at.radio(key="external_mask_split").set_value("Original test · 104").run()
    assert not at.exception and set(at.dataframe[0].value.method) == {"k=3.0"}
