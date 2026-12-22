from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from digital_twin.data.spheroids import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("streamlit")
needs_data = pytest.mark.skipif(not (ROOT / "data/raw/mdck/U_total_1.mat").exists(),
                                reason="run scripts/download_datasets.py first")


@needs_data
def test_replay_app_runs_headless():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    assert any("digital twin" in t.value.lower() for t in at.title)
    headers = [item.value for item in at.header]
    assert any("Track B" in value and "MV3" in value for value in headers)
    assert any("CAGA12-GFP" in value for value in headers)
    assert any("Track C" in value and "GBM" in value for value in headers)
    assert at.metric  # forecast issued earlier was scored against a revealed frame


@needs_data
def test_scenario_lab_runs_on_the_training_grid():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception

    # Keep the integration test short while exercising the actual Twin pipeline.
    next(x for x in at.select_slider if x.key == "scenario_total_hours").set_value(4)
    next(x for x in at.select_slider if x.key == "scenario_origin_hours").set_value(2)
    at.run()
    next(x for x in at.button if x.key == "scenario_run_button").click()
    at.run(timeout=300)

    assert not at.exception, at.exception
    assert any("Scenario digital twin" in title.value for title in at.header)
    assert any(metric.label == "Observed pixels at origin" for metric in at.metric)


MV3_ROOT = ROOT / "data/raw/a549_mv3/MV3_collagen_2.4"
needs_mv3_data = pytest.mark.skipif(
    not MV3_ROOT.exists(),
    reason="run scripts/download_datasets.py a549_mv3 first",
)


@needs_data
@needs_mv3_data
def test_mv3_front_twin_runs_headless_on_real_images():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    next(button for button in at.button if button.key == "track_b_run").click()
    at.run(timeout=300)

    assert not at.exception, at.exception
    _assert_csidt_forecast(at)


def _assert_csidt_forecast(at):
    subheaders = [item.value for item in at.subheader]
    assert "Current digital-twin state and parameter estimates" in subheaders
    assert "Front-radius forecast" in subheaders
    labels = {metric.label for metric in at.metric}
    assert {"Phenotype regime", "Current core radius (px)"} <= labels


def _write_synthetic_mv3(root: Path) -> None:
    """Expanding speckled discs in the archive's folder layout; no measured data."""
    yy, xx = np.mgrid[:160, :160]
    for number in range(1, 5):
        rng = np.random.default_rng(number)
        folder = root / CONDITIONS["control"] / f"S{number}"
        folder.mkdir(parents=True)
        for frame in range(18):
            radius = 24.0 + (14.0 + number) * (1.0 - np.exp(-frame / 9.0))
            inside = np.hypot(yy - 80.0, xx - 80.0) <= radius
            image = np.where(
                inside, rng.normal(175.0, 18.0, inside.shape), rng.normal(180.0, 1.0, inside.shape)
            )
            Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(
                folder / f"t{frame:02d}.tif"
            )


def _track_b_only(root: str, app_dir: str):
    import sys
    from pathlib import Path

    sys.path.insert(0, app_dir)
    import track_b_lab

    original = track_b_lab.DATA_ROOT, track_b_lab.ROOT
    try:
        track_b_lab.DATA_ROOT = Path(root)
        track_b_lab.ROOT = Path(root)  # never read a local cache of real observations
        track_b_lab.render_track_b_lab()
    finally:
        track_b_lab.DATA_ROOT, track_b_lab.ROOT = original


def test_track_b_lab_runs_on_a_synthetic_archive(tmp_path):
    """Exercises the live lab in CI, where the 0.85 GB image archive is absent."""
    from streamlit.testing.v1 import AppTest

    _write_synthetic_mv3(tmp_path)
    at = AppTest.from_function(
        _track_b_only, args=(str(tmp_path), str(ROOT / "app")), default_timeout=300
    )
    at.run()
    assert not at.exception, at.exception
    assert not at.error, at.error
    next(button for button in at.button if button.key == "track_b_run").click()
    at.run(timeout=300)
    assert not at.exception, at.exception
    _assert_csidt_forecast(at)

    next(button for button in at.button if button.key == "track_b_spatial_run").click()
    at.run(timeout=300)
    assert not at.exception, at.exception
    assert not at.error, at.error
    labels = {metric.label for metric in at.metric}
    assert {
        "Invasion burden / core area",
        "Dispersed texture area (px²)",
        "Directionality permutation p",
    } <= labels


@needs_data
def test_reporter_kinetics_tab_runs_headless():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    headers = [item.value for item in at.header]
    assert any("CAGA12-GFP" in value for value in headers)
    assert any(
        "Condition-level kinetic summaries" in item.value for item in at.subheader
    )
