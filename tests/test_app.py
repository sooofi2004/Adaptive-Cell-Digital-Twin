from pathlib import Path

import pytest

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
    assert any("Front-radius forecast" in item.value for item in at.subheader)
    assert any(metric.label == "Twin 90% interval coverage" for metric in at.metric)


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
