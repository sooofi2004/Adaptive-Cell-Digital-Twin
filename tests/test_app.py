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
    assert any("replay" in t.value.lower() for t in at.title)
    assert at.metric  # forecast issued earlier was scored against a revealed frame
