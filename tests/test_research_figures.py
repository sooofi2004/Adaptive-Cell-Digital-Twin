"""The figure and report scripts run on committed tables and on synthetic images."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from digital_twin.data.spheroids import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]


def _run(*args, check=True):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True,
                          text=True, check=check)


def test_track_a_figure_and_skipped_phenotype_figure(tmp_path):
    _run("scripts/generate_research_figures.py", "--out", tmp_path, "--only", "fig4", "fig7",
         "--phenotypes", tmp_path / "absent.json")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["fig4_phenotype_trajectories"]["status"] == "skipped"
    entry = manifest["fig7_track_a_operator"]
    assert entry["status"] == "generated"
    assert set(entry["inputs"]) == {
        "reports/experiments/phase2/loo/per_fold_rmse.csv",
        "reports/experiments/phase2/operator/per_fold_rmse.csv",
        "reports/experiments/phase5/runs.csv",
    }
    for suffix in ("png", "pdf"):
        assert (tmp_path / f"fig7_track_a_operator.{suffix}").stat().st_size > 5000
    readme = (tmp_path / "README.md").read_text()
    assert "Not generated" in readme and entry["caption"] in readme


@pytest.fixture(scope="module")
def synthetic_phenotypes(tmp_path_factory):
    """Phase 16 evaluation of speckled discs in the archive layout; no measured data."""
    root = tmp_path_factory.mktemp("mv3")
    yy, xx = np.mgrid[:112, :112]
    distance = np.hypot(yy - 56.0, xx - 56.0)
    for seed, folder_name in enumerate(CONDITIONS.values()):
        rng = np.random.default_rng(seed)
        folder = root / folder_name / "S1"
        folder.mkdir(parents=True)
        for frame in range(18):
            inside = distance <= 18.0 + 0.6 * frame
            image = np.where(inside, rng.normal(175.0, 18.0, inside.shape),
                             rng.normal(180.0, 1.0, inside.shape))
            Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(
                folder / f"t{frame:02d}.tif")
    config = yaml.safe_load((ROOT / "configs/phase13_final_twin.yaml").read_text())
    config["protocol"]["raw_data_root"] = str(root)
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    _run("scripts/evaluate_spatial_phenotypes.py", "--config", root / "config.yaml",
         "--out-dir", root)
    return root / "spatial_phenotypes_real_evaluation.json"


def test_phenotype_figures_and_report_accept_the_evaluation_output(synthetic_phenotypes, tmp_path):
    report = json.loads(synthetic_phenotypes.read_text())
    assert report["feature_version"] == "mv3_spatial_phenotype_v3"
    assert report["frame_flag_counts"]["n_frames"] == 54
    _run("scripts/generate_research_figures.py", "--out", tmp_path, "--only", "fig4", "fig5",
         "--phenotypes", synthetic_phenotypes)
    assert len(list(tmp_path.glob("*.pdf"))) == 2
    printed = _run("scripts/report_spatial_phenotypes.py", synthetic_phenotypes).stdout
    assert "3 of 3 spheroids usable, 54 frames" in printed
    assert "5 % expected by chance" in printed


def test_phenotype_figures_reject_an_older_feature_version(synthetic_phenotypes, tmp_path):
    report = json.loads(synthetic_phenotypes.read_text())
    report["feature_version"] = "mv3_spatial_phenotype_v2"
    old = tmp_path / "old.json"
    old.write_text(json.dumps(report))
    result = _run("scripts/generate_research_figures.py", "--out", tmp_path, "--only", "fig4",
                  "--phenotypes", old, check=False)
    assert result.returncode != 0
    assert "unsupported phenotype version" in result.stderr
