"""Scripts and app modules must only use package names that exist.

Several scripts and the Scenario Lab import inside functions or need downloaded data, so
a removed package function otherwise goes unnoticed where the data are absent.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from digital_twin.limited_obs import settings_from_config
from digital_twin.parameter_subspace import estimate_parameter_subspace

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted([*(ROOT / "scripts").glob("*.py"), *(ROOT / "app").glob("*.py")])


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_imported_package_names_exist(path):
    missing = []
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
            continue
        if node.module.split(".")[0] != "digital_twin":
            continue
        module = importlib.import_module(node.module)
        for alias in node.names:
            submodule = f"{node.module}.{alias.name}"
            if not hasattr(module, alias.name) and importlib.util.find_spec(submodule) is None:
                missing.append(submodule)
    assert not missing


def test_phase7_settings_load_from_the_registered_config():
    entries = yaml.safe_load((ROOT / "configs/phase7_limited_obs.yaml").read_text())["settings"]
    settings = settings_from_config(entries)
    assert [s.name for s in settings] == [e["name"] for e in entries]


def test_scenario_lab_identifiability_record_supports_the_subspace_estimate():
    entries = yaml.safe_load((ROOT / "configs/phase7_limited_obs.yaml").read_text())["settings"]
    source = "reports/experiments/identifiability_fisher/identifiability.json"
    assert source in (ROOT / "app/scenario_lab.py").read_text()
    record = json.loads((ROOT / source).read_text())
    for setting in settings_from_config(entries):
        subspace = estimate_parameter_subspace(
            record, [1, 2, 3, 4, 5, 6, 7], setting, (50, 50), 100.0,
            short_window=24, long_window=76, ratio=0.5,
        )
        basis = np.asarray(subspace["basis"])
        assert basis.shape[0] == 3
        assert np.allclose(basis.T @ basis, np.eye(basis.shape[1]))
