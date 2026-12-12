"""Seed reproducibility, filter consistency and per-experiment aggregation (no raw data)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from digital_twin.assimilation import analysis
from digital_twin.pod import fit_pod
from digital_twin.twin import DigitalTwin, TwinConfig

ROOT = Path(__file__).resolve().parents[1]


def _toy_twin(seed, record=False):
    rng = np.random.default_rng(0)
    snaps = 100 + rng.random((30, 6, 6)) * 100
    pod = fit_pod(snaps, rank=4)

    def prop(fields, phis, n):
        g = np.exp(phis[:, 1])[:, None, None]
        return np.stack([fields * (1 + 0.05 * g) ** (i + 1) for i in range(n)], 1)

    cfg = TwinConfig(n_members=20, obs_sd=2.0, inflation=1.0, param_jitter=0.01,
                     state_update="insert", seed=seed, record=record)
    return DigitalTwin(prop, pod, np.zeros(3), np.full(3, 0.3), cfg), snaps


def _run(seed):
    twin, snaps = _toy_twin(seed)
    twin.initialize(snaps[0], 0)
    for k in range(1, 5):
        twin.advance_to(k)
        twin.assimilate(snaps[0] * 1.05**k)
    return twin.phis(), twin.forecast_fields(3)


def test_twin_is_reproducible_for_a_fixed_seed():
    a, fa = _run(3)
    b, fb = _run(3)
    c, _ = _run(4)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(fa, fb)
    assert not np.allclose(a, c)


def test_analysis_shrinks_spread_and_keeps_covariance_positive_definite():
    rng = np.random.default_rng(1)
    n, d = 200, 3
    z = rng.normal(0, 1, (n, d)) @ np.array([[1, 0.5, 0], [0, 1, 0.3], [0, 0, 1]])
    y_pred = z[:, :2] + rng.normal(0, 0.1, (n, 2))
    za = analysis(z, y_pred, np.array([0.3, -0.2]), 0.5, rng)
    cf, ca = np.cov(z.T), np.cov(za.T)
    assert np.all(np.diag(ca)[:2] < np.diag(cf)[:2])
    assert np.linalg.eigvalsh(ca).min() > 0


def test_nis_is_near_one_for_a_consistent_linear_gaussian_filter():
    # Truth drawn from the same model the filter assumes: innovations are consistent.
    rng = np.random.default_rng(2)
    n, q, sd = 400, 4, 1.0
    nis = []
    for _ in range(200):
        z = rng.normal(0, 1, (n, q))
        truth = rng.normal(0, 1, q)
        y = truth + rng.normal(0, sd, q)
        d = (y - z.mean(0)) / sd
        s = (z - z.mean(0)) / (np.sqrt(n - 1) * sd)
        cov = np.eye(q) + s.T @ s
        nis.append(d @ np.linalg.solve(cov, d) / q)
    assert np.mean(nis) == pytest.approx(1.0, abs=0.12)


def test_twin_diagnostics_are_recorded_per_analysis():
    twin, snaps = _toy_twin(0, record=True)
    twin.initialize(snaps[0], 0)
    for k in range(1, 4):
        twin.advance_to(k)
        twin.assimilate(snaps[0] * 1.05**k)
    assert [x["time"] for x in twin.diagnostics] == [1, 2, 3]
    assert all(x["phi_cov_psd"] and np.isfinite(x["nis"]) for x in twin.diagnostics)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summary_weights_experiments_equally(tmp_path):
    # Experiment 1 has five origins, experiment 2 one: its single origin must weigh as much
    # as all five of experiment 1, and seeds are averaged within an experiment first.
    eta = _load_script("evaluate_track_a")
    def fold(k, rmses, method="m"):
        return {"experiment": k, "geometry": "circular", "methods": {method: {"origins": {
            str(i): {"rmse": [r], "mae": [r], "rel_l2": [0.1], "front_um": [1.0]}
            for i, r in enumerate(rmses)}}}}
    (tmp_path / "fold_1.json").write_text(json.dumps(fold(1, [10, 10, 10, 10, 10])))
    rec2 = fold(2, [30])
    rec2["methods"]["m@1"] = rec2["methods"].pop("m")
    rec2["methods"]["m@2"] = {"origins": {"0": {"rmse": [50], "mae": [50], "rel_l2": [0.1],
                                                "front_um": [1.0]}}}
    (tmp_path / "fold_2.json").write_text(json.dumps(rec2))
    eta.summarize(tmp_path, ["m"], [])
    per_fold = __import__("pandas").read_csv(tmp_path / "per_fold.csv")
    assert per_fold.set_index("experiment")["rmse"].to_dict() == {1: 10.0, 2: 40.0}
    assert per_fold["rmse"].mean() == 25.0
