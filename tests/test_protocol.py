"""Data-flow tests for the Track A evaluation protocol (no raw data needed)."""

from types import SimpleNamespace

import numpy as np
import pytest

from digital_twin import config
from digital_twin.data import mdck
from digital_twin.metrics import noise_sd_estimate


def _exps(n=8, side=6, frames=5):
    g = mdck.cell_centres_um(side, 1.0)
    out = {}
    for k in range(1, n + 1):
        rng = np.random.default_rng(k)
        d = 10.0 * k + rng.random((frames, side, side))  # each experiment has its own level
        out[k] = mdck.MDCKExperiment(k, "circular", d, g, g.copy(), np.arange(frames, dtype=float))
    return out


@pytest.fixture
def fake_fit(monkeypatch):
    # Encode the experiment index in its "fit" so the prior reveals who contributed.
    monkeypatch.setattr(config, "fit_experiment",
                        lambda sim, e, cfg: SimpleNamespace(phi=np.full(3, float(e.index))))


CFG = {"twin": {"pod_rank": 2}}


def test_fd_fold_excludes_only_the_held_out_experiment():
    assert config.excluded_experiments(3, "fd") == {3}


def test_operator_fold_excludes_every_operator_test_experiment():
    assert config.excluded_experiments(2, "operator", [2, 7]) == {2, 7}
    assert config.excluded_experiments(7, "operator", [2, 7]) == {2, 7}
    with pytest.raises(ValueError):
        config.excluded_experiments(3, "operator", [2, 7])


def test_fold_setup_uses_no_excluded_experiment(fake_fit):
    exps = _exps()
    fs = config.fold_setup(exps, None, CFG, {2, 7})
    assert set(fs.train_ids) == {1, 3, 4, 5, 6, 8}
    assert set(fs.phis[:, 0]) == {1.0, 3.0, 4.0, 5.0, 6.0, 8.0}  # prior
    kept = [exps[k].density for k in fs.train_ids]
    np.testing.assert_allclose(fs.pod.mean, np.concatenate(kept).reshape(-1, 36).mean(0))  # POD
    assert fs.obs_sd == pytest.approx(np.mean([noise_sd_estimate(d) for d in kept]))  # noise


def test_operator_twin_fold_matches_operator_training_split(fake_fit):
    # Regression for the pre-v2 path, which withheld only the forecast experiment, so the
    # other operator test experiment entered the POD basis and the noise estimate.
    exps = _exps()
    for k in (2, 7):
        fs = config.fold_setup(exps, None, CFG, config.excluded_experiments(k, "operator",
                                                                            [2, 7]))
        assert not {2, 7} & set(fs.train_ids)


def test_fold_setup_refuses_empty_training_set(fake_fit):
    with pytest.raises(ValueError):
        config.fold_setup(_exps(2), None, CFG, {1, 2})
