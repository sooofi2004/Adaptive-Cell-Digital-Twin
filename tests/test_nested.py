"""Data flow of the nested, cross-fitted correction (synthetic; no raw data needed)."""

import numpy as np
import pytest

from digital_twin.data import mdck
from digital_twin.nested import OfflineForecaster, nested_fold


def _exps(n=6, side=8, frames=14):
    g = mdck.cell_centres_um(side, side * 87.6)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    out = {}
    for k in range(1, n + 1):
        geom = "circular" if k % 2 else "triangular"
        t = np.arange(frames)[:, None, None]
        d = 1000.0 + 50.0 * t + 10.0 * k + 0.01 * xx + np.random.default_rng(k).normal(
            0, 5, (frames, side, side))
        out[k] = mdck.MDCKExperiment(k, geom, d, g, g.copy(), np.arange(frames) / 3.0)
    return out


class Recorder:
    """Forecasts persistence plus a geometry-dependent bias; records every call."""

    name = "recorder"

    def __init__(self, exps):
        self.exps, self.calls = exps, []

    def run(self, k, exclude, origins):
        assert k in exclude
        self.calls.append((k, frozenset(exclude)))
        d = self.exps[k].density
        bias = -40.0 if self.exps[k].geometry == "circular" else 0.0
        return {o: np.repeat(d[o][None], d.shape[0] - 1 - o, 0) + bias for o in origins}


KW = dict(train_origins=(0, 4, 8), lams=(1e-3, 1.0), strategies=("pooled", "geometry"),
          dt=1 / 3, dx=87.6, pix=16, seed=0, front_threshold=1100.0)


def test_every_forecast_excludes_its_experiment_and_all_held_out():
    exps = _exps()
    fc = Recorder(exps)
    nested_fold(fc, exps, 1, {1}, [2, 6], **KW)
    T = [2, 3, 4, 5, 6]
    for k, ex in fc.calls:
        assert 1 in ex and k in ex  # outer test experiment never informs any forecast
        if k == 1:
            assert ex == {1}  # outer test forecast: training-side quantities from T only
    val = {(k, ex) for k, ex in fc.calls if ex == {1, k} and k != 1}
    assert {k for k, _ in val} <= set(T)
    for v in T:  # inner validation forecast of v excludes v; blocks exclude v and themselves
        assert (v, frozenset({1, v})) in fc.calls
        for j in set(T) - {v}:
            assert (j, frozenset({1, v, j})) in fc.calls


def test_operator_style_held_set_is_withheld_everywhere():
    exps = _exps()
    fc = Recorder(exps)
    nested_fold(fc, exps, 2, {2, 5}, [2, 6], **KW)
    assert all({2, 5} <= ex for _, ex in fc.calls)
    assert not any(k == 5 for k, _ in fc.calls)  # the other held-out experiment is never used
    with pytest.raises(ValueError):
        nested_fold(fc, exps, 3, {2, 5}, [2, 6], **KW)


def test_systematic_bias_is_corrected_and_none_is_raw():
    exps = _exps()
    r = nested_fold(Recorder(exps), exps, 1, {1}, [2, 6], **KW)
    assert r["selected"] != "none"
    prim = {m: np.mean([np.mean(v["rmse"]) for v in sc.values()]) for m, sc in r["scores"].items()}
    assert prim["selected"] < prim["none"]
    raw = Recorder(exps).run(1, {1}, [2])[2]
    truth = exps[1].density[3:]
    assert r["scores"]["none"][2]["rmse"][0] == pytest.approx(
        np.sqrt(np.mean((raw[0] - truth[0]) ** 2)))


def test_offline_forecaster_refuses_its_own_experiment_in_the_prior():
    with pytest.raises(ValueError):
        OfflineForecaster(None, {}, {}).run(1, {2}, [0])


def test_extra_seed_blocks_match_single_seed_generation(tmp_path):
    from digital_twin.nested import residual_block

    exps = _exps()
    kw = dict(dt=1 / 3, dx=87.6, pix=16)
    alone = residual_block(Recorder(exps), exps, 3, {1, 3}, (0, 4), seed=2, **kw)
    together = residual_block(Recorder(exps), exps, 3, {1, 3}, (0, 4), seed=0,
                              cache_dir=tmp_path, extra_seeds=(1, 2), **kw)
    cached = residual_block(Recorder(exps), exps, 3, {1, 3}, (0, 4), seed=2,
                            cache_dir=tmp_path, **kw)
    np.testing.assert_array_equal(alone[0], cached[0])
    np.testing.assert_array_equal(alone[1], cached[1])
    assert len(list(tmp_path.glob("*.npz"))) == 3 and together[0].shape == alone[0].shape


def test_forecast_cache_and_feature_subset(tmp_path):
    exps = _exps()
    base = nested_fold(Recorder(exps), exps, 1, {1}, [2, 6], **KW)
    fc = Recorder(exps)
    cached = nested_fold(fc, exps, 1, {1}, [2, 6], cache_dir=tmp_path, **KW)
    n_calls = len(fc.calls)
    again = nested_fold(fc, exps, 1, {1}, [2, 6], cache_dir=tmp_path, return_models=True, **KW)
    assert len(fc.calls) == n_calls  # everything came from the cache
    for a in (cached, again):
        for m in base["scores"]:
            for o in base["scores"][m]:
                for metric, v in base["scores"][m][o].items():
                    np.testing.assert_array_equal(a["scores"][m][o][metric], v)  # NaN-aware
    sub = nested_fold(Recorder(exps), exps, 1, {1}, [2, 6], feature_idx=[0, 1],
                      return_models=True, **KW)
    assert len(sub["models"]["pooled"]["coef"]) == 2
    assert len(again["models"]["pooled"]["coef"]) == 7
