import numpy as np

from digital_twin.data import spheroids as sp
from digital_twin.spheroid_twin import anchored_forecast, curve, fit_curve, ramp, run_replay


def _textured_disc(radius, n=256, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    img = np.full((n, n), 180.0) + rng.normal(0, 1.0, (n, n))
    inside = np.hypot(xx - n / 2, yy - n / 2) < radius
    img[inside] = 120 + rng.normal(0, 25.0, inside.sum())  # cells: dark and textured
    return np.clip(img, 0, 255).astype(np.uint8)


def test_effective_radius_of_textured_disc():
    # the texture window widens the mask by about half its width (7 px window)
    r = sp.effective_radius(np.stack([_textured_disc(40), _textured_disc(60)]))
    assert np.all(r - np.array([40, 60]) > 0) and np.all(r - np.array([40, 60]) < 6)


def test_border_artefact_is_ignored():
    img = _textured_disc(40)
    img[:30] = (np.random.default_rng(1).normal(128, 30, (30, img.shape[1]))).clip(0, 255)
    mask = sp.occupied_mask(img)
    # the textured band is not selected; it still biases the background estimate
    # nearby, so the disc reads larger (≈ 50 px here) than without it
    assert not mask[0].any()
    assert 40 < np.sqrt(mask.sum() / np.pi) < 55


def test_quality_check_flags_collapse():
    assert sp.quality_check(np.array([50.0, 55, 60, 62]))[0]
    ok, why = sp.quality_check(np.array([50.0, 55, 20, 22]))
    assert not ok and "frame 2" in why


def test_ramp_limits_and_curve_fit_recovery():
    assert np.isclose(ramp(-50.0, 0.0), 0.0) and np.isclose(ramp(50.0, 0.0), 50.0)
    t = np.arange(26.0)
    truth = np.array([np.log(4.0), 3.0])
    r = curve(80.0, truth, t)[0] + np.random.default_rng(0).normal(0, 0.5, t.size)
    est = fit_curve(r, t)
    assert abs(est[0] - truth[0]) < 0.05 and abs(est[1] - truth[1]) < 0.5


def test_twin_beats_wrong_prior_and_learns_speed():
    t = np.arange(26.0)
    truth = np.array([np.log(4.0), 3.0])
    r = curve(80.0, truth, t)[0] + np.random.default_rng(2).normal(0, 0.5, t.size)
    out = run_replay(r, t, [12], prior_mean=np.array([np.log(1.5), 1.0]),
                     prior_sd=np.array([0.7, 1.5]), obs_sd=0.5, n_members=300)
    err = out["origins"][12]
    assert np.mean(err["twin"]) < np.mean(err["offline"])
    assert abs(np.exp(out["params"][-1]["mean"][0]) - 4.0) < 0.4


def test_decelerating_model_fit_and_anchoring():
    t = np.arange(26.0)
    truth = np.array([np.log(8.0), np.log(6.0)])
    r = curve(80.0, truth, t, "decelerating")[0]
    assert np.isclose(r[-1] - 80.0, 8.0 * 6.0 * (1 - np.exp(-25 / 6.0)))
    est = fit_curve(r + np.random.default_rng(3).normal(0, 0.3, t.size), t, "decelerating")
    assert np.allclose(est, truth, atol=0.1)
    f = anchored_forecast(r[10], t[10], truth, t[11:], "decelerating")[0]
    np.testing.assert_allclose(f, r[11:], atol=1e-9)


def test_extent_radius_survives_dispersal():
    rng = np.random.default_rng(4)
    n = 256
    img = np.full((n, n), 180.0) + rng.normal(0, 1.0, (n, n))
    yy, xx = np.mgrid[:n, :n]
    core = np.hypot(xx - 128, yy - 128) < 20
    img[core] = 120 + rng.normal(0, 25, core.sum())
    frame0 = img.copy()
    ang, rad = rng.uniform(0, 2 * np.pi, 40), rng.uniform(50, 110, 40)
    for cy, cx in zip(128 + rad * np.sin(ang), 128 + rad * np.cos(ang), strict=True):
        blob = np.hypot(xx - cx, yy - cy) < 4  # scattered single cells
        img[blob] = 120 + rng.normal(0, 25, blob.sum())
    frames = np.stack([frame0, img]).clip(0, 255).astype(np.uint8)
    eff = sp.effective_radius(frames)
    ext = sp.extent_radius(frames)
    assert ext[1] > 2 * ext[0]          # extent grows with dispersal
    assert eff[1] < 1.3 * eff[0]        # connected area barely changes


def test_diffusive_model_limits_and_fit():
    t = np.arange(26.0)
    truth = np.array([np.log(300.0), np.log(60.0)])  # D px^2/h, a px
    g = curve(0.0, truth, t, "diffusive")[0]
    assert g[0] == 0.0 and np.all(np.diff(np.diff(g)) < 0)  # decelerating
    np.testing.assert_allclose(g[-1], np.sqrt(60.0**2 + 4 * 300 * 25) - 60.0)
    est = fit_curve(80.0 + g + np.random.default_rng(5).normal(0, 0.2, t.size), t, "diffusive")
    assert np.allclose(est, truth, atol=0.1)


def test_spheroid_replay_exposes_origin_safe_forecast_curves_for_dashboard():
    t = np.arange(26.0)
    truth_phi = np.array([np.log(4.0), 3.0])
    radius = curve(80.0, truth_phi, t)[0]
    prior = np.array([np.log(3.0), 4.0])
    out = run_replay(
        radius, t, [6, 12], prior_mean=prior,
        prior_sd=np.array([0.4, 1.0]), obs_sd=0.5, n_members=100, seed=3,
    )
    item = out["origins"][6]
    assert item["history_hours"][-1] == 6.0
    assert item["future_hours"][0] == 7.0
    assert len(item["truth_px"]) == 19
    assert set(item["forecast_px"]) == {"persistence", "linear", "offline", "twin"}
    assert len(item["forecast_px"]["twin"]) == len(item["truth_px"])
    assert len(item["twin_lower90_px"]) == len(item["truth_px"])
    assert len(item["twin_upper90_px"]) == len(item["truth_px"])


def test_spheroid_replay_is_invariant_to_absolute_time_offset():
    t = np.arange(20.0)
    phi = np.array([np.log(3.0), 2.0])
    r = curve(70.0, phi, t)[0]
    prior = np.array([np.log(2.0), 1.0])
    kwargs = dict(origins=[8, 12], prior_mean=prior, prior_sd=np.array([0.3, 0.8]),
                  obs_sd=0.2, n_members=80, seed=7)
    a = run_replay(r, t, **kwargs)
    b = run_replay(r, t + 100.0, **kwargs)
    np.testing.assert_allclose(a["origins"][8]["twin"], b["origins"][8]["twin"])
    np.testing.assert_allclose(a["origins"][12]["offline"], b["origins"][12]["offline"])


def test_front_replay_rejects_bad_data_and_origins():
    import pytest

    t = np.arange(8.0)
    r = 30 + 2 * t
    prior = np.array([np.log(2.0), 1.0])
    sd = np.array([0.2, 0.5])
    with pytest.raises(IndexError):
        run_replay(r, t, [-1], prior, sd, 0.5)
    with pytest.raises(TypeError):
        run_replay(r, t, [2.5], prior, sd, 0.5)
    with pytest.raises(ValueError):
        run_replay(np.zeros_like(r), t, [2], prior, sd, 0.5)
    with pytest.raises(ValueError):
        run_replay(r, t, [2], prior, sd, 0.0)


def test_spheroid_image_observables_validate_inputs():
    import pytest

    with pytest.raises(ValueError):
        sp.textured(np.ones((8, 8), dtype=np.uint8))
    with pytest.raises(ValueError):
        sp.textured(_textured_disc(25), window=4)
    with pytest.raises(ValueError):
        sp.extent_radius(np.stack([_textured_disc(30)]), q=0.0)
    with pytest.raises(ValueError):
        sp.extent_radius(np.stack([_textured_disc(30)]), margin=200)
    with pytest.raises(ValueError):
        sp.quality_check(np.array([0.0, 1.0]))
