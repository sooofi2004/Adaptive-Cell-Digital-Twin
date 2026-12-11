import numpy as np

from digital_twin.data import spheroids as sp
from digital_twin.spheroid_twin import curve, fit_curve, ramp, run_replay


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
