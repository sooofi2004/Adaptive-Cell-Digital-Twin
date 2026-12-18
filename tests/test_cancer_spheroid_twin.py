"""Tests for Phase 11 Cancer Spheroid Invasion Digital Twin (CSIDT)."""

from __future__ import annotations

import numpy as np
import pytest

from digital_twin.data import spheroids as sp
from digital_twin.spheroid_parameters import SpheroidSummaryRecord, fit_condition_response
from digital_twin.spheroid_twin import (
    CancerSpheroidTwin,
    compute_t10_h,
    counterfactual_compare,
    fit_onset_model,
    onset_decelerating_rho,
    onset_linear_rho,
)


def _synthetic_frames(radii: np.ndarray, *, disintegrate_after: int | None = None) -> np.ndarray:
    ny, nx = 160, 160
    yy, xx = np.mgrid[:ny, :nx]
    dist = np.hypot(yy - ny / 2.0, xx - nx / 2.0)
    rng = np.random.default_rng(11)
    out = np.clip(rng.normal(180, 2, size=(radii.size, ny, nx)), 0, 255).astype(np.uint8)
    for i, rad in enumerate(radii):
        if disintegrate_after is not None and i >= disintegrate_after:
            core = dist <= max(5.0, 0.35 * rad)
            c_off = 1.2 * rad
            blobs = (
                (np.hypot(yy - (ny / 2.0 - c_off), xx - ny / 2.0) <= 5.0)
                | (np.hypot(yy - (ny / 2.0 + c_off), xx - ny / 2.0) <= 5.0)
                | (np.hypot(yy - ny / 2.0, xx - (nx / 2.0 - c_off)) <= 5.0)
                | (np.hypot(yy - ny / 2.0, xx - (nx / 2.0 + c_off)) <= 5.0)
            )
            mask = core | blobs
        else:
            mask = dist <= rad
        tex = rng.integers(40, 220, size=(ny, nx), dtype=np.uint8)
        out[i, mask] = tex[mask]
    return out


def test_extract_frame_observations_and_qc_disintegration():
    t = np.arange(8, dtype=float)
    radii = 20.0 + 2.0 * t
    frames = _synthetic_frames(radii, disintegrate_after=5)
    obs, qc = sp.extract_frame_observations(frames, t, margin=6)
    assert len(obs) == 8
    assert all(o.sigma_core_px >= 0.5 for o in obs)
    assert all(np.isfinite(o.dispersion_gap) for o in obs)
    assert qc.category == "possible_biological_disintegration"
    assert qc.usable_for_twin is True


def test_classify_series_qc_rejects_frame1_segmentation_failure():
    rc = np.array([100.0, 50.0, 52.0, 54.0, 55.0])
    re = np.array([120.0, 60.0, 62.0, 64.0, 66.0])
    qc = sp.classify_series_qc(rc, re)
    assert qc.category == "segmentation_failure"
    assert qc.usable_for_twin is False


def test_onset_linear_recovery_and_t10_censoring():
    t = np.arange(26, dtype=float)
    rho = onset_linear_rho(t, np.log(0.03), 3.0)
    fit = fit_onset_model(t, rho, np.full_like(t, 0.01), horizon_h=25.0)
    assert fit.selected_model == "onset_linear"
    assert abs(np.exp(fit.log_v0) - 0.03) < 0.005
    assert abs(fit.t0_h - 3.0) < 0.5
    assert not fit.t10_censored
    assert fit.t10_h is not None and abs(fit.t10_h - (3.0 + 0.1 / 0.03)) < 0.6

    t10_c, cens, _ = compute_t10_h(np.log(0.001), 10.0, horizon_h=25.0)
    assert t10_c is None and cens is True


def test_onset_decelerating_recovery_and_unidentifiable_flagging():
    t = np.arange(26, dtype=float)
    rho = onset_decelerating_rho(t, np.log(0.09), 2.0, np.log(7.0))
    fit = fit_onset_model(t, rho, np.full_like(t, 0.005), horizon_h=25.0)
    assert fit.selected_model == "onset_decelerating"
    assert fit.tau_identifiable is True

    # Flat / zero-invasion series must be marked v0_identifiable=False
    rho_flat = np.ones_like(t) + np.random.default_rng(0).normal(0, 0.002, t.size)
    fit_flat = fit_onset_model(t, rho_flat, np.full_like(t, 0.02), horizon_h=25.0)
    assert fit_flat.v0_identifiable is False


def test_condition_response_refuses_cross_stratum_pooling_and_flags_batch_confounding():
    r1 = SpheroidSummaryRecord("S1", "MV3", "collagen", "control", "unknown", -3.5, 2.0, 5.0, False)
    r2 = SpheroidSummaryRecord(
        "S2", "MV3", "collagen", "tgf_beta", "unknown", -3.1, 1.5, 4.0, False
    )
    r_other = SpheroidSummaryRecord(
        "S3", "A549", "collagen", "control", "unknown", -4.0, 4.0, 8.0, False
    )
    with pytest.raises(ValueError):
        fit_condition_response([r1, r_other])
    model = fit_condition_response([r1, r2])
    assert model.batch_confounded is True
    assert model.causal_claim_allowed is False
    cf = counterfactual_compare(model, np.arange(10, dtype=float))
    assert cf["causal_claim_allowed"] is False


def test_cancer_spheroid_twin_no_future_leakage_and_feedback_scoring():
    t = np.arange(16, dtype=float)
    rc_a = 80.0 * onset_linear_rho(t, np.log(0.03), 2.0)
    rc_b = rc_a.copy()
    rc_b[7:] *= 3.0
    re = 95.0 * onset_linear_rho(t, np.log(0.04), 1.5)

    tw_a = CancerSpheroidTwin(t, rc_a, re, seed=4)
    tw_b = CancerSpheroidTwin(t, rc_b, re, seed=4)
    rec_a = tw_a.step(6)
    rec_b = tw_b.step(6)
    np.testing.assert_allclose(rec_a["rho_core_mean"], rec_b["rho_core_mean"])
    assert rec_a["log_v0"] == pytest.approx(rec_b["log_v0"])

    # Advancing to frame 8 scores the forecast made at frame 6
    tw_a.step(8)
    assert len(tw_a.feedback_scores) == 1
    assert tw_a.feedback_scores[0]["from_origin"] == 6
    assert tw_a.feedback_scores[0]["scored_at_frame"] == 8
