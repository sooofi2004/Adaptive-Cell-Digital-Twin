"""Tests for Phase 11/12 Cancer Spheroid Invasion Digital Twin (CSIDT)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from digital_twin.data import spheroids as sp
from digital_twin.spheroid_parameters import SpheroidSummaryRecord, fit_condition_response
from digital_twin.spheroid_twin import (
    CancerSpheroidTwin,
    calibrate_spheroid_uncertainty,
    compute_t10_h,
    counterfactual_compare,
    fit_hybrid_phenotype,
    fit_onset_model,
    hybrid_regime_rho,
    onset_decelerating_rho,
    onset_linear_rho,
)

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_frames(
    radii: np.ndarray,
    *,
    disintegrate_after: int | None = None,
    seg_failure_f0: bool = False,
    focus_drop_frame: int | None = None,
    edge_clip_after: int | None = None,
) -> np.ndarray:
    ny, nx = 160, 160
    yy, xx = np.mgrid[:ny, :nx]
    cy, cx = ny / 2.0, nx / 2.0
    dist = np.hypot(yy - cy, xx - cx)
    rng = np.random.default_rng(11)
    out = np.clip(rng.normal(180, 2, size=(radii.size, ny, nx)), 0, 255).astype(np.uint8)
    for i, rad in enumerate(radii):
        if disintegrate_after is not None and i >= disintegrate_after:
            core = dist <= max(5.0, 0.35 * rad)
            c_off = 1.2 * rad
            blobs = (
                (np.hypot(yy - (cy - c_off), xx - cx) <= 5.0)
                | (np.hypot(yy - (cy + c_off), xx - cx) <= 5.0)
                | (np.hypot(yy - cy, xx - (cx - c_off)) <= 5.0)
                | (np.hypot(yy - cy, xx - (cx + c_off)) <= 5.0)
            )
            mask = core | blobs
        elif seg_failure_f0 and i == 0:
            mask = dist <= 2.1 * radii[0]
            out[i] = np.clip(out[i].astype(int) + 40, 0, 255).astype(np.uint8)
        elif edge_clip_after is not None and i >= edge_clip_after:
            mask = (dist <= min(rad, 50.0)) | (yy < 10)
        else:
            mask = dist <= rad
        tex = rng.integers(40, 220, size=(ny, nx), dtype=np.uint8)
        out[i, mask] = tex[mask]
        if focus_drop_frame is not None and i == focus_drop_frame:
            out[i] = np.full((ny, nx), 180, dtype=np.uint8)
    return out


def test_extract_frame_observations_and_qc_categories():
    t = np.arange(8, dtype=float)
    radii = 20.0 + 2.0 * t

    obs, qc_dis = sp.extract_frame_observations(
        _synthetic_frames(radii, disintegrate_after=5), t, margin=6
    )
    assert len(obs) == 8
    assert all(o.sigma_core_px >= 0.5 for o in obs)
    assert all(np.isfinite(o.dispersion_gap) for o in obs)
    assert qc_dis.category == "possible_biological_disintegration"
    assert qc_dis.usable_for_twin is True

    _, qc_f0 = sp.extract_frame_observations(
        _synthetic_frames(radii, seg_failure_f0=True), t, margin=6
    )
    assert qc_f0.category == "segmentation_failure"
    assert qc_f0.usable_for_twin is False

    _, qc_foc = sp.extract_frame_observations(
        _synthetic_frames(radii, focus_drop_frame=4), t, margin=6
    )
    assert qc_foc.category == "focus_or_illumination_failure"
    assert qc_foc.usable_for_twin is False

    _, qc_clip = sp.extract_frame_observations(
        _synthetic_frames(radii, edge_clip_after=2), t, margin=6
    )
    assert qc_clip.category == "out_of_field_or_edge_clipping"
    assert qc_clip.usable_for_twin is True


def test_classify_series_qc_separates_frame0_spike_from_disintegration():
    # MMP inhibitor S1/S3 pattern: frame-0 spike -> sharp drop at frame 1 -> steady recovery
    rc_f0 = np.array([152.0, 82.0, 86.0, 92.0, 105.0, 120.0, 139.0])
    re_f0 = np.array([259.0, 306.0, 307.0, 308.0, 310.0, 312.0, 315.0])
    qc_f0 = sp.classify_series_qc(rc_f0, re_f0)
    assert qc_f0.category == "segmentation_failure"
    assert qc_f0.usable_for_twin is False

    # TGF-beta S2-S5 pattern: growth then late collapse with retained extent
    rc_dis = np.array([90.0, 110.0, 130.0, 145.0, 75.0, 25.0, 15.0])
    re_dis = np.array([90.0, 112.0, 135.0, 150.0, 155.0, 160.0, 165.0])
    qc_dis = sp.classify_series_qc(rc_dis, re_dis)
    assert qc_dis.category == "possible_biological_disintegration"
    assert qc_dis.usable_for_twin is True


def test_onset_and_hybrid_phenotype_recovery_and_identifiability():
    t = np.arange(26, dtype=float)
    rho = onset_linear_rho(t, np.log(0.03), 3.0)
    fit = fit_onset_model(t, rho, np.full_like(t, 0.01), horizon_h=25.0)
    assert fit.selected_model == "onset_linear"
    assert abs(np.exp(fit.log_v0) - 0.03) < 0.005
    assert not fit.t10_censored
    assert fit.t10_h is not None and abs(fit.t10_h - (3.0 + 0.1 / 0.03)) < 0.6

    t10_c, cens, _ = compute_t10_h(np.log(0.001), 10.0, horizon_h=25.0)
    assert t10_c is None and cens is True

    # Decelerating recovery
    rho_dec = onset_decelerating_rho(t, np.log(0.09), 2.0, np.log(7.0))
    fit_dec = fit_onset_model(t, rho_dec, np.full_like(t, 0.005), horizon_h=25.0)
    assert fit_dec.selected_model == "onset_decelerating"
    assert fit_dec.tau_identifiable is True

    # Short 5-frame prefix with training tau prior flags prior_supported_tau, not data-id
    fit_short = fit_onset_model(
        t[:5],
        rho_dec[:5],
        np.full(5, 0.02),
        tau_prior_mean=np.log(7.0),
        tau_prior_sd=0.5,
        prefer_decel_prior=True,
    )
    assert fit_short.selected_model == "onset_decelerating"
    assert fit_short.prior_supported_tau is True
    assert fit_short.tau_identifiable is False

    # Hybrid disintegration recovery
    rho_hyb = hybrid_regime_rho(
        t,
        np.log(0.08),
        2.0,
        np.log(8.0),
        t_disintegrate_h=12.0,
        log_k_dis=np.log(0.35),
        rho_floor=0.25,
    )
    hyb_fit = fit_hybrid_phenotype(t, rho_hyb, np.full_like(t, 0.01), horizon_h=25.0)
    assert hyb_fit.regime == "disintegrating"
    assert hyb_fit.dis_identifiable is True
    assert hyb_fit.rho_floor is not None and abs(hyb_fit.rho_floor - 0.25) < 0.05

    # A single noisy low frame is insufficient evidence for a disintegration regime.
    rho_single_dip = np.concatenate(
        [1.0 + 0.025 * np.arange(10), [1.02, 1.18, 1.17, 1.16, 1.15, 1.14]]
    )
    single_dip_fit = fit_hybrid_phenotype(
        np.arange(rho_single_dip.size, dtype=float),
        rho_single_dip,
        np.full_like(rho_single_dip, 0.01),
    )
    assert single_dip_fit.regime != "disintegrating"

    # A true abrupt collapse that remains low is a transition, even if the
    # contraction speed itself cannot be identified from a plateau.
    rho_persistent_step = np.concatenate(
        [1.0 + 0.025 * np.arange(10), np.full(6, 1.02)]
    )
    persistent_step_fit = fit_hybrid_phenotype(
        np.arange(rho_persistent_step.size, dtype=float),
        rho_persistent_step,
        np.full_like(rho_persistent_step, 0.01),
    )
    assert persistent_step_fit.regime == "disintegrating"
    assert persistent_step_fit.dis_identifiable is False

    # Flat / zero-invasion series must be marked v0_identifiable=False
    rho_flat = np.ones_like(t) + np.random.default_rng(0).normal(0, 0.002, t.size)
    fit_flat = fit_onset_model(t, rho_flat, np.full_like(t, 0.02), horizon_h=25.0)
    assert fit_flat.v0_identifiable is False


def test_condition_response_stratum_isolation_and_batch_confounding():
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


def test_cancer_spheroid_twin_no_future_leakage_and_calibration():
    t = np.arange(18, dtype=float)
    rc_a = 80.0 * onset_decelerating_rho(t, np.log(0.07), 2.0, np.log(8.0))
    re_a = 95.0 * onset_linear_rho(t, np.log(0.04), 1.5)
    rc_b, re_b = rc_a.copy(), re_a.copy()
    rc_b[9:] *= 2.5
    re_b[9:] *= 0.4

    tw_a = CancerSpheroidTwin(t, rc_a, re_a, seed=4)
    tw_b = CancerSpheroidTwin(t, rc_b, re_b, seed=4)
    rec_a = tw_a.step(8)
    rec_b = tw_b.step(8)
    for key in (
        "regime",
        "selected_model",
        "log_v0",
        "t0_h",
        "log_tau_dec",
        "t10_h",
        "t10_censored",
        "v0_identifiable",
        "tau_identifiable",
        "param_sd",
        "rho_core_mean",
        "rho_core_lo90",
        "rho_core_hi90",
        "raw_rho_core_lo90",
        "raw_rho_core_hi90",
        "rho_extent_mean",
        "dispersion_gap_pred",
    ):
        assert rec_a[key] == rec_b[key]

    tw_a.step(10)
    assert len(tw_a.feedback_scores) == 1
    assert tw_a.feedback_scores[0]["from_origin"] == 8
    assert tw_a.feedback_scores[0]["scored_at_frame"] == 10

    # Inner calibration with 3 synthetic spheroids flags insufficient sample size (<10)
    items = [
        {"t_h": t, "r_core_px": rc_a * (1.0 + 0.02 * i), "r_extent_px": re_a} for i in range(3)
    ]
    cal = calibrate_spheroid_uncertainty(
        items, [4, 8], prior_mean=np.array([-2.6, 2.0]), prior_sd=np.array([0.5, 2.0])
    )
    assert cal["n_calibration_spheroids"] == 3
    assert cal["sufficient_for_90_conformal"] is False
    assert cal["conformal_scale"] == 1.0
    assert cal["calibration_status"] == (
        "cross_fitted_discrepancy_only_insufficient_spheroids"
    )
    assert cal["priors_cross_fitted"] is False
    assert cal["discrepancy_scores_cross_fitted"] is True


def test_reconciled_phase11_and_phase12_report_consistency():
    for phase in ("phase11", "phase12"):
        real_path = ROOT / f"reports/experiments/{phase}/real_evaluation.json"
        csv_path = ROOT / f"reports/experiments/{phase}/real_evaluation_rows.csv"
        md_path = ROOT / (
            "reports/PHASE11_CANCER_SPHEROID_TWIN.md"
            if phase == "phase11"
            else "reports/PHASE12_CANCER_SPHEROID_TWIN.md"
        )
        assert real_path.is_file() and csv_path.is_file() and md_path.is_file()

        real = json.loads(real_path.read_text())
        assert real["total_series_audited"] == 17
        assert real["n_spheroids_usable"] == 15
        assert real["n_spheroids_excluded"] == 2
        assert real["usable_by_condition"] == {"control": 5, "mmp_inhibitor": 5, "tgf_beta": 5}
        assert real["excluded_by_condition"] == {"mmp_inhibitor": 2}
        assert real["qc_counts_by_category"]["segmentation_failure"] == 2
        assert real["qc_counts_by_category"]["possible_biological_disintegration"] == 4
        assert real["spheroid_qc"]["mmp_inhibitor/S1"]["category"] == "segmentation_failure"
        assert real["spheroid_qc"]["mmp_inhibitor/S3"]["category"] == "segmentation_failure"

        with csv_path.open() as f:
            rows = list(csv.DictReader(f))
        distinct_spheroids = {(r["condition"], r["spheroid"]) for r in rows}
        assert len(distinct_spheroids) == 15

        md_text = md_path.read_text()
        assert f"`{real['n_spheroids_usable']}` usable" in md_text
        assert f"`{real['n_spheroids_excluded']}` excluded" in md_text
        assert real["promotion_decision"]["strongest_existing_baseline"] in md_text


def test_track_b_lab_renders_headless_when_mv3_present():
    st = pytest.importorskip("streamlit")
    _ = st
    mv3_root = ROOT / "data/raw/a549_mv3/MV3_collagen_2.4"
    if not mv3_root.exists():
        pytest.skip("MV3 raw data not present")

    from streamlit.testing.v1 import AppTest

    code = (
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
        "from app.track_b_lab import render_track_b_lab\nrender_track_b_lab()\n"
    )
    at = AppTest.from_string(code, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.key == "track_b_run").click()
    at.run(timeout=120)
    assert not at.exception, at.exception
    assert any("Front-radius forecast" in item.value for item in at.subheader)
    assert any(b.key == "track_b_csidt_export" for b in at.download_button)

    next(b for b in at.button if b.key == "track_b_adaptive_run").click()
    at.run(timeout=120)
    assert not at.exception, at.exception
    assert any(
        "Data-adaptive decelerating parameter twin" in item.value
        for item in at.subheader
    )
    assert any(b.key == "track_b_adaptive_export" for b in at.download_button)

    next(b for b in at.button if b.key == "track_b_functional_run").click()
    at.run(timeout=120)
    assert not at.exception, at.exception
    assert any(
        "Condition-aware functional trajectory Twin" in item.value
        for item in at.subheader
    )
    assert any(b.key == "track_b_functional_export" for b in at.download_button)


def test_cross_fitted_calibration_uses_distinct_leave_one_spheroid_out_priors(monkeypatch):
    import digital_twin.spheroid_twin as twin_module

    original = twin_module.CancerSpheroidTwin
    observed_priors = []

    class RecordingTwin(original):
        def __init__(self, *args, **kwargs):
            observed_priors.append(tuple(np.asarray(kwargs["prior_mean"], dtype=float)))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(twin_module, "CancerSpheroidTwin", RecordingTwin)
    t = np.arange(14, dtype=float)
    rho = onset_linear_rho(t, np.log(0.04), 2.0)
    items = [
        {
            "condition": "control",
            "spheroid": f"S{i}",
            "t_h": t,
            "r_core_px": 80.0 * rho * (1.0 + 0.01 * i),
            "r_extent_px": 95.0 * rho,
        }
        for i in range(3)
    ]
    priors = {
        f"control/S{i}": {
            "prior_mean": np.array([-3.0 + 0.2 * i, 2.0]),
            "prior_sd": np.array([1.5, 6.0]),
            "tau_prior_mean": None,
            "tau_prior_sd": 1.5,
            "prefer_decel_prior": False,
            "dis_prior": None,
        }
        for i in range(3)
    }
    result = twin_module.calibrate_spheroid_uncertainty(
        items,
        [4, 8],
        prior_mean=np.array([-3.5, 3.0]),
        prior_sd=np.array([1.5, 6.0]),
        prior_by_spheroid=priors,
    )

    assert result["priors_cross_fitted"] is True
    assert len(observed_priors) == 2 * len(items)
    for expected in [tuple(priors[f"control/S{i}"]["prior_mean"]) for i in range(3)]:
        assert observed_priors.count(expected) == 2


def test_spheroid_block_conformal_scale_uses_finite_sample_order_statistic():
    from digital_twin.spheroid_twin import _spheroid_block_conformal_scale

    scale_small, sufficient_small, rank_small = _spheroid_block_conformal_scale(
        [1.0, 2.0, 3.0, 4.0]
    )
    assert scale_small == 1.0
    assert sufficient_small is False
    assert rank_small is None

    scores = np.arange(1.0, 11.0)
    scale, sufficient, rank = _spheroid_block_conformal_scale(scores)
    assert sufficient is True
    assert rank == 10
    assert scale == 10.0


def test_cross_fitted_calibration_rejects_missing_spheroid_prior():
    t = np.arange(8, dtype=float)
    rho = onset_linear_rho(t, np.log(0.04), 1.0)
    item = {
        "condition": "control",
        "spheroid": "S1",
        "t_h": t,
        "r_core_px": 80.0 * rho,
        "r_extent_px": 95.0 * rho,
    }
    with pytest.raises(ValueError, match="missing"):
        calibrate_spheroid_uncertainty(
            [item],
            [3],
            prior_mean=np.array([-3.5, 3.0]),
            prior_sd=np.array([1.5, 6.0]),
            prior_by_spheroid={},
        )
