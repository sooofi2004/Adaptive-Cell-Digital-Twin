"""Phase 12 evaluation script: synthetic recovery and real-data sequential CSIDT benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from digital_twin.data import spheroids as sp
from digital_twin.spheroid_parameters import SpheroidSummaryRecord, fit_condition_response
from digital_twin.spheroid_twin import (
    CancerSpheroidTwin,
    anchored_forecast,
    calibrate_spheroid_uncertainty,
    compute_t10_h,
    counterfactual_compare,
    curve,
    fit_curve,
    fit_hybrid_phenotype,
    fit_onset_model,
    hybrid_regime_rho,
    onset_decelerating_rho,
    onset_linear_rho,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "configs/cancer_spheroid_twin.yaml"
DEFAULT_OUT = ROOT / "reports/experiments/phase12"


def _synthetic_disc_frames(
    t: np.ndarray,
    r0_px: float,
    rho_traj: np.ndarray,
    *,
    mode: str = "valid",
    event_frame: int | None = None,
) -> np.ndarray:
    """Generate synthetic 160x160 bright-field frames for image QC & uncertainty validation."""
    ny, nx = 160, 160
    yy, xx = np.mgrid[:ny, :nx]
    cy, cx = ny / 2.0, nx / 2.0
    dist = np.hypot(yy - cy, xx - cx)
    rng = np.random.default_rng(17)
    out = np.clip(rng.normal(180.0, 2.0, size=(t.size, ny, nx)), 0, 255).astype(np.uint8)
    for i in range(t.size):
        rad = float(r0_px * rho_traj[i])
        if mode == "disintegration" and event_frame is not None and i >= event_frame:
            core = dist <= max(5.0, 0.35 * rad)
            c_off = 1.2 * rad
            blobs = (
                (np.hypot(yy - (cy - c_off), xx - cx) <= 5.0)
                | (np.hypot(yy - (cy + c_off), xx - cx) <= 5.0)
                | (np.hypot(yy - cy, xx - (cx - c_off)) <= 5.0)
                | (np.hypot(yy - cy, xx - (cx + c_off)) <= 5.0)
            )
            mask = core | blobs
        elif mode == "seg_failure_f0" and i == 0:
            # Frame-0 illumination spike enlarging segmented mask before dropping at frame 1
            mask = dist <= min(2.0 * r0_px, 65.0)
            out[i] = np.clip(out[i].astype(int) + 40, 0, 255).astype(np.uint8)
        elif mode == "edge_clipping" and event_frame is not None and i >= event_frame:
            mask = (dist <= min(rad, 50.0)) | (yy < 10)
        else:
            mask = dist <= min(rad, 60.0)
        tex = rng.integers(40, 220, size=(ny, nx), dtype=np.uint8)
        out[i, mask] = tex[mask]
        if mode == "focus_failure" and event_frame is not None and i == event_frame:
            out[i] = np.full((ny, nx), 180, dtype=np.uint8)
    return out


def run_synthetic_recovery(cfg: dict, out_dir: Path) -> dict:
    """Run all 14 synthetic scenarios across seeds, QC matrix, and full leakage checks."""
    seeds = cfg["protocol"]["seeds"]
    n_frames = cfg["synthetic"]["n_frames"]
    t_full = np.arange(n_frames, dtype=float) * cfg["synthetic"]["dt_h"]
    nl = cfg["synthetic"]["noise_levels_rho"]

    traj_cases = [
        {
            "name": "identifiable_linear",
            "kind": "linear",
            "v0": 0.035,
            "t0": 3.0,
            "tau": None,
            "noise": nl["medium"],
        },
        {
            "name": "identifiable_decelerating",
            "kind": "decel",
            "v0": 0.085,
            "t0": 2.0,
            "tau": 8.0,
            "noise": nl["low"],
        },
        {
            "name": "no_invasion",
            "kind": "linear",
            "v0": 0.001,
            "t0": 15.0,
            "tau": None,
            "noise": nl["low"],
        },
        {
            "name": "late_onset",
            "kind": "linear",
            "v0": 0.045,
            "t0": 21.5,
            "tau": None,
            "noise": nl["low"],
        },
        {
            "name": "irregular_intervals",
            "kind": "irregular",
            "v0": 0.038,
            "t0": 2.5,
            "tau": None,
            "noise": nl["medium"],
        },
        {
            "name": "missing_frames",
            "kind": "missing",
            "v0": 0.040,
            "t0": 2.5,
            "tau": None,
            "noise": nl["medium"],
        },
        {
            "name": "high_noise",
            "kind": "decel",
            "v0": 0.060,
            "t0": 4.0,
            "tau": 10.0,
            "noise": nl["high"],
        },
        {
            "name": "core_disintegration",
            "kind": "disint",
            "v0": 0.080,
            "t0": 2.0,
            "tau": 8.0,
            "td": 12.0,
            "k_dis": 0.35,
            "floor": 0.25,
            "noise": nl["medium"],
        },
        {
            "name": "model_misspecification",
            "kind": "diffusive",
            "D": 280.0,
            "a": 60.0,
            "r0": 85.0,
            "noise": nl["medium"],
        },
        {
            "name": "non_identifiable_parameters",
            "kind": "linear",
            "v0": 0.040,
            "t0": 24.5,
            "tau": None,
            "noise": nl["medium"],
        },
    ]

    records = []
    seq_errors = []
    seq_cov_raw = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        for case in traj_cases:
            if case["kind"] == "irregular":
                t = np.sort(np.unique(np.concatenate([[0.0], np.linspace(0.7, 25.0, 20)])))
            elif case["kind"] == "missing":
                t = np.delete(t_full, [5, 9, 14, 19])
            else:
                t = t_full.copy()

            if case["kind"] == "linear":
                rho_true = onset_linear_rho(t, np.log(case["v0"]), case["t0"])
            elif case["kind"] in ("decel",):
                rho_true = onset_decelerating_rho(
                    t, np.log(case["v0"]), case["t0"], np.log(case["tau"])
                )
            elif case["kind"] in ("irregular", "missing"):
                rho_true = onset_linear_rho(t, np.log(case["v0"]), case["t0"])
            elif case["kind"] == "disint":
                rho_true = hybrid_regime_rho(
                    t,
                    np.log(case["v0"]),
                    case["t0"],
                    np.log(case["tau"]),
                    t_disintegrate_h=case["td"],
                    log_k_dis=np.log(case["k_dis"]),
                    rho_floor=case["floor"],
                )
            else:  # diffusive misspecification
                phi_diff = np.array([np.log(case["D"]), np.log(case["a"])])
                rho_true = curve(case["r0"], phi_diff, t, model="diffusive")[0] / case["r0"]

            sig = np.full_like(t, case["noise"])
            rho_obs = np.maximum(rho_true + rng.normal(0.0, case["noise"], size=t.size), 0.1)

            hyb = fit_hybrid_phenotype(t, rho_obs, sig, horizon_h=float(t[-1]))
            fit = hyb.expansion_fit

            if case["kind"] in ("linear", "decel", "irregular", "missing"):
                v0_true = case["v0"]
                t10_true, cens_true, _ = compute_t10_h(
                    np.log(v0_true),
                    case["t0"],
                    np.log(case["tau"]) if case.get("tau") is not None else None,
                    horizon_h=float(t[-1]),
                )
                v0_est = float(np.exp(fit.log_v0))
                v0_err = v0_est - v0_true
                v0_cov95 = bool(abs(fit.log_v0 - np.log(v0_true)) <= 1.96 * fit.sd[0])
            else:
                v0_true = case.get("v0")
                t10_true = None
                cens_true = None
                v0_est = float(np.exp(fit.log_v0))
                v0_err = None if v0_true is None else (v0_est - v0_true)
                v0_cov95 = None

            # Sequential forecast test on identifiable linear, decel, high_noise, disint
            if case["name"] in (
                "identifiable_linear",
                "identifiable_decelerating",
                "high_noise",
                "core_disintegration",
            ):
                rc_px = 80.0 * rho_obs
                re_px = 95.0 * np.maximum(rho_true, 1.0)
                tw = CancerSpheroidTwin(t, rc_px, re_px, sigma_core_px=80.0 * sig, seed=int(seed))
                for k0 in [4, 8, 12, 16]:
                    if k0 >= t.size - 1:
                        continue
                    rec = tw.step(k0)
                    pred = np.asarray(rec["rho_core_mean"])
                    lo = np.asarray(rec["raw_rho_core_lo90"])
                    hi = np.asarray(rec["raw_rho_core_hi90"])
                    truth = rho_obs[k0 + 1 :]
                    seq_errors.extend((pred - truth).tolist())
                    seq_cov_raw.extend(((truth >= lo) & (truth <= hi)).tolist())

            records.append(
                {
                    "seed": int(seed),
                    "case": case["name"],
                    "regime": hyb.regime,
                    "selected_model": fit.selected_model,
                    "v0_true": v0_true,
                    "v0_est": v0_est,
                    "v0_err": v0_err,
                    "v0_cov95": v0_cov95,
                    "t0_est": fit.t0_h,
                    "t10_true": t10_true,
                    "t10_est": fit.t10_h,
                    "t10_censored_true": cens_true,
                    "t10_censored_est": fit.t10_censored,
                    "v0_identifiable": fit.v0_identifiable,
                    "tau_identifiable": fit.tau_identifiable,
                    "dis_identifiable": hyb.dis_identifiable,
                    "k_dis_est": float(np.exp(hyb.log_k_dis))
                    if hyb.log_k_dis is not None
                    else None,
                    "rho_floor_est": hyb.rho_floor,
                    "converged": fit.converged,
                }
            )

    # Image-level QC validation (5 distinct QC regimes)
    t_img = np.arange(10, dtype=float)
    rho_img = 1.0 + 0.03 * t_img
    qc_cases = [
        (
            "valid_control",
            _synthetic_disc_frames(t_img, 20.0, rho_img, mode="valid"),
            "valid",
            True,
        ),
        (
            "dispersal_preserved_extent",
            _synthetic_disc_frames(t_img, 20.0, rho_img, mode="disintegration", event_frame=5),
            "possible_biological_disintegration",
            True,
        ),
        (
            "segmentation_failure",
            _synthetic_disc_frames(t_img, 20.0, rho_img, mode="seg_failure_f0"),
            "segmentation_failure",
            False,
        ),
        (
            "focus_illumination_failure",
            _synthetic_disc_frames(t_img, 20.0, rho_img, mode="focus_failure", event_frame=4),
            "focus_or_illumination_failure",
            False,
        ),
        (
            "edge_clipping",
            _synthetic_disc_frames(t_img, 20.0, rho_img, mode="edge_clipping", event_frame=2),
            "out_of_field_or_edge_clipping",
            True,
        ),
    ]
    qc_results = []
    fp_exclusions = 0
    fn_exclusions = 0
    for name, frames, exp_cat, exp_usable in qc_cases:
        _, qc = sp.extract_frame_observations(frames, t_img, margin=6)
        if exp_usable and not qc.usable_for_twin:
            fp_exclusions += 1
        if not exp_usable and qc.usable_for_twin:
            fn_exclusions += 1
        qc_results.append(
            {
                "case": name,
                "expected_category": exp_cat,
                "observed_category": qc.category,
                "expected_usable": exp_usable,
                "observed_usable": qc.usable_for_twin,
                "category_match": qc.category == exp_cat,
                "usable_match": qc.usable_for_twin == exp_usable,
            }
        )

    # Comprehensive future-frame leakage test across ALL posterior and forecast fields
    t_leak = np.arange(16, dtype=float)
    rc_a = 80.0 * onset_linear_rho(t_leak, np.log(0.03), 2.0)
    re_a = 95.0 * onset_linear_rho(t_leak, np.log(0.04), 1.5)
    rc_b, re_b = rc_a.copy(), re_a.copy()
    rc_b[9:] *= 2.5
    re_b[9:] *= 0.3
    tw_a = CancerSpheroidTwin(t_leak, rc_a, re_a, seed=0)
    tw_b = CancerSpheroidTwin(t_leak, rc_b, re_b, seed=0)
    rec_a = tw_a.step(8)
    rec_b = tw_b.step(8)
    leak_keys = [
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
    ]
    leakage_free = all(rec_a[k] == rec_b[k] for k in leak_keys)

    def _case_rmse(cname: str) -> float:
        errs = [r["v0_err"] ** 2 for r in records if r["case"] == cname and r["v0_err"] is not None]
        return float(np.sqrt(np.mean(errs))) if errs else float("nan")

    summary = {
        "n_records": len(records),
        "identifiable_linear_v0_rmse": _case_rmse("identifiable_linear"),
        "identifiable_linear_cov95": float(
            np.mean([r["v0_cov95"] for r in records if r["case"] == "identifiable_linear"])
        ),
        "identifiable_decel_v0_rmse": _case_rmse("identifiable_decelerating"),
        "identifiable_decel_tau_id_rate": float(
            np.mean(
                [r["tau_identifiable"] for r in records if r["case"] == "identifiable_decelerating"]
            )
        ),
        "irregular_intervals_v0_rmse": _case_rmse("irregular_intervals"),
        "missing_frames_v0_rmse": _case_rmse("missing_frames"),
        "no_invasion_censored_rate": float(
            np.mean([r["t10_censored_est"] for r in records if r["case"] == "no_invasion"])
        ),
        "non_identifiable_flagged_rate": float(
            np.mean(
                [
                    not r["v0_identifiable"]
                    for r in records
                    if r["case"] == "non_identifiable_parameters"
                ]
            )
        ),
        "core_disintegration_detected_rate": float(
            np.mean(
                [
                    r["regime"] == "disintegrating"
                    for r in records
                    if r["case"] == "core_disintegration"
                ]
            )
        ),
        "sequential_synthetic_rmse": float(np.sqrt(np.mean(np.square(seq_errors)))),
        "sequential_synthetic_raw_cov90": float(np.mean(seq_cov_raw)),
        "qc_image_tests": qc_results,
        "qc_false_positive_exclusions": fp_exclusions,
        "qc_false_negative_exclusions": fn_exclusions,
        "future_leakage_free": leakage_free,
        "records": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "synthetic_recovery.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _load_real_series_and_qc(
    cfg: dict,
) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], dict], str]:
    """Load MV3 trajectories from cached raw observations, raw images, or fallback CSV."""
    cache_path = ROOT / cfg["protocol"]["raw_obs_cache"]
    raw_root = ROOT / cfg["protocol"]["raw_data_root"]
    all_qc: dict[tuple[str, str], dict] = {}
    usable_map: dict[tuple[str, str], dict] = {}

    if cache_path.is_file():
        cached = json.loads(cache_path.read_text())
        for full_k, payload in sorted(cached.items()):
            cond, sid = full_k.split("/", 1)
            qc = payload["qc"]
            obs = payload["obs"]
            all_qc[(cond, sid)] = qc
            if not qc["usable_for_twin"]:
                continue
            usable_map[(cond, sid)] = {
                "condition": cond,
                "spheroid": sid,
                "t_h": np.array([o["t_h"] for o in obs], dtype=float),
                "r_core_px": np.array([o["r_core_px"] for o in obs], dtype=float),
                "r_extent_px": np.array([o["r_extent90_px"] for o in obs], dtype=float),
                "sigma_core_px": np.array([o["sigma_core_px"] for o in obs], dtype=float),
                "sigma_extent_px": np.array([o["sigma_extent_px"] for o in obs], dtype=float),
                "extent_censored": np.array([o["extent_censored"] for o in obs], dtype=bool),
                "qc_category": qc["category"],
            }
        return usable_map, all_qc, "raw_images_verified_mv3_2.4mg_ml"

    if raw_root.is_dir():
        for cond in sp.CONDITIONS:
            if not (raw_root / sp.CONDITIONS[cond]).is_dir():
                continue
            for sid in sp.list_spheroids(raw_root, cond):
                s = sp.load_series(raw_root, cond, sid)
                obs, qc = sp.extract_frame_observations(s.frames, s.t_h, series=s)
                all_qc[(cond, sid)] = {
                    "category": qc.category,
                    "usable_for_twin": qc.usable_for_twin,
                    "reason": qc.reason,
                    "core_drop_fraction": qc.core_drop_fraction,
                    "max_drop_frame": qc.max_drop_frame,
                    "edge_clipped_frames": qc.edge_clipped_frames,
                }
                if not qc.usable_for_twin:
                    continue
                usable_map[(cond, sid)] = {
                    "condition": cond,
                    "spheroid": sid,
                    "t_h": s.t_h,
                    "r_core_px": np.array([o.r_core_px for o in obs], dtype=float),
                    "r_extent_px": np.array([o.r_extent90_px for o in obs], dtype=float),
                    "sigma_core_px": np.array([o.sigma_core_px for o in obs], dtype=float),
                    "sigma_extent_px": np.array([o.sigma_extent_px for o in obs], dtype=float),
                    "extent_censored": np.array([o.extent_censored for o in obs], dtype=bool),
                    "qc_category": qc.category,
                }
        return usable_map, all_qc, "raw_images_verified_mv3_2.4mg_ml"

    # CSV fallback when raw images are unavailable
    csv_path = ROOT / cfg["protocol"]["fallback_csv"]
    by_key: dict[tuple[str, str], dict] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            key = (row["condition"], row["spheroid"])
            entry = by_key.setdefault(key, {})
            t_cols = [c for c in row if c.startswith("t") and c.endswith("h")]
            entry[row["observable"]] = np.array([float(row[c]) for c in t_cols], dtype=float)
            entry["t_h"] = np.arange(len(t_cols), dtype=float)
    for key, val in sorted(by_key.items()):
        if "effective" not in val or "extent" not in val:
            continue
        qc = sp.classify_series_qc(val["effective"], val["extent"])
        all_qc[key] = {
            "category": qc.category,
            "usable_for_twin": qc.usable_for_twin,
            "reason": qc.reason,
            "core_drop_fraction": qc.core_drop_fraction,
            "max_drop_frame": qc.max_drop_frame,
            "edge_clipped_frames": 0,
        }
        if not qc.usable_for_twin:
            continue
        usable_map[key] = {
            "condition": key[0],
            "spheroid": key[1],
            "t_h": val["t_h"],
            "r_core_px": val["effective"],
            "r_extent_px": val["extent"],
            "sigma_core_px": None,
            "sigma_extent_px": None,
            "extent_censored": np.zeros(val["t_h"].size, dtype=bool),
            "qc_category": qc.category,
        }
    return usable_map, all_qc, "extracted_csv_fallback_raw_images_unavailable"


def _spheroid_block_bootstrap_ci(
    spheroid_rmses: list[float], n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    arr = np.asarray(spheroid_rmses, dtype=float)
    if arr.size < 2:
        return float(arr.mean()), float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def _aggregate_metrics(
    rows: list[dict], methods: list[str], n_boot: int = 1000, seed: int = 0
) -> dict[str, dict]:
    out = {}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        if not sub:
            continue
        by_sph: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in sub:
            by_sph[(r["condition"], r["spheroid"])].append(r)
        sph_rmses = [
            float(np.sqrt(np.mean([x["sq_err_rho"] for x in xs]))) for xs in by_sph.values()
        ]
        sph_maes = [float(np.mean([x["abs_err_rho"] for x in xs])) for xs in by_sph.values()]
        ci_lo, ci_hi = _spheroid_block_bootstrap_ci(sph_rmses, n_boot=n_boot, seed=seed)
        short_sub = [r for r in sub if r["horizon_bucket"] == "short"]
        long_sub = [r for r in sub if r["horizon_bucket"] == "long"]
        entry = {
            "spheroid_mean_rmse_rho": float(np.mean(sph_rmses)),
            "spheroid_rmse_ci95": [ci_lo, ci_hi],
            "spheroid_mean_mae_rho": float(np.mean(sph_maes)),
            "pooled_rmse_rho": float(np.sqrt(np.mean([r["sq_err_rho"] for r in sub]))),
            "pooled_mae_rho": float(np.mean([r["abs_err_rho"] for r in sub])),
            "short_rmse_rho": float(np.sqrt(np.mean([r["sq_err_rho"] for r in short_sub])))
            if short_sub
            else float("nan"),
            "long_rmse_rho": float(np.sqrt(np.mean([r["sq_err_rho"] for r in long_sub])))
            if long_sub
            else float("nan"),
        }
        if m == "sequential_csidt":
            entry["raw_coverage90"] = float(np.mean([r["raw_covered_90"] for r in sub]))
            entry["raw_width90"] = float(np.mean([r["raw_width_90"] for r in sub]))
            entry["cal_coverage90"] = float(np.mean([r["cal_covered_90"] for r in sub]))
            entry["cal_width90"] = float(np.mean([r["cal_width_90"] for r in sub]))
            entry["short_cal_coverage90"] = (
                float(np.mean([r["cal_covered_90"] for r in short_sub]))
                if short_sub
                else float("nan")
            )
            entry["long_cal_coverage90"] = (
                float(np.mean([r["cal_covered_90"] for r in long_sub]))
                if long_sub
                else float("nan")
            )
        out[m] = entry
    return out


def run_real_evaluation(
    cfg: dict, out_dir: Path, synthetic_summary: dict | None = None
) -> dict:
    """Run strict outer leave-one-spheroid-out evaluation across all baselines.

    Calibration priors are cross-fitted: every inner calibration spheroid is
    excluded from the condition-prior fit used to predict its own residuals.
    """
    usable_map, all_qc, data_source = _load_real_series_and_qc(cfg)
    origins = [int(o) for o in cfg["evaluation"]["origins_frames"]]
    short_h = set(cfg["evaluation"]["horizons_h"]["short"])
    long_h = set(cfg["evaluation"]["horizons_h"]["long"])
    methods = list(cfg["evaluation"]["baselines"])
    n_boot = int(cfg["evaluation"]["n_bootstrap"])

    # Full-series training summaries (only used for training folds, NEVER the outer test spheroid)
    fit_summaries: dict[tuple[str, str], SpheroidSummaryRecord] = {}
    for (cond, sid), dat in sorted(usable_map.items()):
        rho_c = dat["r_core_px"] / dat["r_core_px"][0]
        sig_c = None if dat["sigma_core_px"] is None else dat["sigma_core_px"] / dat["r_core_px"][0]
        hyb = fit_hybrid_phenotype(dat["t_h"], rho_c, sig_c, horizon_h=float(dat["t_h"][-1]))
        f = hyb.expansion_fit
        fit_summaries[(cond, sid)] = SpheroidSummaryRecord(
            spheroid_id=sid,
            cell_line=cfg["protocol"]["stratum"]["cell_line"],
            matrix_type=cfg["protocol"]["stratum"]["matrix_type"],
            treatment=cond,
            experiment_id="unknown_batch",
            log_v0=f.log_v0,
            t0_h=f.t0_h,
            t10_h=f.t10_h,
            t10_censored=f.t10_censored,
            log_tau_dec=f.log_tau_dec,
            tau_identifiable=f.tau_identifiable,
            v0_identifiable=f.v0_identifiable,
            qc_category=dat["qc_category"],
            log_k_dis=hyb.log_k_dis,
            rho_floor=hyb.rho_floor,
        )

    per_eval_rows = []
    twin_origin_diagnostics = []
    calibration_records = []

    for (cond, sid), dat in sorted(usable_map.items()):
        t = dat["t_h"]
        rc = dat["r_core_px"]
        re = dat["r_extent_px"]
        rho_c = rc / rc[0]
        train_keys = [k for k in usable_map if k != (cond, sid)]
        same_cond_keys = [k for k in train_keys if k[0] == cond]

        # Training-only condition-response prior
        cond_model = fit_condition_response(
            [fit_summaries[k] for k in train_keys],
            ridge_alpha=cfg["hierarchical"]["ridge_alpha"],
        )
        prior_mean, prior_sd = cond_model.prior_for_treatment(cond)
        tau_m, tau_sd, has_tau = cond_model.prior_tau_for_treatment(cond)
        lk_p, lk_sd, fl_p, fl_sd, has_dis = cond_model.prior_disintegration_for_treatment(cond)
        dis_prior = (lk_p, lk_sd, fl_p, fl_sd) if has_dis else None

        # Cross-fit a distinct condition prior for every calibration spheroid.
        # The calibration spheroid is excluded from all population summaries used
        # to predict its own residuals; the outer test spheroid is already absent
        # from train_keys and therefore remains excluded from every inner fit.
        calibration_priors = {}
        for calibration_key in same_cond_keys:
            inner_train_keys = [key for key in train_keys if key != calibration_key]
            inner_model = fit_condition_response(
                [fit_summaries[key] for key in inner_train_keys],
                ridge_alpha=cfg["hierarchical"]["ridge_alpha"],
            )
            inner_mean, inner_sd = inner_model.prior_for_treatment(cond)
            inner_tau_mean, inner_tau_sd, inner_has_tau = inner_model.prior_tau_for_treatment(
                cond
            )
            inner_lk, inner_lk_sd, inner_floor, inner_floor_sd, inner_has_dis = (
                inner_model.prior_disintegration_for_treatment(cond)
            )
            calibration_priors[f"{calibration_key[0]}/{calibration_key[1]}"] = {
                "prior_mean": inner_mean,
                "prior_sd": inner_sd,
                "tau_prior_mean": inner_tau_mean if inner_has_tau else None,
                "tau_prior_sd": inner_tau_sd,
                "prefer_decel_prior": inner_has_tau,
                "dis_prior": (
                    (inner_lk, inner_lk_sd, inner_floor, inner_floor_sd)
                    if inner_has_dis
                    else None
                ),
            }

        # Cross-fitted inner uncertainty calibration at the biological-spheroid level.
        cal_info = calibrate_spheroid_uncertainty(
            [usable_map[k] for k in same_cond_keys],
            origins,
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            tau_prior_mean=tau_m if has_tau else None,
            tau_prior_sd=tau_sd,
            prefer_decel_prior=has_tau,
            dis_prior=dis_prior,
            seed=cfg["protocol"]["seeds"][0],
            prior_by_spheroid=calibration_priors,
        )
        calibration_records.append({"held_out": f"{cond}/{sid}", **cal_info})

        # Historical repo baselines (same-condition, training-only)
        repo_priors = {}
        for mname in ("constant", "decelerating", "diffusive"):
            phis = np.stack(
                [
                    fit_curve(usable_map[k]["r_core_px"], usable_map[k]["t_h"], model=mname)
                    for k in same_cond_keys
                ]
            )
            repo_priors[mname] = phis.mean(axis=0)

        twin = CancerSpheroidTwin(
            t,
            rc,
            re,
            sigma_core_px=dat["sigma_core_px"],
            sigma_extent_px=dat["sigma_extent_px"],
            extent_censored=dat["extent_censored"],
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            tau_prior_mean=tau_m if has_tau else None,
            tau_prior_sd=tau_sd,
            prefer_decel_prior=has_tau,
            dis_prior=dis_prior,
            discrepancy_sd_by_horizon=cal_info["discrepancy_sd_by_horizon"],
            conformal_scale=cal_info["conformal_scale"],
            calibrated=bool(cal_info["sufficient_for_90_conformal"]),
            use_hybrid_regime=True,
            n_posterior_draws=cfg["kinetics"]["n_posterior_draws"],
            seed=cfg["protocol"]["seeds"][0],
        )
        twin.calibration_status = str(cal_info["calibration_status"])

        for k0 in origins:
            if k0 >= t.size - 1:
                continue
            twin_rec = twin.step(k0)
            twin_origin_diagnostics.append(
                {
                    "condition": cond,
                    "spheroid": sid,
                    "origin_frame": k0,
                    "regime": twin_rec["regime"],
                    "selected_model": twin_rec["selected_model"],
                    "log_v0": twin_rec["log_v0"],
                    "v0_per_h": twin_rec["v0_per_h"],
                    "t0_h": twin_rec["t0_h"],
                    "log_tau_dec": twin_rec["log_tau_dec"],
                    "tau_dec_h": twin_rec["tau_dec_h"],
                    "t10_h": twin_rec["t10_h"],
                    "t10_censored": twin_rec["t10_censored"],
                    "t10_status": twin_rec["t10_status"],
                    "param_sd": twin_rec["param_sd"],
                    "param_corr": twin_rec["param_corr"],
                    "at_bound": twin_rec["at_bound"],
                    "condition_number": twin_rec["condition_number"],
                    "v0_identifiable": twin_rec["v0_identifiable"],
                    "tau_identifiable": twin_rec["tau_identifiable"],
                    "prior_supported_tau": twin_rec["prior_supported_tau"],
                    "t_disintegrate_h": twin_rec["t_disintegrate_h"],
                    "log_k_dis": twin_rec["log_k_dis"],
                    "k_dis_per_h": twin_rec["k_dis_per_h"],
                    "rho_floor": twin_rec["rho_floor"],
                    "dis_param_sd": twin_rec["dis_param_sd"],
                    "dis_identifiable": twin_rec["dis_identifiable"],
                }
            )
            t_fut = t[k0 + 1 :]
            rho_fut = rho_c[k0 + 1 :]
            horizons = (t_fut - t[k0]).astype(int)

            # 1-5: persistence, linear, and repo_* baselines
            p_pers = np.full(t_fut.size, rho_c[k0])
            w0 = max(0, k0 - 2)
            slope = float(np.polyfit(t[w0 : k0 + 1], rho_c[w0 : k0 + 1], 1)[0])
            p_lin_win = rho_c[k0] + slope * (t_fut - t[k0])
            p_repo = {
                f"repo_{mname}": anchored_forecast(
                    rc[k0], t[k0], repo_priors[mname], t_fut, model=mname
                )[0]
                / rc[0]
                for mname in ("constant", "decelerating", "diffusive")
            }

            # 6-8: origin-only onset_linear, onset_decelerating, and standalone hybrid_regime
            sig_c_obs = (
                None if dat["sigma_core_px"] is None else dat["sigma_core_px"][: k0 + 1] / rc[0]
            )
            f_ol = fit_onset_model(
                t[: k0 + 1], rho_c[: k0 + 1], sig_c_obs, allow_deceleration=False
            )
            p_ol = rho_c[k0] + (
                onset_linear_rho(t_fut, f_ol.log_v0, f_ol.t0_h)
                - onset_linear_rho(np.array([t[k0]]), f_ol.log_v0, f_ol.t0_h)[0]
            )
            f_od = fit_onset_model(
                t[: k0 + 1],
                rho_c[: k0 + 1],
                sig_c_obs,
                allow_deceleration=True,
                min_bic_improvement=-1e9,
            )
            if f_od.log_tau_dec is not None:
                p_od = rho_c[k0] + (
                    onset_decelerating_rho(t_fut, f_od.log_v0, f_od.t0_h, f_od.log_tau_dec)
                    - onset_decelerating_rho(
                        np.array([t[k0]]), f_od.log_v0, f_od.t0_h, f_od.log_tau_dec
                    )[0]
                )
            else:
                p_od = rho_c[k0] + (
                    onset_linear_rho(t_fut, f_od.log_v0, f_od.t0_h)
                    - onset_linear_rho(np.array([t[k0]]), f_od.log_v0, f_od.t0_h)[0]
                )
            hyb_solo = fit_hybrid_phenotype(
                t[: k0 + 1], rho_c[: k0 + 1], sig_c_obs, horizon_h=float(t[-1])
            )
            if (
                hyb_solo.regime == "disintegrating"
                and hyb_solo.log_k_dis is not None
                and hyb_solo.rho_floor is not None
            ):
                p_hyb = hyb_solo.rho_floor + (rho_c[k0] - hyb_solo.rho_floor) * np.exp(
                    -np.exp(hyb_solo.log_k_dis) * (t_fut - t[k0])
                )
            elif hyb_solo.expansion_fit.log_tau_dec is not None:
                ef = hyb_solo.expansion_fit
                p_hyb = rho_c[k0] + (
                    onset_decelerating_rho(t_fut, ef.log_v0, ef.t0_h, ef.log_tau_dec)
                    - onset_decelerating_rho(np.array([t[k0]]), ef.log_v0, ef.t0_h, ef.log_tau_dec)[
                        0
                    ]
                )
            else:
                ef = hyb_solo.expansion_fit
                p_hyb = rho_c[k0] + (
                    onset_linear_rho(t_fut, ef.log_v0, ef.t0_h)
                    - onset_linear_rho(np.array([t[k0]]), ef.log_v0, ef.t0_h)[0]
                )

            # 9-10: sequential_csidt & pooled_condition_prior
            p_twin = np.asarray(twin_rec["rho_core_mean"], dtype=float)
            raw_lo = np.asarray(twin_rec["raw_rho_core_lo90"], dtype=float)
            raw_hi = np.asarray(twin_rec["raw_rho_core_hi90"], dtype=float)
            cal_lo = np.asarray(twin_rec["rho_core_lo90"], dtype=float)
            cal_hi = np.asarray(twin_rec["rho_core_hi90"], dtype=float)
            if has_tau:
                p_prior = onset_decelerating_rho(t_fut, prior_mean[0], prior_mean[1], tau_m)
            else:
                p_prior = onset_linear_rho(t_fut, prior_mean[0], prior_mean[1])

            preds = {
                "persistence": p_pers,
                "linear_last_window": p_lin_win,
                **p_repo,
                "onset_linear": p_ol,
                "onset_decelerating": p_od,
                "hybrid_regime": p_hyb,
                "sequential_csidt": p_twin,
                "pooled_condition_prior": p_prior,
            }
            for idx_h, h in enumerate(horizons):
                bucket = "short" if h in short_h else ("long" if h in long_h else "extended")
                for mname, pred_arr in preds.items():
                    err = float(pred_arr[idx_h] - rho_fut[idx_h])
                    is_twin = mname == "sequential_csidt"
                    per_eval_rows.append(
                        {
                            "condition": cond,
                            "spheroid": sid,
                            "qc_category": dat["qc_category"],
                            "origin_frame": k0,
                            "horizon_h": int(h),
                            "horizon_bucket": bucket,
                            "method": mname,
                            "abs_err_rho": abs(err),
                            "sq_err_rho": err * err,
                            "raw_covered_90": bool(raw_lo[idx_h] <= rho_fut[idx_h] <= raw_hi[idx_h])
                            if is_twin
                            else None,
                            "raw_width_90": float(raw_hi[idx_h] - raw_lo[idx_h])
                            if is_twin
                            else None,
                            "cal_covered_90": bool(cal_lo[idx_h] <= rho_fut[idx_h] <= cal_hi[idx_h])
                            if is_twin
                            else None,
                            "cal_width_90": float(cal_hi[idx_h] - cal_lo[idx_h])
                            if is_twin
                            else None,
                        }
                    )

    seed_b = cfg["protocol"]["seeds"][0]
    by_method = _aggregate_metrics(per_eval_rows, methods, n_boot=n_boot, seed=seed_b)
    by_condition_method = {
        cond: _aggregate_metrics(
            [r for r in per_eval_rows if r["condition"] == cond],
            methods,
            n_boot=n_boot,
            seed=seed_b,
        )
        for cond in sorted({r["condition"] for r in per_eval_rows})
    }
    by_origin_method = {
        str(k0): _aggregate_metrics(
            [r for r in per_eval_rows if r["origin_frame"] == k0],
            methods,
            n_boot=n_boot,
            seed=seed_b,
        )
        for k0 in origins
    }
    by_spheroid = {}
    for cond, sid in sorted(usable_map):
        sub = [r for r in per_eval_rows if r["condition"] == cond and r["spheroid"] == sid]
        by_spheroid[f"{cond}/{sid}"] = _aggregate_metrics(
            sub,
            [
                "persistence",
                "repo_diffusive",
                "repo_decelerating",
                "hybrid_regime",
                "sequential_csidt",
            ],
            n_boot=1,
            seed=seed_b,
        )

    # Counts & QC summary reconciled cleanly
    qc_counts_by_category: dict[str, int] = defaultdict(int)
    usable_by_cond: dict[str, int] = defaultdict(int)
    excluded_by_cond: dict[str, int] = defaultdict(int)
    for (cond, _), qc in all_qc.items():
        qc_counts_by_category[qc["category"]] += 1
        if qc["usable_for_twin"]:
            usable_by_cond[cond] += 1
        else:
            excluded_by_cond[cond] += 1

    # Explicit promotion check against the strongest pre-existing baseline.
    # Do not silently ignore the synthetic-recovery or calibration requirements.
    baseline_only = [m for m in methods if m not in ("hybrid_regime", "sequential_csidt")]
    strongest_baseline = min(baseline_only, key=lambda m: by_method[m]["spheroid_mean_rmse_rho"])
    csidt_stats = by_method["sequential_csidt"]
    strongest_stats = by_method[strongest_baseline]
    cov_lo, cov_hi = cfg["evaluation"]["promotion_rule"]["require_coverage90_between"]
    rmse_better = bool(
        csidt_stats["spheroid_mean_rmse_rho"] < strongest_stats["spheroid_mean_rmse_rho"]
    )
    calibration_sufficient = all(
        c["sufficient_for_90_conformal"] for c in calibration_records
    )
    coverage_supported = bool(
        calibration_sufficient and cov_lo <= csidt_stats["cal_coverage90"] <= cov_hi
    )

    # Use the synthetic run from this invocation, or a separately saved result.
    if synthetic_summary is None:
        synthetic_path = out_dir / "synthetic_recovery.json"
        if synthetic_path.is_file():
            synthetic_summary = json.loads(synthetic_path.read_text())
    recovery_cfg = cfg["evaluation"]["promotion_rule"].get("synthetic_recovery", {})
    recovery_fields = {
        "linear_v0_rmse": (
            "identifiable_linear_v0_rmse",
            float(recovery_cfg.get("max_identifiable_linear_v0_rmse", 0.01)),
        ),
        "decelerating_v0_rmse": (
            "identifiable_decel_v0_rmse",
            float(recovery_cfg.get("max_identifiable_decel_v0_rmse", 0.01)),
        ),
    }
    recovery_checks = {}
    if synthetic_summary is not None:
        for label, (field, limit) in recovery_fields.items():
            value = synthetic_summary.get(field)
            recovery_checks[label] = bool(
                value is not None and np.isfinite(value) and float(value) <= limit
            )
        non_id_rate = synthetic_summary.get("non_identifiable_flagged_rate")
        dis_rate = synthetic_summary.get("core_disintegration_detected_rate")
        recovery_checks["non_identifiable_detection"] = bool(
            non_id_rate is not None
            and np.isfinite(non_id_rate)
            and float(non_id_rate)
            >= float(recovery_cfg.get("min_non_identifiable_flagged_rate", 0.95))
        )
        recovery_checks["disintegration_detection"] = bool(
            dis_rate is not None
            and np.isfinite(dis_rate)
            and float(dis_rate)
            >= float(recovery_cfg.get("min_disintegration_detection_rate", 0.90))
        )
    else:
        recovery_checks = {
            "linear_v0_rmse": False,
            "decelerating_v0_rmse": False,
            "non_identifiable_detection": False,
            "disintegration_detection": False,
        }
    synthetic_recovery_pass = all(recovery_checks.values())
    require_synthetic = bool(
        cfg["evaluation"]["promotion_rule"].get("require_synthetic_recovery_pass", True)
    )
    promoted = bool(
        rmse_better
        and coverage_supported
        and (synthetic_recovery_pass or not require_synthetic)
    )

    full_cond_model = fit_condition_response(
        list(fit_summaries.values()), ridge_alpha=cfg["hierarchical"]["ridge_alpha"]
    )
    cf = counterfactual_compare(full_cond_model, np.arange(26, dtype=float))

    out = {
        "phase": cfg["protocol"]["phase"],
        "data_source": data_source,
        "total_series_audited": len(all_qc),
        "n_spheroids_usable": len(usable_map),
        "n_spheroids_excluded": len(all_qc) - len(usable_map),
        "usable_by_condition": dict(sorted(usable_by_cond.items())),
        "excluded_by_condition": dict(sorted(excluded_by_cond.items())),
        "qc_counts_by_category": dict(sorted(qc_counts_by_category.items())),
        "spheroid_qc": {f"{k[0]}/{k[1]}": v for k, v in sorted(all_qc.items())},
        "by_method": by_method,
        "by_condition_method": by_condition_method,
        "by_origin_method": by_origin_method,
        "by_spheroid": by_spheroid,
        "parameter_estimates_by_spheroid_and_origin": twin_origin_diagnostics,
        "identifiability_summary": {
            "n_origin_evals": len(twin_origin_diagnostics),
            "v0_identifiable_rate": float(
                np.mean([d["v0_identifiable"] for d in twin_origin_diagnostics])
            ),
            "tau_identifiable_rate": float(
                np.mean([d["tau_identifiable"] for d in twin_origin_diagnostics])
            ),
            "prior_supported_tau_rate": float(
                np.mean([d["prior_supported_tau"] for d in twin_origin_diagnostics])
            ),
            "dis_identifiable_rate": float(
                np.mean([d["dis_identifiable"] for d in twin_origin_diagnostics])
            ),
            "t10_censored_rate": float(
                np.mean([d["t10_censored"] for d in twin_origin_diagnostics])
            ),
            "disintegrating_regime_rate": float(
                np.mean([d["regime"] == "disintegrating" for d in twin_origin_diagnostics])
            ),
        },
        "calibration_summary": {
            "mean_conformal_scale": float(
                np.mean([c["conformal_scale"] for c in calibration_records])
            ),
            "mean_disc_short": float(
                np.mean([c["discrepancy_sd_by_horizon"]["short"] for c in calibration_records])
            ),
            "mean_disc_long": float(
                np.mean([c["discrepancy_sd_by_horizon"]["long"] for c in calibration_records])
            ),
            "min_n_calibration_spheroids": int(
                min(c["n_calibration_spheroids"] for c in calibration_records)
            ),
            "sufficient_for_90_conformal": calibration_sufficient,
            "n_folds_with_sufficient_calibration": int(
                sum(c["sufficient_for_90_conformal"] for c in calibration_records)
            ),
            "all_priors_cross_fitted": all(c["priors_cross_fitted"] for c in calibration_records),
            "all_discrepancy_scores_cross_fitted": all(
                c["discrepancy_scores_cross_fitted"] for c in calibration_records
            ),
        },
        "promotion_decision": {
            "strongest_existing_baseline": strongest_baseline,
            "strongest_baseline_spheroid_rmse": strongest_stats["spheroid_mean_rmse_rho"],
            "sequential_csidt_spheroid_rmse": csidt_stats["spheroid_mean_rmse_rho"],
            "sequential_csidt_raw_coverage90": csidt_stats["raw_coverage90"],
            "sequential_csidt_adjusted_coverage90": csidt_stats["cal_coverage90"],
            "rmse_better_than_strongest_baseline": rmse_better,
            "calibration_sufficient_for_90": calibration_sufficient,
            "coverage_supported": coverage_supported,
            "synthetic_recovery_pass": synthetic_recovery_pass,
            "synthetic_recovery_checks": recovery_checks,
            "promoted": promoted,
            "default_forecast_engine": "sequential_csidt" if promoted else strongest_baseline,
        },
        "counterfactual_summary": cf,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "real_evaluation.json").write_text(json.dumps(out, indent=2) + "\n")
    with (out_dir / "real_evaluation_rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_eval_rows[0].keys()))
        w.writeheader()
        w.writerows(per_eval_rows)
    with (out_dir / "parameter_estimates_by_spheroid.csv").open("w", newline="") as f:
        parameter_rows = twin_origin_diagnostics
        w = csv.DictWriter(f, fieldnames=list(parameter_rows[0].keys()))
        w.writeheader()
        w.writerows(parameter_rows)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["synthetic", "real", "all"])
    p.add_argument("--config", type=Path, default=DEFAULT_CFG)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    if args.mode in ("synthetic", "all"):
        syn = run_synthetic_recovery(cfg, args.out_dir)
        print(
            "SYNTHETIC:",
            json.dumps(
                {k: v for k, v in syn.items() if k not in ("records", "qc_image_tests")}, indent=2
            ),
        )
    if args.mode in ("real", "all"):
        real = run_real_evaluation(
            cfg, args.out_dir, synthetic_summary=syn if args.mode == "all" else None
        )
        print("REAL PROMOTION:", json.dumps(real["promotion_decision"], indent=2))
        print(
            "REAL BY METHOD:",
            json.dumps(
                {
                    m: {
                        "sph_rmse": v["spheroid_mean_rmse_rho"],
                        "pooled_rmse": v["pooled_rmse_rho"],
                    }
                    for m, v in real["by_method"].items()
                },
                indent=2,
            ),
        )


if __name__ == "__main__":
    main()
