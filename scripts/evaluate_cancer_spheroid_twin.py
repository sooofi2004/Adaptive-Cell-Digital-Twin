"""Phase 11 evaluation script: synthetic recovery and real-data sequential CSIDT benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from digital_twin.data import spheroids as sp
from digital_twin.spheroid_parameters import SpheroidSummaryRecord, fit_condition_response
from digital_twin.spheroid_twin import (
    CancerSpheroidTwin,
    anchored_forecast,
    compute_t10_h,
    counterfactual_compare,
    fit_curve,
    fit_onset_model,
    onset_decelerating_rho,
    onset_linear_rho,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "configs/cancer_spheroid_twin.yaml"
DEFAULT_OUT = ROOT / "reports/experiments/phase11"


def _synthetic_disc_series(
    t: np.ndarray,
    r0_px: float,
    rho_traj: np.ndarray,
    *,
    disintegrate_at: int | None = None,
    edge_clip_from: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic bright-field frames for image-level QC & observation tests."""
    ny, nx = 128, 128
    yy, xx = np.mgrid[:ny, :nx]
    cy, cx = ny / 2.0, nx / 2.0
    dist = np.hypot(yy - cy, xx - cx)
    rng = np.random.default_rng(123)
    frames = np.full((t.size, ny, nx), 180, dtype=np.uint8)
    for i in range(t.size):
        rad = float(r0_px * rho_traj[i])
        if disintegrate_at is not None and i >= disintegrate_at:
            # Core shrinks while scattered clusters remain far out
            core = dist <= max(8.0, 0.45 * rad)
            ring = (dist > 0.7 * rad) & (dist <= 1.2 * rad) & (rng.random((ny, nx)) < 0.25)
            mask = core | ring
        else:
            mask = dist <= min(rad, 58.0)
        if edge_clip_from is not None and i >= edge_clip_from:
            mask[:6, 60:68] = True
        tex = rng.integers(50, 210, size=(ny, nx), dtype=np.uint8)
        frames[i, mask] = tex[mask]
    return frames, np.full(t.size, r0_px), np.full(t.size, r0_px)


def run_synthetic_recovery(cfg: dict, out_dir: Path) -> dict:
    """Run multi-seed synthetic parameter recovery, QC, censoring, and leakage tests."""
    seeds = cfg["protocol"]["seeds"]
    n_frames = cfg["synthetic"]["n_frames"]
    t_full = np.arange(n_frames, dtype=float) * cfg["synthetic"]["dt_h"]
    noise_levels = cfg["synthetic"]["noise_levels_rho"]

    cases = [
        {
            "name": "onset_linear_medium",
            "model": "linear",
            "v0": 0.035,
            "t0": 3.0,
            "tau": None,
            "noise": noise_levels["medium"],
            "irregular": False,
        },
        {
            "name": "onset_decel_low",
            "model": "decel",
            "v0": 0.08,
            "t0": 2.0,
            "tau": 8.0,
            "noise": noise_levels["low"],
            "irregular": False,
        },
        {
            "name": "onset_decel_high_noise",
            "model": "decel",
            "v0": 0.06,
            "t0": 4.0,
            "tau": 10.0,
            "noise": noise_levels["high"],
            "irregular": False,
        },
        {
            "name": "irregular_missing_frames",
            "model": "linear",
            "v0": 0.04,
            "t0": 2.5,
            "tau": None,
            "noise": noise_levels["medium"],
            "irregular": True,
        },
        {
            "name": "no_invasion_censored",
            "model": "linear",
            "v0": 0.001,
            "t0": 15.0,
            "tau": None,
            "noise": noise_levels["low"],
            "irregular": False,
        },
        {
            "name": "deliberately_unidentifiable",
            "model": "linear",
            "v0": 0.04,
            "t0": 24.5,
            "tau": None,
            "noise": noise_levels["medium"],
            "irregular": False,
        },
    ]

    records = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for case in cases:
            t = np.delete(t_full, [5, 11, 17]) if case["irregular"] else t_full.copy()
            _ = float(rng.uniform(70.0, 105.0))
            if case["model"] == "linear":
                rho_true = onset_linear_rho(t, np.log(case["v0"]), case["t0"])
            else:
                rho_true = onset_decelerating_rho(
                    t, np.log(case["v0"]), case["t0"], np.log(case["tau"])
                )
            sig = np.full_like(t, case["noise"])
            rho_obs = np.maximum(rho_true + rng.normal(0.0, case["noise"], size=t.size), 0.2)
            fit = fit_onset_model(
                t, rho_obs, sig, horizon_h=float(t_full[-1]), allow_deceleration=True
            )
            t10_true, cens_true, _ = compute_t10_h(
                np.log(case["v0"]),
                case["t0"],
                np.log(case["tau"]) if case["tau"] is not None else None,
                horizon_h=float(t_full[-1]),
            )
            v0_est = float(np.exp(fit.log_v0))
            v0_covered = bool(abs(fit.log_v0 - np.log(case["v0"])) <= 1.96 * fit.sd[0])
            records.append(
                {
                    "seed": int(seed),
                    "case": case["name"],
                    "true_model": case["model"],
                    "selected_model": fit.selected_model,
                    "v0_true": case["v0"],
                    "v0_est": v0_est,
                    "v0_err": v0_est - case["v0"],
                    "v0_covered_95": v0_covered,
                    "t0_true": case["t0"],
                    "t0_est": fit.t0_h,
                    "t10_true": t10_true,
                    "t10_est": fit.t10_h,
                    "t10_censored_true": cens_true,
                    "t10_censored_est": fit.t10_censored,
                    "v0_identifiable": fit.v0_identifiable,
                    "tau_identifiable": fit.tau_identifiable,
                    "converged": fit.converged,
                }
            )

    # Image QC synthetic tests: disintegration vs clipping
    t_img = np.arange(10, dtype=float)
    rho_grow = 1.0 + 0.03 * t_img
    frames_dis, _, _ = _synthetic_disc_series(t_img, 20.0, rho_grow, disintegrate_at=6)
    _, qc_dis = sp.extract_frame_observations(frames_dis, t_img)
    frames_clip, _, _ = _synthetic_disc_series(t_img, 20.0, rho_grow, edge_clip_from=2)
    _, qc_clip = sp.extract_frame_observations(frames_clip, t_img)

    # Future-frame leakage check
    t_leak = np.arange(16, dtype=float)
    rc_a = 80.0 * onset_linear_rho(t_leak, np.log(0.03), 2.0)
    rc_b = rc_a.copy()
    rc_b[9:] *= 2.5
    re_a = 95.0 * onset_linear_rho(t_leak, np.log(0.04), 1.5)
    tw_a = CancerSpheroidTwin(t_leak, rc_a, re_a, seed=0)
    tw_b = CancerSpheroidTwin(t_leak, rc_b, re_a, seed=0)
    res_a = tw_a.step(8)
    res_b = tw_b.step(8)
    leakage_free = bool(np.allclose(res_a["rho_core_mean"], res_b["rho_core_mean"]))

    summary = {
        "n_records": len(records),
        "identifiable_linear_v0_rmse": float(
            np.sqrt(
                np.mean([r["v0_err"] ** 2 for r in records if r["case"] == "onset_linear_medium"])
            )
        ),
        "identifiable_linear_coverage95": float(
            np.mean([r["v0_covered_95"] for r in records if r["case"] == "onset_linear_medium"])
        ),
        "censored_case_detected_rate": float(
            np.mean([r["t10_censored_est"] for r in records if r["case"] == "no_invasion_censored"])
        ),
        "unidentifiable_case_flagged_rate": float(
            np.mean(
                [
                    not r["v0_identifiable"]
                    for r in records
                    if r["case"] == "deliberately_unidentifiable"
                ]
            )
        ),
        "qc_disintegration_category": qc_dis.category,
        "qc_disintegration_usable": qc_dis.usable_for_twin,
        "qc_clipping_category": qc_clip.category,
        "future_leakage_free": leakage_free,
        "records": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "synthetic_recovery.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _load_real_series_table(cfg: dict) -> tuple[dict[tuple[str, str], dict], str]:
    raw_root = ROOT / cfg["protocol"]["raw_data_root"]
    if raw_root.is_dir():
        series_map: dict[tuple[str, str], dict] = {}
        for cond in sp.CONDITIONS:
            if not (raw_root / sp.CONDITIONS[cond]).is_dir():
                continue
            for sid in sp.list_spheroids(raw_root, cond):
                s = sp.load_series(raw_root, cond, sid)
                obs, qc = sp.extract_frame_observations(s.frames, s.t_h, series=s)
                if not qc.usable_for_twin:
                    continue
                series_map[(cond, sid)] = {
                    "t_h": s.t_h,
                    "r_core_px": np.array([o.r_core_px for o in obs]),
                    "r_extent_px": np.array([o.r_extent90_px for o in obs]),
                    "sigma_core_px": np.array([o.sigma_core_px for o in obs]),
                    "sigma_extent_px": np.array([o.sigma_extent_px for o in obs]),
                    "extent_censored": np.array([o.extent_censored for o in obs]),
                    "qc_category": qc.category,
                }
        return series_map, "raw_images"

    # Fallback to verified extracted CSV in repository
    csv_path = ROOT / cfg["protocol"]["fallback_csv"]
    by_key: dict[tuple[str, str], dict] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            key = (row["condition"], row["spheroid"])
            entry = by_key.setdefault(key, {})
            t_cols = [c for c in row if c.startswith("t") and c.endswith("h")]
            vals = np.array([float(row[c]) for c in t_cols], dtype=float)
            entry[row["observable"]] = vals
            entry[f"{row['observable']}_accepted"] = row["accepted"] == "True"
            entry[f"{row['observable']}_reason"] = row["qc_reason"]
            entry["t_h"] = np.arange(len(t_cols), dtype=float)
    series_map = {}
    for key, val in by_key.items():
        if "effective" not in val or "extent" not in val:
            continue
        qc = sp.classify_series_qc(val["effective"], val["extent"])
        if not qc.usable_for_twin:
            continue
        series_map[key] = {
            "t_h": val["t_h"],
            "r_core_px": val["effective"],
            "r_extent_px": val["extent"],
            "sigma_core_px": None,
            "sigma_extent_px": None,
            "extent_censored": np.zeros(val["t_h"].size, dtype=bool),
            "qc_category": qc.category,
        }
    return series_map, "extracted_csv_fallback_raw_images_unavailable"


def run_real_evaluation(cfg: dict, out_dir: Path) -> dict:
    """Run leave-one-spheroid-out sequential evaluation across all 9 baselines."""
    series_map, data_source = _load_real_series_table(cfg)
    origins = [int(o) for o in cfg["evaluation"]["origins_frames"]]
    short_h = set(cfg["evaluation"]["horizons_h"]["short"])
    long_h = set(cfg["evaluation"]["horizons_h"]["long"])

    # Build full-series training summaries (only used for training folds, never held-out)
    fit_summaries: dict[tuple[str, str], SpheroidSummaryRecord] = {}
    for (cond, sid), dat in series_map.items():
        rho_c = dat["r_core_px"] / dat["r_core_px"][0]
        sig_c = None if dat["sigma_core_px"] is None else dat["sigma_core_px"] / dat["r_core_px"][0]
        f = fit_onset_model(dat["t_h"], rho_c, sig_c, horizon_h=float(dat["t_h"][-1]))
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
        )

    per_eval_rows = []
    for (cond, sid), dat in sorted(series_map.items()):
        t = dat["t_h"]
        rc = dat["r_core_px"]
        re = dat["r_extent_px"]
        rho_c = rc / rc[0]
        train_keys = [k for k in series_map if k != (cond, sid)]
        same_cond_keys = [k for k in train_keys if k[0] == cond]
        cond_model = fit_condition_response(
            [fit_summaries[k] for k in train_keys],
            ridge_alpha=cfg["hierarchical"]["ridge_alpha"],
        )
        prior_mean, prior_sd = cond_model.prior_for_treatment(cond)

        # Historical repo priors (same-condition, training-only)
        repo_priors = {}
        for mname in ("constant", "decelerating", "diffusive"):
            if len(same_cond_keys) >= 2:
                phis = np.stack(
                    [
                        fit_curve(series_map[k]["r_core_px"], series_map[k]["t_h"], model=mname)
                        for k in same_cond_keys
                    ]
                )
                repo_priors[mname] = phis.mean(axis=0)
            else:
                repo_priors[mname] = fit_curve(rc[:6], t[:6], model=mname)

        twin = CancerSpheroidTwin(
            t,
            rc,
            re,
            sigma_core_px=dat["sigma_core_px"],
            sigma_extent_px=dat["sigma_extent_px"],
            extent_censored=dat["extent_censored"],
            prior_mean=prior_mean,
            prior_sd=prior_sd,
            n_posterior_draws=cfg["kinetics"]["n_posterior_draws"],
            seed=cfg["protocol"]["seeds"][0],
        )

        for k0 in origins:
            if k0 >= t.size - 1:
                continue
            twin_rec = twin.step(k0)
            t_fut = t[k0 + 1 :]
            rho_fut = rho_c[k0 + 1 :]
            horizons = (t_fut - t[k0]).astype(int)

            # 1. persistence
            p_pers = np.full(t_fut.size, rho_c[k0])
            # 2. linear last window (3 frames)
            w0 = max(0, k0 - 2)
            slope = float(np.polyfit(t[w0 : k0 + 1], rho_c[w0 : k0 + 1], 1)[0])
            p_lin_win = rho_c[k0] + slope * (t_fut - t[k0])
            # 3-5. repo baselines (normalized by r0)
            p_repo = {
                f"repo_{mname}": anchored_forecast(
                    rc[k0], t[k0], repo_priors[mname], t_fut, model=mname
                )[0]
                / rc[0]
                for mname in ("constant", "decelerating", "diffusive")
            }
            # 6-7. onset_linear and onset_decelerating (origin-only, no prior)
            sig_c_obs = (
                None if dat["sigma_core_px"] is None else dat["sigma_core_px"][: k0 + 1] / rc[0]
            )
            f_ol = fit_onset_model(
                t[: k0 + 1], rho_c[: k0 + 1], sig_c_obs, allow_deceleration=False
            )
            p_ol = onset_linear_rho(t_fut, f_ol.log_v0, f_ol.t0_h)
            f_od = fit_onset_model(
                t[: k0 + 1],
                rho_c[: k0 + 1],
                sig_c_obs,
                allow_deceleration=True,
                min_bic_improvement=-1e9,
            )
            if f_od.log_tau_dec is not None:
                p_od = onset_decelerating_rho(t_fut, f_od.log_v0, f_od.t0_h, f_od.log_tau_dec)
            else:
                p_od = onset_linear_rho(t_fut, f_od.log_v0, f_od.t0_h)
            # 8. pooled condition prior (no per-spheroid online update)
            p_prior = onset_linear_rho(t_fut, prior_mean[0], prior_mean[1])
            # 9. sequential CSIDT
            p_twin = np.asarray(twin_rec["rho_core_mean"], dtype=float)
            lo_twin = np.asarray(twin_rec["rho_core_lo90"], dtype=float)
            hi_twin = np.asarray(twin_rec["rho_core_hi90"], dtype=float)

            preds = {
                "persistence": p_pers,
                "linear_last_window": p_lin_win,
                **p_repo,
                "onset_linear": p_ol,
                "onset_decelerating": p_od,
                "pooled_condition_prior": p_prior,
                "sequential_csidt": p_twin,
            }
            for idx_h, h in enumerate(horizons):
                bucket = "short" if h in short_h else ("long" if h in long_h else "extended")
                for mname, pred_arr in preds.items():
                    err = float(pred_arr[idx_h] - rho_fut[idx_h])
                    covered = (
                        bool(lo_twin[idx_h] <= rho_fut[idx_h] <= hi_twin[idx_h])
                        if mname == "sequential_csidt"
                        else None
                    )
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
                            "covered_90": covered,
                        }
                    )

    # Aggregate by method, condition, and horizon_bucket
    methods = cfg["evaluation"]["baselines"]
    by_method = {}
    for m in methods:
        sub = [r for r in per_eval_rows if r["method"] == m]
        by_method[m] = {
            "rmse_rho": float(np.sqrt(np.mean([r["sq_err_rho"] for r in sub]))),
            "mae_rho": float(np.mean([r["abs_err_rho"] for r in sub])),
            "short_rmse_rho": float(
                np.sqrt(np.mean([r["sq_err_rho"] for r in sub if r["horizon_bucket"] == "short"]))
            ),
            "long_rmse_rho": float(
                np.sqrt(np.mean([r["sq_err_rho"] for r in sub if r["horizon_bucket"] == "long"]))
            ),
        }
        if m == "sequential_csidt":
            by_method[m]["coverage90"] = float(np.mean([r["covered_90"] for r in sub]))

    by_condition_method: dict[str, dict[str, dict]] = {}
    for cond in sorted({r["condition"] for r in per_eval_rows}):
        by_condition_method[cond] = {}
        for m in methods:
            sub = [r for r in per_eval_rows if r["condition"] == cond and r["method"] == m]
            by_condition_method[cond][m] = {
                "rmse_rho": float(np.sqrt(np.mean([r["sq_err_rho"] for r in sub]))),
                "mae_rho": float(np.mean([r["abs_err_rho"] for r in sub])),
            }
            if m == "sequential_csidt":
                by_condition_method[cond][m]["coverage90"] = float(
                    np.mean([r["covered_90"] for r in sub])
                )

    # Counterfactual check on full MV3 stratum
    full_cond_model = fit_condition_response(
        list(fit_summaries.values()),
        ridge_alpha=cfg["hierarchical"]["ridge_alpha"],
    )
    cf = counterfactual_compare(full_cond_model, np.arange(26, dtype=float))

    out = {
        "data_source": data_source,
        "n_spheroids_evaluated": len(series_map),
        "spheroid_qc": {f"{k[0]}/{k[1]}": v["qc_category"] for k, v in sorted(series_map.items())},
        "by_method": by_method,
        "by_condition_method": by_condition_method,
        "counterfactual_summary": cf,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "real_evaluation.json").write_text(json.dumps(out, indent=2) + "\n")
    with (out_dir / "real_evaluation_rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_eval_rows[0].keys()))
        w.writeheader()
        w.writerows(per_eval_rows)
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
        print("SYNTHETIC:", json.dumps({k: v for k, v in syn.items() if k != "records"}, indent=2))
    if args.mode in ("real", "all"):
        real = run_real_evaluation(cfg, args.out_dir)
        print("REAL:", json.dumps(real["by_method"], indent=2))


if __name__ == "__main__":
    main()
