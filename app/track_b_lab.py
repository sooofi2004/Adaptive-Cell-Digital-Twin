"""Interactive Track B replay for the MV3 spheroid invasion-front Twin.

The observable is an image-derived radius in pixels, never cell density. Priors
and observation noise are estimated from other accepted spheroids of the same
experimental condition only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from digital_twin.data import spheroids as sp
from digital_twin.spheroid_twin import (
    MODELS,
    CancerSpheroidTwin,
    curve,
    fit_curve,
    run_replay,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/raw/a549_mv3/MV3_collagen_2.4"
ORIGINS = (3, 6, 9, 12, 15)


@st.cache_data(show_spinner=False)
def _load_frames(root: str, condition: str, spheroid: str):
    series = sp.load_series(root, condition, spheroid)
    return np.asarray(series.frames), np.asarray(series.t_h)


@st.cache_data(show_spinner=False)
def _extract_observations(root: str, condition: str, spheroid: str):
    cache_file = ROOT / "data/processed/mv3_raw_observations.json"
    key = f"{condition}/{spheroid}"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text())
        if key in cached:
            qc_d = cached[key]["qc"]
            qc = sp.SeriesQC(
                category=qc_d["category"],
                usable_for_twin=bool(qc_d["usable_for_twin"]),
                reason=str(qc_d["reason"]),
                core_drop_fraction=float(qc_d["core_drop_fraction"]),
                max_drop_frame=qc_d["max_drop_frame"],
                extent_retained_at_drop=None,
                edge_clipped_frames=int(qc_d["edge_clipped_frames"]),
            )
            obs = [sp.FrameObservation(**row) for row in cached[key]["obs"]]
            return obs, qc
    series = sp.load_series(root, condition, spheroid)
    return sp.extract_frame_observations(series.frames, series.t_h, series=series)


@st.cache_data(show_spinner=False)
def _radius_series(root: str, condition: str, spheroid: str, observable: str):
    frames, t_h = _load_frames(root, condition, spheroid)
    obs_list, qc = _extract_observations(root, condition, spheroid)
    radius = (
        np.array([o.r_core_px for o in obs_list], dtype=float)
        if observable == "effective"
        else np.array([o.r_extent90_px for o in obs_list], dtype=float)
    )
    return radius, t_h, qc.usable_for_twin, f"{qc.category}: {qc.reason}"


def _fit_prior(root: str, condition: str, target: str, observable: str, model: str):
    names = sp.list_spheroids(root, condition)
    accepted = []
    rejected = []
    for name in names:
        radius, hours, ok, reason = _radius_series(root, condition, name, observable)
        if ok and name != target:
            accepted.append((name, radius, hours))
        elif not ok:
            rejected.append((name, reason))
    if len(accepted) < 2:
        raise ValueError(
            f"Only {len(accepted)} other spheroids passed quality control; "
            "at least two are required for a same-condition prior."
        )
    fits = np.stack([fit_curve(r, t, model=model) for _, r, t in accepted])
    residuals = np.concatenate(
        [
            r - curve(float(r[0]), phi, t, model=model)[0]
            for (_, r, t), phi in zip(accepted, fits, strict=True)
        ]
    )
    prior_mean = fits.mean(axis=0)
    prior_sd = np.maximum(fits.std(axis=0, ddof=1), np.array([0.2, 0.5]))
    obs_sd = max(float(np.std(residuals)), 0.25)
    return prior_mean, prior_sd, obs_sd, [name for name, _, _ in accepted], rejected


def render_track_b_lab() -> None:
    st.header("Track B · MV3 spheroid invasion")
    st.caption(
        "Independent front-radius Twin. Bright-field texture is converted to an "
        "effective or extent radius in pixels; it is not cell density."
    )
    if not DATA_ROOT.exists():
        st.info(
            "The MV3 image archive is not present in this checkout. From the repository "
            "root run python scripts/download_datasets.py a549_mv3 (about 0.85 GB, "
            "CC BY 4.0), then reopen this tab."
        )
        st.markdown(
            "Available data in this release: longitudinal MV3 spheroids in 2.4 mg/mL "
            "collagen (26 hourly frames). A549 raw time-lapse images are not included "
            "in this release."
        )
        return

    c1, c2, c3 = st.columns(3)
    condition = c1.selectbox(
        "Experimental condition",
        list(sp.CONDITIONS),
        format_func=lambda key: {
            "control": "Control",
            "mmp_inhibitor": "MMP inhibitor",
            "tgf_beta": "TGF-β",
        }[key],
        key="track_b_condition",
    )
    condition_dir = DATA_ROOT / sp.CONDITIONS[condition]
    if not condition_dir.exists():
        st.warning(f"No extracted MV3 images were found for condition: {condition}.")
        return
    names = sp.list_spheroids(DATA_ROOT, condition)
    if not names:
        st.warning("No spheroid folders were found in this condition.")
        return

    spheroid = c2.selectbox("Spheroid", names, key="track_b_spheroid")
    observable = c3.selectbox(
        "Image-derived observable",
        ["effective", "extent"],
        format_func=lambda value: (
            "Connected effective radius" if value == "effective" else "90% texture extent radius"
        ),
        key="track_b_observable",
    )
    model = st.selectbox(
        "Front dynamics",
        MODELS,
        index=2,
        format_func=lambda value: {
            "constant": "Constant-speed front (baseline)",
            "decelerating": "Phenomenological decelerating front",
            "diffusive": "Diffusive Fisher–KPP limit",
        }[value],
        key="track_b_model",
    )
    c1, c2 = st.columns(2)
    members = c1.select_slider(
        "EnKF ensemble size",
        options=[100, 200, 300, 500],
        value=200,
        key="track_b_members",
    )
    seed = c2.number_input(
        "Replay seed",
        min_value=0,
        max_value=9999,
        value=7,
        step=1,
        key="track_b_seed",
    )

    radius, hours, accepted, reason = _radius_series(
        str(DATA_ROOT), condition, spheroid, observable
    )
    if not accepted:
        st.error(
            f"This series failed the segmentation quality gate: {reason}. "
            "Choose another spheroid or the extent-radius observable."
        )
        return
    if len(radius) < 8:
        st.warning("The selected time series is too short for the registered origins.")
        return

    try:
        prior_mean, prior_sd, obs_sd, training_ids, rejected = _fit_prior(
            str(DATA_ROOT), condition, spheroid, observable, model
        )
    except ValueError as exc:
        st.warning(str(exc))
        return

    origins = [origin for origin in ORIGINS if origin < len(radius) - 1]
    origin = st.selectbox(
        "Forecast origin",
        origins,
        index=min(3, len(origins) - 1),
        format_func=lambda index: f"{hours[index]:.0f} h ({index} hourly frames)",
        key="track_b_origin",
    )
    signature = (condition, spheroid, observable, model, int(origin), int(members), int(seed))
    run = st.button("Run MV3 front Twin", type="primary", key="track_b_run")
    if run:
        with st.spinner("Assimilating revealed spheroid radii and forecasting..."):
            result = run_replay(
                radius,
                hours,
                origins,
                prior_mean,
                prior_sd,
                obs_sd,
                n_members=int(members),
                seed=int(seed),
                model=model,
            )
            st.session_state["track_b_result"] = {
                "signature": signature,
                "result": result,
                "prior_mean": prior_mean,
                "prior_sd": prior_sd,
                "obs_sd": obs_sd,
                "training_ids": training_ids,
                "rejected": rejected,
                "radius": radius,
                "hours": hours,
                "origin": int(origin),
            }

    saved = st.session_state.get("track_b_result")
    if saved is None or saved["signature"] != signature:
        st.caption(
            f"Selected series: {len(radius)} hourly frames; initial radius "
            f"{radius[0]:.1f} px. Prior is built from {len(training_ids)} other "
            "quality-controlled spheroids in this same condition."
        )
        return

    result = saved["result"]
    origin_result = result["origins"][int(origin)]
    future_hours = np.asarray(origin_result["future_hours"], dtype=float)
    truth = np.asarray(origin_result["truth_px"], dtype=float)
    forecasts = origin_result["forecast_px"]
    n_history = int(origin) + 1
    full_horizon = len(future_hours)
    chart = {
        "Observed history": np.concatenate(
            [
                saved["radius"][:n_history],
                np.full(full_horizon, np.nan),
            ]
        ),
        "Actual future · retrospective score only": np.concatenate(
            [
                np.full(n_history, np.nan),
                truth,
            ]
        ),
    }
    for method, prediction in forecasts.items():
        chart[method.capitalize()] = np.concatenate(
            [
                np.full(n_history, np.nan),
                np.asarray(prediction, dtype=float),
            ]
        )
    chart["Twin lower 90%"] = np.concatenate(
        [
            np.full(n_history, np.nan),
            np.asarray(origin_result["twin_lower90_px"], dtype=float),
        ]
    )
    chart["Twin upper 90%"] = np.concatenate(
        [
            np.full(n_history, np.nan),
            np.asarray(origin_result["twin_upper90_px"], dtype=float),
        ]
    )
    index = np.concatenate([saved["hours"][:n_history], future_hours])
    forecast_df = pd.DataFrame(chart, index=pd.Index(index, name="time_h"))

    c1, c2, c3 = st.columns(3)
    c1.metric("Observed radius at origin", f"{radius[int(origin)]:.1f} px")
    c2.metric("Twin 90% interval coverage", f"{origin_result['twin_coverage90']:.1%}")
    c3.metric("Training spheroids in prior", str(len(saved["training_ids"])))
    st.subheader("Front-radius forecast")
    st.line_chart(forecast_df)

    errors = {
        method.capitalize(): float(np.mean(origin_result[method]))
        for method in ("persistence", "linear", "offline", "twin")
    }
    st.subheader("Mean absolute forecast error")
    st.caption("Error is normalised by the initial radius R₀; lower is better.")
    st.bar_chart(pd.DataFrame.from_dict(errors, orient="index", columns=["MAE / R₀"]))

    st.subheader("EnKF parameter trajectory")
    parameter_records = [item for item in result["params"] if int(item["frame"]) <= int(origin)]
    phi_mean = np.asarray([item["mean"] for item in parameter_records], dtype=float)
    phi_sd = np.asarray([item["sd"] for item in parameter_records], dtype=float)
    frame_index = np.asarray([item["frame"] for item in parameter_records], dtype=int)
    if model == "constant":
        values = {
            "Front speed c (px/h)": np.exp(phi_mean[:, 0]),
            "Onset time (h)": phi_mean[:, 1],
            "Front speed lower 90%": np.exp(phi_mean[:, 0] - 1.6448536 * phi_sd[:, 0]),
            "Front speed upper 90%": np.exp(phi_mean[:, 0] + 1.6448536 * phi_sd[:, 0]),
            "Onset time lower 90%": phi_mean[:, 1] - 1.6448536 * phi_sd[:, 1],
            "Onset time upper 90%": phi_mean[:, 1] + 1.6448536 * phi_sd[:, 1],
        }
    elif model == "decelerating":
        values = {
            "Initial speed c (px/h)": np.exp(phi_mean[:, 0]),
            "Decay time τ (h)": np.exp(phi_mean[:, 1]),
            "Speed lower 90%": np.exp(phi_mean[:, 0] - 1.6448536 * phi_sd[:, 0]),
            "Speed upper 90%": np.exp(phi_mean[:, 0] + 1.6448536 * phi_sd[:, 0]),
            "Decay time lower 90%": np.exp(phi_mean[:, 1] - 1.6448536 * phi_sd[:, 1]),
            "Decay time upper 90%": np.exp(phi_mean[:, 1] + 1.6448536 * phi_sd[:, 1]),
        }
    else:
        values = {
            "Effective motility D (px²/h)": np.exp(phi_mean[:, 0]),
            "Initial spread scale a (px)": np.exp(phi_mean[:, 1]),
            "D lower 90%": np.exp(phi_mean[:, 0] - 1.6448536 * phi_sd[:, 0]),
            "D upper 90%": np.exp(phi_mean[:, 0] + 1.6448536 * phi_sd[:, 0]),
            "Scale lower 90%": np.exp(phi_mean[:, 1] - 1.6448536 * phi_sd[:, 1]),
            "Scale upper 90%": np.exp(phi_mean[:, 1] + 1.6448536 * phi_sd[:, 1]),
        }
    parameter_df = pd.DataFrame(values, index=pd.Index(hours[frame_index], name="time_h"))
    st.line_chart(parameter_df)
    st.caption(
        "The parameter bounds are approximate 90% ensemble intervals in the model's "
        "transformed parameter coordinates; the interval is not a calibrated "
        "experiment-level coverage guarantee."
    )

    st.caption(
        f"Observation-noise SD estimated from training spheroids: {obs_sd:.2f} px. "
        f"Training spheroids: {', '.join(training_ids)}."
    )
    if rejected:
        with st.expander(f"{len(rejected)} rejected training series"):
            st.write({name: why for name, why in rejected})
    st.warning(
        "This is a retrospective in-vitro image replay. The model observes one radius "
        "per hour, not a cell-density field; pixel size is not calibrated in the dataset. "
        "MMP-inhibitor and TGF-β conditions are experimental labels, not clinical "
        "treatment-response predictions."
    )

    with st.expander(
        "Phase 12 · CSIDT Hybrid Phenotype, QC, Baselines & JSON Export", expanded=False
    ):
        st.caption(
            "Retrospective in-vitro spheroid invasion research (MV3, 2.4 mg/mL collagen, "
            "doi:10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c); units are px, h, and h⁻¹. "
            "Not clinical or patient-specific."
        )
        frames, t_h = _load_frames(str(DATA_ROOT), condition, spheroid)
        obs_list, qc_info = _extract_observations(str(DATA_ROOT), condition, spheroid)
        k_sel = int(origin)
        occ_mask = sp.occupied_mask(frames[k_sel])
        tex_mask = sp.textured(frames[k_sel])
        overlay = np.stack([frames[k_sel]] * 3, axis=-1)
        overlay[tex_mask, 1] = np.clip(overlay[tex_mask, 1].astype(int) + 45, 0, 255).astype(
            np.uint8
        )
        overlay[occ_mask, 0] = np.clip(overlay[occ_mask, 0].astype(int) + 60, 0, 255).astype(
            np.uint8
        )
        st.image(
            overlay,
            caption=(
                f"Frame {k_sel} ({t_h[k_sel]:.0f} h) — red: core mask, "
                f"green: texture extent | QC: {qc_info.category} ({qc_info.reason})"
            ),
            use_container_width=True,
        )
        rc_arr = np.array([o.r_core_px for o in obs_list])
        re_arr = np.array([o.r_extent90_px for o in obs_list])
        sc_arr = np.array([o.sigma_core_px for o in obs_list])
        se_arr = np.array([o.sigma_extent_px for o in obs_list])
        cens_arr = np.array([o.extent_censored for o in obs_list])
        obs_df = pd.DataFrame(
            {
                "Core R_core (px)": rc_arr[: k_sel + 1],
                "Extent R_extent90 (px)": re_arr[: k_sel + 1],
                "DispersionGap log(rho_ext/rho_core)": [
                    o.dispersion_gap for o in obs_list[: k_sel + 1]
                ],
            },
            index=pd.Index(t_h[: k_sel + 1], name="time_h"),
        )
        st.line_chart(obs_df)

        csidt = CancerSpheroidTwin(
            t_h,
            rc_arr,
            re_arr,
            sigma_core_px=sc_arr,
            sigma_extent_px=se_arr,
            extent_censored=cens_arr,
            use_hybrid_regime=True,
            seed=int(seed),
        )
        csidt_rec = csidt.step(k_sel)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Phenotype regime", csidt_rec["regime"])
        m2.metric(
            "v0 (h⁻¹)",
            f"{csidt_rec['v0_per_h']:.4f}" if csidt_rec["v0_identifiable"] else "unidentifiable",
        )
        m3.metric(
            "t10_h (h)", "censored" if csidt_rec["t10_censored"] else f"{csidt_rec['t10_h']:.2f}"
        )
        m4.metric(
            "tau_dec_h (h)",
            f"{csidt_rec['tau_dec_h']:.1f}"
            if csidt_rec["tau_identifiable"]
            else ("prior-supported" if csidt_rec["prior_supported_tau"] else "not identified"),
        )
        st.caption(
            f"Identifiability flags — v0: {csidt_rec['v0_identifiable']}, "
            f"tau: {csidt_rec['tau_identifiable']}, "
            f"disintegration: {csidt_rec['dis_identifiable']} | "
            f"Intervals: raw uncalibrated (conformal_scale={csidt_rec['conformal_scale']:.2f})."
        )
        if csidt_rec["future_t_h"]:
            fc_df = pd.DataFrame(
                {
                    "Core rho_core mean": csidt_rec["rho_core_mean"],
                    "Raw 90% lo": csidt_rec["raw_rho_core_lo90"],
                    "Raw 90% hi": csidt_rec["raw_rho_core_hi90"],
                    "Extent rho_extent mean": csidt_rec["rho_extent_mean"],
                },
                index=pd.Index(csidt_rec["future_t_h"], name="future_time_h"),
            )
            st.line_chart(fc_df)

        eval_path = ROOT / "reports/experiments/phase12/real_evaluation.json"
        if eval_path.is_file():
            ev = json.loads(eval_path.read_text())
            promo = ev["promotion_decision"]
            st.markdown(
                f"**Phase 12 held-out benchmark (`{ev['data_source']}`):** "
                f"strongest baseline `{promo['strongest_existing_baseline']}` "
                f"(spheroid RMSE `{promo['strongest_baseline_spheroid_rmse']:.4f}`) vs "
                f"`sequential_csidt` (`{promo['sequential_csidt_spheroid_rmse']:.4f}`, "
                f"raw 90% cov `{promo['sequential_csidt_raw_coverage90']:.1%}`, "
                f"training-calibrated 90% cov `{promo['sequential_csidt_cal_coverage90']:.1%}`). "
                f"**Promoted:** `{promo['promoted']}` "
                f"(default engine: `{promo['default_forecast_engine']}`)."
            )
            bench_rows = [
                {
                    "Method": m,
                    "Spheroid Mean RMSE": round(v["spheroid_mean_rmse_rho"], 4),
                    "Short RMSE (1-4h)": round(v["short_rmse_rho"], 4),
                    "Long RMSE (5-9h)": round(v["long_rmse_rho"], 4),
                }
                for m, v in ev["by_method"].items()
            ]
            st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

        export_payload = {
            "model_version": "phase12_csidt_v2",
            "scope": "retrospective_in_vitro_research_not_clinical",
            "provenance": {
                "dataset_id": "a549_mv3_spheroids",
                "source_doi": "10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c",
                "data_source": "raw_images_verified_mv3_2.4mg_ml",
                "cell_line": "MV3",
                "matrix": "collagen 2.4 mg/mL",
                "treatment": condition,
                "spheroid": spheroid,
                "pixel_size_um": None,
            },
            "qc": {
                "category": qc_info.category,
                "usable_for_twin": qc_info.usable_for_twin,
                "reason": qc_info.reason,
                "edge_clipped_frames": qc_info.edge_clipped_frames,
            },
            "posterior_and_forecast": csidt_rec,
            "observations_up_to_origin": [o.to_dict() for o in obs_list[: k_sel + 1]],
        }
        st.download_button(
            "Export Phase 12 CSIDT JSON record",
            data=json.dumps(export_payload, indent=2),
            file_name=f"csidt_phase12_{condition}_{spheroid}_t{k_sel}h.json",
            mime="application/json",
            key="track_b_csidt_export",
        )


def render_track_c_benchmark() -> None:
    st.header("Track C · PREDICT-GBM retrospective benchmark")
    st.caption(
        "A separate 3-D heterogeneous Fisher–KPP recurrence-pattern benchmark. "
        "It is not sequential MRI assimilation or a clinical treatment recommendation."
    )
    summary_path = ROOT / "reports/experiments/gbm_benchmark_summary.csv"
    if not summary_path.exists():
        st.info(
            "The checked-in aggregate benchmark table is unavailable in this checkout. "
            "See scripts/run_gbm_benchmark.py and the PREDICT-GBM dataset manifest."
        )
        return

    table = pd.read_csv(summary_path)
    st.dataframe(
        table.sort_values("mean", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
    plot = table.set_index("plan")[["mean", "median"]]
    st.bar_chart(plot)
    standard = table.loc[table["plan"] == "standard"]
    if not standard.empty:
        standard_mean = float(standard.iloc[0]["mean"])
        st.metric(
            "Standard-plan mean recurrence coverage",
            f"{standard_mean:.3f}",
            help="Voxel coverage of necrotic/enhancing recurrence, not a clinical outcome.",
        )
    st.markdown(
        "**Why this track is different:** the benchmark has one pre-operative MRI and "
        "one follow-up recurrence segmentation after surgery and therapy. MRI labels are "
        "not cell density, and recurrence labels are used only for retrospective scoring. "
        "The model fits an infiltration length λ = √(D_w/ρ) and compares equal-volume "
        "plans; D and ρ are not separately identifiable from this data design."
    )
    st.warning(
        "The benchmark is retrospective and not clinically validated. It must not be "
        "used to choose an actual patient's surgical or radiotherapy plan."
    )
