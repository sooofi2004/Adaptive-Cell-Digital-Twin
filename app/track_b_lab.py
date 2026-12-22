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

from digital_twin.adaptive_front import AdaptiveDeceleratingTwin, interval_front_velocity
from digital_twin.adaptive_front_selection import select_adaptive_front_hyperparameters
from digital_twin.data import spheroids as sp
from digital_twin.functional_front import (
    functional_population_delta_forecast,
    functional_scenario_envelope,
    functional_support_diagnostics,
    select_functional_front_blend_weight,
)
from digital_twin.spatial_phenotype import (
    SPATIAL_FEATURE_VERSION,
    measure_spatial_phenotypes,
    summarize_spatial_dynamics,
)
from digital_twin.spheroid_parameters import SpheroidSummaryRecord, fit_condition_response
from digital_twin.spheroid_twin import (
    MODELS,
    CancerSpheroidTwin,
    anchored_forecast,
    curve,
    fit_curve,
    fit_hybrid_phenotype,
    run_replay,
)
from digital_twin.texture_occupancy import (
    TEXTURE_FORECAST_METHODS,
    forecast_texture_occupancy,
    measure_texture_occupancy,
    select_texture_forecast_method,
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



@st.cache_data(show_spinner=False)
def _texture_occupancy_series(root: str, condition: str, spheroid: str):
    """Return a cached 2-D texture-occupancy proxy for every frame."""
    frames, t_h = _load_frames(root, condition, spheroid)
    result = measure_texture_occupancy(
        frames,
        margin=10,
        window=7,
        k=3.0,
        k_offsets=(-0.5, 0.0, 0.5),
    )
    return result, t_h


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



@st.cache_data(show_spinner=False)
def _fit_csidt_population_prior(root: str, condition: str, target: str):
    """Fit a same-condition population prior using other spheroids only."""
    records = []
    repo_decelerating_fits = []
    rejected = {}
    for name in sp.list_spheroids(root, condition):
        if name == target:
            continue
        observations, qc = _extract_observations(root, condition, name)
        if not qc.usable_for_twin:
            rejected[name] = f"{qc.category}: {qc.reason}"
            continue
        t_h = np.asarray([o.t_h for o in observations], dtype=float)
        r_core = np.asarray([o.r_core_px for o in observations], dtype=float)
        sigma_core = np.asarray([o.sigma_core_px for o in observations], dtype=float)
        rho_core = r_core / r_core[0]
        sigma_rho = sigma_core / r_core[0]
        phenotype = fit_hybrid_phenotype(
            t_h, rho_core, sigma_rho, horizon_h=float(t_h[-1])
        )
        fit = phenotype.expansion_fit
        repo_decelerating_fits.append(
            fit_curve(r_core, t_h, model="decelerating")
        )
        records.append(
            SpheroidSummaryRecord(
                spheroid_id=name,
                cell_line="MV3",
                matrix_type="collagen",
                treatment=condition,
                experiment_id="unknown_batch",
                log_v0=fit.log_v0,
                t0_h=fit.t0_h,
                t10_h=fit.t10_h,
                t10_censored=fit.t10_censored,
                log_tau_dec=fit.log_tau_dec,
                tau_identifiable=fit.tau_identifiable,
                v0_identifiable=fit.v0_identifiable,
                qc_category=qc.category,
                log_k_dis=phenotype.log_k_dis,
                rho_floor=phenotype.rho_floor,
            )
        )
    if len(records) < 2:
        raise ValueError(
            f"Only {len(records)} other spheroids passed QC; at least two are required "
            "to construct a condition prior."
        )
    population = fit_condition_response(records)
    prior_mean, prior_sd = population.prior_for_treatment(condition)
    tau_mean, tau_sd, has_tau = population.prior_tau_for_treatment(condition)
    log_k, log_k_sd, floor, floor_sd, has_dis = (
        population.prior_disintegration_for_treatment(condition)
    )
    dis_prior = (log_k, log_k_sd, floor, floor_sd) if has_dis else None
    return (
        prior_mean,
        prior_sd,
        tau_mean if has_tau else None,
        tau_sd,
        has_tau,
        dis_prior,
        np.mean(np.stack(repo_decelerating_fits), axis=0),
        [record.spheroid_id for record in records],
        rejected,
        population.batch_confounded,
        population.limitation_note,
    )


@st.cache_data(show_spinner=False)
def _fit_adaptive_front_prior(root: str, condition: str, target: str):
    """Fit decelerating-front population parameters from other same-condition spheroids."""
    fitted = []
    accepted = []
    rejected = {}
    for name in sp.list_spheroids(root, condition):
        if name == target:
            continue
        observations, qc = _extract_observations(root, condition, name)
        if not qc.usable_for_twin:
            rejected[name] = f"{qc.category}: {qc.reason}"
            continue
        t_h = np.asarray([o.t_h for o in observations], dtype=float)
        r_core = np.asarray([o.r_core_px for o in observations], dtype=float)
        fitted.append(fit_curve(r_core, t_h, model="decelerating"))
        accepted.append(name)
    if len(fitted) < 2:
        raise ValueError(
            f"Only {len(fitted)} other spheroids passed QC; at least two are required "
            "for the adaptive decelerating population prior."
        )
    values = np.stack(fitted)
    mean = values.mean(axis=0)
    empirical = np.cov(values, rowvar=False, ddof=1)
    diagonal = np.diag(np.maximum(np.diag(empirical), np.array([0.20, 0.35]) ** 2))
    covariance = 0.5 * empirical + 0.5 * diagonal
    covariance += np.diag(
        np.maximum(np.array([0.20, 0.35]) ** 2 - np.diag(covariance), 0.0)
    )
    sd = np.sqrt(np.diag(covariance))
    return mean, sd, covariance, accepted, rejected




@st.cache_data(show_spinner=False)
def _select_adaptive_front_settings(root: str, condition: str, target: str):
    """Select prior strength/blending from other same-condition spheroids only."""
    items = []
    rejected = {}
    for name in sp.list_spheroids(root, condition):
        if name == target:
            continue
        observations, qc = _extract_observations(root, condition, name)
        if not qc.usable_for_twin:
            rejected[name] = f"{qc.category}: {qc.reason}"
            continue
        items.append(
            {
                "condition": condition,
                "spheroid": name,
                "t_h": np.asarray([o.t_h for o in observations], dtype=float),
                "r_core_px": np.asarray([o.r_core_px for o in observations], dtype=float),
                "sigma_core_px": np.asarray([o.sigma_core_px for o in observations], dtype=float),
            }
        )
    if len(items) < 3:
        raise ValueError(
            f"Only {len(items)} other spheroids passed QC; "
            "nested validation requires at least three."
        )
    settings = select_adaptive_front_hyperparameters(
        items,
        [k for k in ORIGINS if 1 <= k < len(items[0]["t_h"]) - 1],
        prior_temperatures=(0.25, 0.5, 1.0),
        adaptive_weights=(0.0, 0.25, 0.5, 0.75, 1.0),
        min_sigma_rho=0.01,
        n_posterior_draws=200,
        seed=7,
    )
    return settings, [item["spheroid"] for item in items], rejected



@st.cache_data(show_spinner=False)
def _select_functional_front_settings(root: str, condition: str, target: str):
    """Select a same-condition functional trajectory blend using other spheroids only."""
    items = []
    rejected = {}
    for name in sp.list_spheroids(root, condition):
        if name == target:
            continue
        observations, qc = _extract_observations(root, condition, name)
        if not qc.usable_for_twin:
            rejected[name] = f"{qc.category}: {qc.reason}"
            continue
        items.append(
            {
                "condition": condition,
                "spheroid": name,
                "t_h": np.asarray([o.t_h for o in observations], dtype=float),
                "r_core_px": np.asarray(
                    [o.r_core_px for o in observations], dtype=float
                ),
            }
        )
    if len(items) < 3:
        raise ValueError(
            f"Only {len(items)} other spheroids passed QC; "
            "nested functional selection requires at least three."
        )
    validation_origins = [
        k for k in (4, 8, 12, 16) if k < len(items[0]["t_h"]) - 1
    ]
    settings = select_functional_front_blend_weight(
        items,
        validation_origins,
        functional_weights=(0.0, 0.25, 0.5, 0.75, 1.0),
    )
    return settings, items, rejected



def _select_texture_forecast_settings(root: str, condition: str, target: str):
    """Select a 2-D texture-occupancy forecast from same-condition spheroids only."""
    items = []
    rejected = {}
    for name in sp.list_spheroids(root, condition):
        if name == target:
            continue
        observations, qc = _extract_observations(root, condition, name)
        if not qc.usable_for_twin:
            rejected[name] = f"{qc.category}: {qc.reason}"
            continue
        texture, hours = _texture_occupancy_series(root, condition, name)
        items.append(
            {
                "condition": condition,
                "spheroid": name,
                "t_h": np.asarray(hours, dtype=float),
                "texture_occupancy": np.asarray(texture["fraction"], dtype=float),
            }
        )
    if len(items) < 3:
        raise ValueError(
            f"Only {len(items)} other spheroids passed QC; "
            "nested texture selection requires at least three."
        )
    origins = [k for k in (3, 6, 9, 12, 15) if k < len(items[0]["t_h"]) - 1]
    settings = select_texture_forecast_method(items, origins)
    return settings, items, rejected

def render_track_b_lab() -> None:
    st.header("Track B · MV3 cancer spheroid digital twin")
    if st.toggle("Online replay with checkpoint and forecast ledger", key="mv3_online"):
        from mv3_replay import render

        render(ROOT)
        return
    st.caption(
        "Sequential Cancer Spheroid Invasion Digital Twin (CSIDT). It estimates the "
        "current phenotype and supported invasion parameters from revealed image frames, "
        "then updates its future forecast. Radii are image-derived pixels, not cell density."
    )
    if not DATA_ROOT.exists():
        st.info(
            "The verified MV3 image archive is not present in this checkout. From the "
            "repository root run python scripts/download_datasets.py a549_mv3 "
            "(approximately 0.85 GB, CC BY 4.0), then reopen this tab."
        )
        return

    c1, c2 = st.columns(2)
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
    spheroid = c2.selectbox("Target spheroid", names, key="track_b_spheroid")

    observations, qc_info = _extract_observations(str(DATA_ROOT), condition, spheroid)
    if not qc_info.usable_for_twin:
        st.error(
            f"This series failed the image QC gate: {qc_info.category}: {qc_info.reason}"
        )
        return
    if len(observations) < 3:
        st.warning("At least three usable frames are required for sequential inference.")
        return

    t_h = np.asarray([o.t_h for o in observations], dtype=float)
    r_core = np.asarray([o.r_core_px for o in observations], dtype=float)
    r_extent = np.asarray([o.r_extent90_px for o in observations], dtype=float)
    sigma_core = np.asarray([o.sigma_core_px for o in observations], dtype=float)
    sigma_extent = np.asarray([o.sigma_extent_px for o in observations], dtype=float)
    extent_censored = np.asarray([o.extent_censored for o in observations], dtype=bool)

    origins = [k for k in ORIGINS if 1 <= k < len(t_h) - 1]
    if not origins:
        st.warning("The selected series is too short for the registered forecast origins.")
        return
    origin = st.selectbox(
        "Current observation origin",
        origins,
        index=min(2, len(origins) - 1),
        format_func=lambda k: f"{t_h[k]:.0f} h ({k + 1} revealed frames)",
        key="track_b_origin",
    )
    seed = int(
        st.number_input(
            "Inference seed",
            min_value=0,
            max_value=9999,
            value=7,
            step=1,
            key="track_b_seed",
        )
    )

    try:
        (
            prior_mean,
            prior_sd,
            tau_prior_mean,
            tau_prior_sd,
            has_tau,
            dis_prior,
            repo_decelerating_prior,
            training_ids,
            rejected,
            batch_confounded,
            prior_limitation,
        ) = _fit_csidt_population_prior(str(DATA_ROOT), condition, spheroid)
    except ValueError as exc:
        st.error(str(exc))
        return

    try:
        (
            adaptive_prior_mean,
            adaptive_prior_sd,
            adaptive_prior_cov,
            adaptive_training_ids,
            adaptive_rejected,
        ) = _fit_adaptive_front_prior(str(DATA_ROOT), condition, spheroid)
    except ValueError as exc:
        st.error(str(exc))
        return

    signature = ("phase13_csidt", condition, spheroid, int(origin), seed)
    if st.button("Run sequential CSIDT", type="primary", key="track_b_run"):
        with st.spinner("Updating the phenotype posterior from revealed images..."):
            twin = CancerSpheroidTwin(
                t_h,
                r_core,
                r_extent,
                sigma_core_px=sigma_core,
                sigma_extent_px=sigma_extent,
                extent_censored=extent_censored,
                prior_mean=prior_mean,
                prior_sd=prior_sd,
                tau_prior_mean=tau_prior_mean,
                tau_prior_sd=tau_prior_sd,
                prefer_decel_prior=has_tau,
                dis_prior=dis_prior,
                calibrated=False,
                use_hybrid_regime=True,
                n_posterior_draws=200,
                seed=seed,
            )
            record = None
            # Replay chronologically but run the posterior fit only at the
            # registered forecast origins. step(k) itself reveals every
            # intermediate frame since the previous origin, so no frame is
            # skipped and no future observation is exposed.
            for frame in origins:
                if frame <= int(origin):
                    record = twin.step(int(frame))
            st.session_state["track_b_result"] = {
                "signature": signature,
                "record": record,
                "history": list(twin.history),
                "feedback_scores": list(twin.feedback_scores),
                "prior_mean": prior_mean.tolist(),
                "prior_sd": prior_sd.tolist(),
                "repo_decelerating_prior": repo_decelerating_prior.tolist(),
                "tau_prior_mean": tau_prior_mean,
                "tau_prior_sd": tau_prior_sd,
                "has_tau": has_tau,
                "training_ids": training_ids,
                "rejected": rejected,
                "batch_confounded": batch_confounded,
                "prior_limitation": prior_limitation,
                "observations": [o.to_dict() for o in observations[: int(origin) + 1]],
                "qc": {
                    "category": qc_info.category,
                    "usable_for_twin": qc_info.usable_for_twin,
                    "reason": qc_info.reason,
                    "edge_clipped_frames": qc_info.edge_clipped_frames,
                },
                "origin": int(origin),
            }

    adaptive_signature = ("adaptive_front", condition, spheroid, int(origin), seed)
    if st.button(
        "Run data-adaptive decelerating Twin",
        key="track_b_adaptive_run",
        help="Estimate a decelerating-front parameter posterior using only revealed frames.",
    ):
        try:
            (
                adaptive_settings,
                adaptive_cv_training_ids,
                adaptive_cv_rejected,
            ) = _select_adaptive_front_settings(str(DATA_ROOT), condition, spheroid)
        except ValueError as exc:
            st.error(f"Nested adaptive forecast selection failed: {exc}")
        else:
            with st.spinner(
                "Selecting training-only settings and updating the parameter posterior..."
            ):
                adaptive_twin = AdaptiveDeceleratingTwin(
                    t_h,
                    r_core,
                    sigma_core_px=sigma_core,
                    prior_log_parameters_px=adaptive_prior_mean,
                    prior_sd_log=adaptive_prior_sd,
                    prior_cov_log=adaptive_prior_cov,
                    prior_temperature=adaptive_settings["selected_prior_temperature"],
                    n_posterior_draws=500,
                    seed=seed,
                )
                adaptive_record = None
                for frame in origins:
                    if frame <= int(origin):
                        adaptive_record = adaptive_twin.step(int(frame))
                st.session_state["track_b_adaptive_result"] = {
                    "signature": adaptive_signature,
                    "record": adaptive_record,
                    "history": list(adaptive_twin.history),
                    "training_ids": adaptive_training_ids,
                    "settings": adaptive_settings,
                    "cv_training_ids": adaptive_cv_training_ids,
                    "cv_rejected": adaptive_cv_rejected,
                }

    adaptive_saved = st.session_state.get("track_b_adaptive_result")
    if adaptive_saved is not None and adaptive_saved["signature"] == adaptive_signature:
        adaptive_record = adaptive_saved["record"]
        st.subheader("Data-adaptive decelerating parameter twin")
        st.caption(
            "This model uses the same decelerating front law as the best historical "
            "Track B baseline, then updates its parameters using the revealed target frames. "
            "All lengths are image pixels; intervals are parameter-posterior intervals only."
        )
        a1, a2, a3, a4 = st.columns(4)
        a1.metric(
            "Normalized invasion rate (h⁻¹)",
            f"{adaptive_record['speed_norm_per_h']:.5f}",
        )
        a2.metric("Deceleration time (h)", f"{adaptive_record['tau_dec_h']:.3f}")
        a3.metric("Rate identifiability", adaptive_record["speed_status"])
        a4.metric("Tau identifiability", adaptive_record["tau_status"])
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Parameter": "Normalized invasion rate",
                        "Estimate": adaptive_record["speed_norm_per_h"],
                        "Unit": "h⁻¹",
                        "Log-scale local SD": adaptive_record["parameter_sd_log"][0],
                        "Status": adaptive_record["speed_status"],
                    },
                    {
                        "Parameter": "Deceleration time",
                        "Estimate": adaptive_record["tau_dec_h"],
                        "Unit": "h",
                        "Log-scale local SD": adaptive_record["parameter_sd_log"][1],
                        "Status": adaptive_record["tau_status"],
                    },
                    {
                        "Parameter": "t₁₀",
                        "Estimate": (
                            adaptive_record["t10_h"]
                            if not adaptive_record["t10_censored"]
                            else "right-censored"
                        ),
                        "Unit": "h",
                        "Log-scale local SD": "derived",
                        "Status": (
                            "DERIVED"
                            if not adaptive_record["t10_censored"]
                            else "RIGHT_CENSORED"
                        ),
                    },
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        if adaptive_record["future_t_h"]:
            adaptive_future = np.asarray(adaptive_record["future_t_h"], dtype=float)
            population_forecast = (
                anchored_forecast(
                    float(r_core[int(origin)]),
                    float(t_h[int(origin)]),
                    adaptive_prior_mean,
                    adaptive_future,
                    model="decelerating",
                )[0]
                / float(r_core[0])
            )
            selected_weight = float(adaptive_saved["settings"]["selected_adaptive_weight"])
            nested_blend = (
                selected_weight * np.asarray(adaptive_record["rho_core_mean"], dtype=float)
                + (1.0 - selected_weight) * population_forecast
            )
            adaptive_df = pd.DataFrame(
                {
                    "Inner-CV selected forecast": nested_blend,
                    "Adaptive twin posterior median": adaptive_record["rho_core_mean"],
                    "Parameter-only lower 90%": adaptive_record["rho_core_parameter_lo90"],
                    "Parameter-only upper 90%": adaptive_record["rho_core_parameter_hi90"],
                    "Training-only decelerating prior": population_forecast,
                },
                index=pd.Index(adaptive_future, name="future_time_h"),
            )
            st.line_chart(adaptive_df)
            st.caption(
                f"Nested training-only selection: prior temperature "
                f"{adaptive_saved['settings']['selected_prior_temperature']:.2f}; "
                f"adaptive forecast weight {selected_weight:.2f}; "
                f"inner-LOO RMSE "
                f"{adaptive_saved['settings']['selected_inner_cv_spheroid_mean_rmse']:.4f}."
            )
        st.caption(
            "The 90% band represents local parameter uncertainty only. It is not a "
            "calibrated predictive interval and does not include independently estimated "
            "process/model discrepancy."
        )
        st.caption(
            "Population-prior spheroids: " + ", ".join(adaptive_saved["training_ids"])
        )
        adaptive_export = {
            "model_version": "adaptive_decelerating_front_v1",
            "source_doi": "10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c",
            "condition": condition,
            "spheroid": spheroid,
            "origin_frame": int(origin),
            "training_spheroids": adaptive_saved["training_ids"],
            "prior_log_parameters_px": adaptive_prior_mean.tolist(),
            "prior_covariance_log": adaptive_prior_cov.tolist(),
            "nested_training_only_settings": adaptive_saved["settings"],
            "nested_cv_training_spheroids": adaptive_saved["cv_training_ids"],
            "estimate_and_forecast": adaptive_record,
            "interval_type": adaptive_record["interval_type"],
        }
        st.download_button(
            "Export adaptive twin result",
            data=json.dumps(adaptive_export, indent=2),
            file_name=f"adaptive_front_{condition}_{spheroid}_t{int(origin)}.json",
            mime="application/json",
            key="track_b_adaptive_export",
        )

    functional_signature = (
        "functional_front_ood",
        condition,
        spheroid,
        int(origin),
    )
    if st.button(
        "Run condition-aware functional Twin",
        key="track_b_functional_run",
        help=(
            "Transfer future trajectory changes from other spheroids of the same "
            "condition, with an out-of-distribution fallback based only on revealed frames."
        ),
    ):
        try:
            functional_settings, functional_items, functional_rejected = (
                _select_functional_front_settings(
                    str(DATA_ROOT), condition, spheroid
                )
            )
            functional_future_t = t_h[int(origin) + 1 :]
            functional_observed_t = t_h[: int(origin) + 1]
            functional_observed_r = r_core[: int(origin) + 1]
            functional_prediction = functional_population_delta_forecast(
                functional_items,
                functional_observed_t,
                functional_observed_r,
                functional_future_t,
            )
            functional_support = functional_support_diagnostics(
                functional_items,
                functional_observed_t,
                functional_observed_r,
            )
            functional_baseline = (
                anchored_forecast(
                    float(r_core[int(origin)]),
                    float(t_h[int(origin)]),
                    repo_decelerating_prior,
                    functional_future_t,
                    model="decelerating",
                )[0]
                / float(r_core[0])
            )
            scenario_envelope = functional_scenario_envelope(
                functional_items,
                functional_observed_t,
                functional_observed_r,
                functional_future_t,
                functional_baseline,
            )
            selected_functional_weight = float(
                functional_settings["selected_functional_weight"]
            )
            effective_functional_weight = (
                selected_functional_weight
                * functional_support["functional_reliability"]
            )
            functional_blend = (
                effective_functional_weight * functional_prediction
                + (1.0 - effective_functional_weight) * functional_baseline
            )
            st.session_state["track_b_functional_result"] = {
                "signature": functional_signature,
                "settings": functional_settings,
                "training_ids": [
                    item["spheroid"] for item in functional_items
                ],
                "rejected": functional_rejected,
                "support": functional_support,
                "selected_functional_weight": selected_functional_weight,
                "effective_functional_weight": effective_functional_weight,
                "future_t_h": functional_future_t.tolist(),
                "functional_prediction": functional_prediction.tolist(),
                "decelerating_baseline": functional_baseline.tolist(),
                "selected_forecast": functional_blend.tolist(),
                "scenario_lower": scenario_envelope["scenario_lower"].tolist(),
                "scenario_upper": scenario_envelope["scenario_upper"].tolist(),
                "maximum_model_disagreement": scenario_envelope[
                    "maximum_model_disagreement"
                ],
                "mean_model_disagreement": scenario_envelope[
                    "mean_model_disagreement"
                ],
                "scenario_interpretation": scenario_envelope["interpretation"],
            }
        except ValueError as exc:
            st.error(f"Functional twin could not run: {exc}")

    functional_saved = st.session_state.get("track_b_functional_result")
    if (
        functional_saved is not None
        and functional_saved["signature"] == functional_signature
    ):
        st.subheader("Condition-aware functional trajectory Twin")
        st.caption(
            "Uses complete trajectories from other quality-controlled spheroids "
            "of the same condition, but uses only the target's revealed prefix. "
            "An empirical support check reduces the functional contribution when "
            "the prefix is unlike the training cohort."
        )
        f1, f2, f3, f4 = st.columns(4)
        f1.metric(
            "Selected functional weight",
            f"{functional_saved['selected_functional_weight']:.2f}",
        )
        f2.metric(
            "Effective weight after OOD check",
            f"{functional_saved['effective_functional_weight']:.2f}",
        )
        f3.metric(
            "Training support ratio",
            f"{functional_saved['support']['functional_support_ratio']:.2f}",
        )
        f4.metric(
            "Max model disagreement (rho)",
            f"{functional_saved['maximum_model_disagreement']:.3f}",
        )
        functional_chart = pd.DataFrame(
            {
                "OOD-aware selected forecast": functional_saved["selected_forecast"],
                "Functional population trajectory": functional_saved[
                    "functional_prediction"
                ],
                "Decelerating population baseline": functional_saved[
                    "decelerating_baseline"
                ],
                "Scenario lower (not calibrated)": functional_saved[
                    "scenario_lower"
                ],
                "Scenario upper (not calibrated)": functional_saved[
                    "scenario_upper"
                ],
            },
            index=pd.Index(
                functional_saved["future_t_h"], name="future_time_h"
            ),
        )
        st.line_chart(functional_chart)
        st.caption(
            f"Nested inner-LOO RMSE: "
            f"{functional_saved['settings']['selected_inner_cv_spheroid_mean_rmse']:.4f}. "
            f"Training spheroids: {', '.join(functional_saved['training_ids'])}."
        )
        st.caption(
            "The lower/upper curves form a training-member and model-disagreement "
            "scenario envelope. It is not a confidence interval, predictive interval, "
            "or conformal guarantee. A large gap between the functional forecast and "
            "the decelerating baseline signals competing future hypotheses."
        )
        functional_export = {
            "model_version": "condition_aware_functional_front_ood_v1",
            "source_doi": "10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c",
            "condition": condition,
            "spheroid": spheroid,
            "origin_frame": int(origin),
            "training_spheroids": functional_saved["training_ids"],
            "nested_training_only_settings": functional_saved["settings"],
            "support_diagnostics": functional_saved["support"],
            "selected_functional_weight": functional_saved[
                "selected_functional_weight"
            ],
            "effective_functional_weight": functional_saved[
                "effective_functional_weight"
            ],
            "future_t_h": functional_saved["future_t_h"],
            "selected_forecast": functional_saved["selected_forecast"],
            "functional_prediction": functional_saved["functional_prediction"],
            "decelerating_baseline": functional_saved["decelerating_baseline"],
            "scenario_lower": functional_saved["scenario_lower"],
            "scenario_upper": functional_saved["scenario_upper"],
            "maximum_model_disagreement_rho": functional_saved[
                "maximum_model_disagreement"
            ],
            "mean_model_disagreement_rho": functional_saved[
                "mean_model_disagreement"
            ],
            "interval_type": functional_saved["scenario_interpretation"],
        }
        st.download_button(
            "Export functional twin result",
            data=json.dumps(functional_export, indent=2),
            file_name=f"functional_front_{condition}_{spheroid}_t{int(origin)}.json",
            mime="application/json",
            key="track_b_functional_export",
        )

    texture_signature = ("texture_occupancy_v1", condition, spheroid, int(origin))
    if st.button(
        "Run image-occupancy phenotype forecast",
        key="track_b_texture_run",
        help=(
            "Forecast the 2-D fraction of image pixels classified as textured. "
            "This is not a direct cell-density measurement."
        ),
    ):
        try:
            texture_settings, texture_items, texture_rejected = (
                _select_texture_forecast_settings(str(DATA_ROOT), condition, spheroid)
            )
            target_texture, _ = _texture_occupancy_series(
                str(DATA_ROOT), condition, spheroid
            )
            target_fraction = np.asarray(target_texture["fraction"], dtype=float)
            target_sensitivity = np.asarray(
                target_texture["threshold_sensitivity_sd"], dtype=float
            )
            future_texture_t = np.asarray(t_h[int(origin) + 1 :], dtype=float)
            observed_texture_t = np.asarray(t_h[: int(origin) + 1], dtype=float)
            observed_fraction = target_fraction[: int(origin) + 1]
            method_predictions = {
                method: forecast_texture_occupancy(
                    texture_items,
                    observed_texture_t,
                    observed_fraction,
                    future_texture_t,
                    method=method,
                )
                for method in TEXTURE_FORECAST_METHODS
            }
            selected_method = texture_settings["selected_method"]
            prediction_stack = np.stack(
                [method_predictions[method] for method in TEXTURE_FORECAST_METHODS],
                axis=0,
            )
            st.session_state["track_b_texture_result"] = {
                "signature": texture_signature,
                "settings": texture_settings,
                "training_ids": [item["spheroid"] for item in texture_items],
                "rejected": texture_rejected,
                "selected_method": selected_method,
                "future_t_h": future_texture_t.tolist(),
                "observed_t_h": observed_texture_t.tolist(),
                "observed_fraction": observed_fraction.tolist(),
                "threshold_sensitivity_sd": target_sensitivity[: int(origin) + 1].tolist(),
                "method_predictions": {
                    method: values.tolist() for method, values in method_predictions.items()
                },
                "scenario_lower": np.min(prediction_stack, axis=0).tolist(),
                "scenario_upper": np.max(prediction_stack, axis=0).tolist(),
                "interpretation": "2d_texture_positive_pixel_fraction_not_cell_density",
            }
        except ValueError as exc:
            st.error(f"Texture-occupancy forecast could not run: {exc}")

    texture_saved = st.session_state.get("track_b_texture_result")
    if texture_saved is not None and texture_saved["signature"] == texture_signature:
        st.subheader("Image-texture occupancy forecast")
        st.caption(
            "This is a second predicted phenotype output alongside the core-radius front. "
            "It is the fraction of valid 2-D image pixels classified as textured by the "
            "bright-field adapter. It is not cell count, cell density, or 3-D volume fraction."
        )
        t1, t2, t3, t4 = st.columns(4)
        t1.metric(
            "Observed texture occupancy",
            f"{texture_saved['observed_fraction'][-1]:.2%}",
        )
        t2.metric("Nested-LOO selected model", texture_saved["selected_method"])
        t3.metric(
            "Inner-LOO RMSE",
            f"{texture_saved['settings']['selected_inner_cv_spheroid_mean_rmse']:.4f}",
        )
        t4.metric("Same-condition training spheroids", str(len(texture_saved["training_ids"])))

        prefix_t = np.asarray(texture_saved["observed_t_h"], dtype=float)
        future_t = np.asarray(texture_saved["future_t_h"], dtype=float)
        full_t = np.concatenate([prefix_t, future_t])
        observed_line = np.concatenate([
            np.asarray(texture_saved["observed_fraction"], dtype=float),
            np.full(future_t.size, np.nan),
        ])
        chart_data = {"Observed prefix": observed_line}
        for method in TEXTURE_FORECAST_METHODS:
            chart_data[method.replace("_", " ")] = np.concatenate([
                np.full(prefix_t.size, np.nan),
                np.asarray(texture_saved["method_predictions"][method], dtype=float),
            ])
        lower_line = np.concatenate([
            np.full(prefix_t.size, np.nan),
            np.asarray(texture_saved["scenario_lower"], dtype=float),
        ])
        upper_line = np.concatenate([
            np.full(prefix_t.size, np.nan),
            np.asarray(texture_saved["scenario_upper"], dtype=float),
        ])
        chart_data["Candidate-model lower (not calibrated)"] = lower_line
        chart_data["Candidate-model upper (not calibrated)"] = upper_line
        st.line_chart(pd.DataFrame(chart_data, index=pd.Index(full_t, name="time_h")))
        st.caption(
            "The minimum/maximum of three forecast families is a model-scenario envelope, "
            "not a confidence or prediction interval. Threshold sensitivity SD at the latest "
            f"observed frame: {texture_saved['threshold_sensitivity_sd'][-1]:.4f}. "
            "This sensitivity value measures segmentation-threshold dependence only."
        )
        texture_export = {
            "model_version": "texture_occupancy_proxy_v1",
            "source_doi": "10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c",
            "condition": condition,
            "spheroid": spheroid,
            "origin_frame": int(origin),
            "observable": "texture_positive_pixel_fraction",
            "observable_interpretation": texture_saved["interpretation"],
            "training_spheroids": texture_saved["training_ids"],
            "nested_training_only_selection": texture_saved["settings"],
            "observed_t_h": texture_saved["observed_t_h"],
            "observed_fraction": texture_saved["observed_fraction"],
            "future_t_h": texture_saved["future_t_h"],
            "selected_method": texture_saved["selected_method"],
            "method_predictions": texture_saved["method_predictions"],
            "scenario_lower_not_calibrated": texture_saved["scenario_lower"],
            "scenario_upper_not_calibrated": texture_saved["scenario_upper"],
            "threshold_sensitivity_sd": texture_saved["threshold_sensitivity_sd"],
        }
        st.download_button(
            "Export image-occupancy forecast",
            data=json.dumps(texture_export, indent=2),
            file_name=f"texture_occupancy_{condition}_{spheroid}_t{int(origin)}.json",
            mime="application/json",
            key="track_b_texture_export",
        )


    spatial_signature = (SPATIAL_FEATURE_VERSION, condition, spheroid, int(origin))
    if st.button(
        "Run spatial phenotype and temporal dynamics",
        key="track_b_spatial_run",
        help=(
            "Extract shape and directional texture descriptors, then compute velocity, "
            "acceleration, and prefix-only slope-change diagnostics."
        ),
    ):
        try:
            prefix_frames, prefix_times = _load_frames(str(DATA_ROOT), condition, spheroid)
            prefix_frames = prefix_frames[: int(origin) + 1]
            prefix_times = np.asarray(prefix_times[: int(origin) + 1], dtype=float)
            spatial = measure_spatial_phenotypes(
                prefix_frames,
                prefix_times,
                margin=10,
                window=7,
                k=3.0,
                k_offsets=(-0.5, 0.0, 0.5),
                n_angular_sectors=12,
            )
            dynamics = summarize_spatial_dynamics(
                prefix_times,
                spatial["features"],
                origin_index=int(origin),
                min_segment=4,
                bic_margin=6.0,
                edge_censored=spatial["frame_edge_clipped"],
            )
            st.session_state["track_b_spatial_result"] = {
                "signature": spatial_signature,
                "spatial": spatial,
                "dynamics": dynamics,
            }
        except (ValueError, FloatingPointError) as exc:
            st.error(f"Spatial phenotype analysis could not run: {exc}")

    spatial_saved = st.session_state.get("track_b_spatial_result")
    if spatial_saved is not None and spatial_saved["signature"] == spatial_signature:
        spatial = spatial_saved["spatial"]
        dynamics = spatial_saved["dynamics"]
        features = spatial["features"]
        st.subheader("Stage 1 · Spatial phenotype")
        st.caption(
            "The centre and radial scale are fixed from frame 0. The outputs describe "
            "2-D bright-field shape and texture distribution; they are not cell counts, "
            "cell density, single-cell migration, or 3-D morphology."
        )

        def _metric_text(value: float, fmt: str = ".3f") -> str:
            return format(float(value), fmt) if np.isfinite(value) else "not estimable"

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Core circularity", _metric_text(features["core_circularity"][-1]))
        s2.metric("Core solidity", _metric_text(features["core_solidity"][-1]))
        s3.metric("Core aspect ratio", _metric_text(features["core_aspect_ratio"][-1]))
        s4.metric("Eccentricity", _metric_text(features["core_eccentricity"][-1]))
        s5, s6, s7, s8 = st.columns(4)
        s5.metric(
            "Angular anisotropy CV",
            _metric_text(features["angular_occupancy_cv"][-1]),
        )
        s6.metric(
            "Front roughness CV",
            _metric_text(features["front_roughness_cv"][-1]),
        )
        s7.metric(
            "Dispersed texture fraction",
            f"{float(features['dispersed_texture_fraction'][-1]):.2%}",
        )
        s8.metric(
            "Detached components",
            str(int(round(float(features["detached_components_count"][-1])))),
        )
        s9, s10 = st.columns(2)
        s9.metric(
            "Invasion burden / core area",
            _metric_text(features["invasion_burden_ratio"][-1]),
        )
        directional_summary = dynamics.get("directional_front", {})
        latest_directionality = (
            directional_summary.get("directionality_index", [float("nan")])[-1]
            if directional_summary.get("directionality_index")
            else float("nan")
        )
        s10.metric("Latest front directionality", _metric_text(latest_directionality))
        s11, s12 = st.columns(2)
        s11.metric(
            "Dispersed texture area (px²)",
            _metric_text(features["dispersed_texture_area_px2"][-1], ".0f"),
        )
        latest_p = directional_summary.get("directionality_permutation_p") or [float("nan")]
        s12.metric("Directionality permutation p", _metric_text(latest_p[-1]))
        flags = []
        if not spatial["invasion_burden_denominator_ok"][-1]:
            flags.append(
                "the connected core is below a quarter of its frame-0 area, so the burden "
                "ratio mainly reflects core loss"
            )
        if spatial["frame_edge_clipped"][-1]:
            flags.append("the field of view truncates this frame (edge-censored)")
        status = directional_summary.get("directionality_status") or ["ok"]
        if status[-1] != "ok":
            flags.append(f"front directionality: {status[-1].replace('_', ' ')}")
        elif directional_summary["subpixel_motion"][-1]:
            flags.append("the last front displacement is below one pixel in every measured sector")
        if flags:
            st.warning("Validity flags at the current origin: " + "; ".join(flags) + ".")
        st.caption(
            "Directionality weights outward sector velocities only, so noise alone gives a "
            "non-zero index. A small permutation p means the sectors are not randomly "
            "ordered; it does not correct for correlated neighbouring sectors or for "
            "testing many intervals."
        )

        shape_df = pd.DataFrame(
            {
                "Core circularity": features["core_circularity"],
                "Core solidity": features["core_solidity"],
                "Core aspect ratio": features["core_aspect_ratio"],
                "Core eccentricity": features["core_eccentricity"],
            },
            index=pd.Index(spatial["t_h"], name="time_h"),
        )
        st.markdown("**Core shape over time**")
        st.line_chart(shape_df)
        area_df = pd.DataFrame(
            {"Observed effective connected-core area (px²)": features["core_area_px2"]},
            index=pd.Index(spatial["t_h"], name="time_h"),
        )
        st.markdown("**Observed effective core area**")
        st.line_chart(area_df)
        area_growth = dynamics.get("area_growth", {})
        area_growth_values = area_growth.get("specific_area_growth_rate_per_h", [])
        doubling_values = area_growth.get("area_doubling_time_h", [])
        ag1, ag2 = st.columns(2)
        ag1.metric(
            "Latest specific area growth (h⁻¹)",
            _metric_text(area_growth_values[-1]) if area_growth_values else "not estimable",
        )
        ag2.metric(
            "Projected area doubling time (h)",
            _metric_text(doubling_values[-1]) if doubling_values else "not estimable",
        )
        st.caption(
            "Area growth and doubling time refer to projected connected-core image area; "
            "they are not cell-number doubling or a direct proliferation assay."
        )

        radial_edges = spatial["radial_bin_edges_r0"]
        radial_labels = [
            f"{radial_edges[i]:g}–{radial_edges[i + 1]:g} R₀"
            for i in range(len(radial_edges) - 1)
        ]
        radial_df = pd.DataFrame(
            features["radial_profile_fraction"],
            columns=radial_labels,
            index=pd.Index(spatial["t_h"], name="time_h"),
        )
        st.markdown("**Radial texture-occupancy profile**")
        st.line_chart(radial_df)
        st.caption(
            "Each curve is the fraction of valid pixels classified as textured in a fixed "
            "annulus around the frame-0 centre. The profile is a 2-D image proxy."
        )

        sector_count = int(spatial["n_angular_sectors"])
        sector_labels = [
            f"{int(360 * i / sector_count)}°–{int(360 * (i + 1) / sector_count)}°"
            for i in range(sector_count)
        ]
        sector_df = pd.DataFrame(
            {"Outer-annulus texture fraction": features["angular_occupancy_fraction"][-1]},
            index=pd.Index(sector_labels, name="angle_sector"),
        )
        st.markdown("**Directional texture distribution at the current origin**")
        st.bar_chart(sector_df)
        st.caption(
            "The angular sectors quantify image-plane anisotropy around the initial centre. "
            "They do not track individual cells or establish a preferred migration direction."
        )
        directional_front = dynamics.get("directional_front", {})
        sector_velocity = np.asarray(
            directional_front.get("sector_front_velocity_px_per_h", []), dtype=float
        )
        if sector_velocity.ndim == 2 and sector_velocity.shape[0] > 0:
            direction_velocity_df = pd.DataFrame(
                {"Apparent sector-front velocity (px/h)": sector_velocity[-1]},
                index=pd.Index(sector_labels, name="angle_sector"),
            )
            st.markdown("**Apparent front velocity by direction**")
            st.bar_chart(direction_velocity_df)
            st.caption(
                "Velocity is estimated from successive q90 outer-annulus texture radii. "
                "It is an image-boundary velocity, not single-cell migration speed."
            )
        st.metric(
            "Mean directional persistence (cosine)",
            _metric_text(
                directional_front.get("mean_directional_persistence_cosine")
                if directional_front.get("mean_directional_persistence_cosine") is not None
                else float("nan")
            ),
        )

        st.subheader("Stage 2 · Temporal invasion dynamics")
        core_dynamics = dynamics["series"]["core_radius_px"]
        extent_dynamics = dynamics["series"]["extent_radius90_px"]
        latest_core_speed = (
            float(core_dynamics["velocity_per_h"][-1])
            if core_dynamics["velocity_per_h"]
            else float("nan")
        )
        latest_core_acceleration = (
            float(core_dynamics["acceleration_per_h2"][-1])
            if core_dynamics["acceleration_per_h2"]
            else float("nan")
        )
        latest_extent_speed = (
            float(extent_dynamics["velocity_per_h"][-1])
            if extent_dynamics["velocity_per_h"]
            else float("nan")
        )
        d1, d2, d3 = st.columns(3)
        d1.metric("Core-front speed", _metric_text(latest_core_speed, ".3f") + " px/h")
        d2.metric(
            "Core-front acceleration",
            _metric_text(latest_core_acceleration, ".3f") + " px/h²",
        )
        d3.metric("Extent-front speed", _metric_text(latest_extent_speed, ".3f") + " px/h")

        core_speed_df = pd.DataFrame(
            {
                "Core-front velocity (px/h)": core_dynamics["velocity_per_h"],
                "Extent-front velocity (px/h)": extent_dynamics["velocity_per_h"],
            },
            index=pd.Index(core_dynamics["velocity_time_h"], name="interval_midpoint_h"),
        )
        st.markdown("**Apparent front velocity**")
        st.line_chart(core_speed_df)
        if core_dynamics["acceleration_per_h2"]:
            accel_df = pd.DataFrame(
                {
                    "Core-front acceleration (px/h²)": core_dynamics[
                        "acceleration_per_h2"
                    ]
                },
                index=pd.Index(
                    core_dynamics["acceleration_time_h"], name="interval_midpoint_h"
                ),
            )
            st.markdown("**Change in apparent core-front velocity**")
            st.line_chart(accel_df)

        regime_rows = []
        for feature_name in (
            "core_radius_px",
            "extent_radius90_px",
            "texture_positive_fraction",
            "dispersed_texture_fraction",
            "angular_occupancy_cv",
            "front_roughness_cv",
        ):
            candidate = dynamics["series"][feature_name]["change_point"]
            regime_rows.append(
                {
                    "Observable": feature_name,
                    "Candidate slope change": bool(candidate.get("detected", False)),
                    "Time (h)": candidate.get("change_time_h"),
                    "BIC improvement": candidate.get("bic_improvement"),
                    "Interpretation": candidate.get("reason"),
                }
            )
        st.markdown("**Prefix-only slope-change diagnostics**")
        st.dataframe(pd.DataFrame(regime_rows), use_container_width=True, hide_index=True)
        st.caption(
            "A candidate is reported only when a continuous one-breakpoint model improves "
            "BIC by at least 6. This is a conservative descriptive diagnostic, not proof "
            "of a biological regime transition. Derivatives are finite differences and "
            "can amplify segmentation noise."
        )

        spatial_export = {
            "model_version": spatial["version"],
            "source_doi": "10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c",
            "condition": condition,
            "spheroid": spheroid,
            "origin_frame": int(origin),
            "origin_time_h": float(spatial["t_h"][-1]),
            "temporal_scope": dynamics["temporal_scope"],
            "coordinate_system": spatial["coordinate_system"],
            "frame0_center_yx_px": spatial["frame0_center_yx_px"],
            "initial_core_radius_px": spatial["initial_core_radius_px"],
            "radial_bin_edges_r0": spatial["radial_bin_edges_r0"],
            "features": {
                key: value.tolist() for key, value in spatial["features"].items()
            },
            **{
                key: spatial[key].tolist()
                for key in (
                    "frame_edge_clipped",
                    "core_touches_border",
                    "invasion_burden_denominator_ok",
                )
            },
            "threshold_sensitivity_sd": {
                key: value.tolist()
                for key, value in spatial["threshold_sensitivity_sd"].items()
            },
            "dynamics": dynamics,
            "interpretation": spatial["interpretation"],
        }

        def _clean_json(value):
            if isinstance(value, dict):
                return {str(key): _clean_json(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [_clean_json(item) for item in value]
            if isinstance(value, np.ndarray):
                return _clean_json(value.tolist())
            if isinstance(value, (np.integer,)):
                return int(value)
            if isinstance(value, (np.floating, float)):
                number = float(value)
                return number if np.isfinite(number) else None
            if isinstance(value, (np.bool_, bool)):
                return bool(value)
            return value

        st.download_button(
            "Export spatial phenotype and dynamics",
            data=json.dumps(_clean_json(spatial_export), indent=2, allow_nan=False),
            file_name=f"spatial_phenotype_{condition}_{spheroid}_t{int(origin)}.json",
            mime="application/json",
            key="track_b_spatial_export",
        )

    saved = st.session_state.get("track_b_result")
    if saved is None or saved["signature"] != signature:
        st.caption(
            f"Target: {len(observations)} hourly images; {len(training_ids)} other "
            "quality-controlled spheroids are used to estimate the condition prior."
        )
        return

    record = saved["record"]
    k_sel = int(saved["origin"])
    st.subheader("Observed phenotype and image QC")
    frames, _ = _load_frames(str(DATA_ROOT), condition, spheroid)
    tex_mask = sp.textured(frames[k_sel])
    core_mask = sp.occupied_mask(frames[k_sel])
    overlay = np.stack([frames[k_sel]] * 3, axis=-1)
    overlay[tex_mask, 1] = np.clip(
        overlay[tex_mask, 1].astype(int) + 45, 0, 255
    ).astype(np.uint8)
    overlay[core_mask, 0] = np.clip(
        overlay[core_mask, 0].astype(int) + 60, 0, 255
    ).astype(np.uint8)
    st.image(
        overlay,
        caption=(
            f"Frame {k_sel} ({t_h[k_sel]:.0f} h) — red: connected core, green: "
            f"texture extent; QC: {qc_info.category}"
        ),
        use_container_width=True,
    )
    observed_df = pd.DataFrame(
        {
            "Core radius (px)": r_core[: k_sel + 1],
            "Extent radius (px)": r_extent[: k_sel + 1],
            "Normalized core radius": r_core[: k_sel + 1] / r_core[0],
            "Normalized extent radius": r_extent[: k_sel + 1] / r_extent[0],
        },
        index=pd.Index(t_h[: k_sel + 1], name="time_h"),
    )
    st.line_chart(observed_df)

    st.subheader("Current digital-twin state and parameter estimates")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Phenotype regime", record["regime"])
    c2.metric(
        "Initial effective rate v₀ (h⁻¹)",
        f"{record['v0_per_h']:.4f}" if record["v0_identifiable"] else "not identified",
    )
    c3.metric("Current core radius (px)", f"{r_core[k_sel]:.1f}")
    c4.metric("Current extent radius (px)", f"{r_extent[k_sel]:.1f}")

    tau_status = (
        "DATA_IDENTIFIED"
        if record["tau_identifiable"]
        else ("PRIOR_SUPPORTED" if record["prior_supported_tau"] else "UNIDENTIFIABLE")
    )
    parameter_sd = np.asarray(record.get("param_sd", []), dtype=float)
    v0_interval = "not identified"
    t0_interval = "not available"
    tau_interval = "not identified"
    if parameter_sd.size >= 2 and np.all(np.isfinite(parameter_sd[:2])):
        v0_lo = np.exp(record["log_v0"] - 1.6448536 * parameter_sd[0])
        v0_hi = np.exp(record["log_v0"] + 1.6448536 * parameter_sd[0])
        t0_lo = max(0.0, record["t0_h"] - 1.6448536 * parameter_sd[1])
        t0_hi = record["t0_h"] + 1.6448536 * parameter_sd[1]
        if record["v0_identifiable"]:
            v0_interval = f"[{v0_lo:.4g}, {v0_hi:.4g}]"
        t0_interval = f"[{t0_lo:.4g}, {t0_hi:.4g}]"
    if (
        record["log_tau_dec"] is not None
        and parameter_sd.size >= 3
        and np.isfinite(parameter_sd[2])
    ):
        tau_lo = np.exp(record["log_tau_dec"] - 1.6448536 * parameter_sd[2])
        tau_hi = np.exp(record["log_tau_dec"] + 1.6448536 * parameter_sd[2])
        if record["tau_identifiable"] or record["prior_supported_tau"]:
            tau_interval = f"[{tau_lo:.4g}, {tau_hi:.4g}]"

    parameter_rows = [
        {
            "Parameter": "v₀",
            "Estimate": f"{record['v0_per_h']:.5g}" if record["v0_identifiable"] else "—",
            "Unit": "h⁻¹",
            "Approx. local 90% interval": v0_interval,
            "Status": "DATA_IDENTIFIED" if record["v0_identifiable"] else "UNIDENTIFIABLE",
        },
        {
            "Parameter": "t₀",
            "Estimate": f"{record['t0_h']:.4g}",
            "Unit": "h",
            "Approx. local 90% interval": t0_interval,
            "Status": "conditional onset fit",
        },
        {
            "Parameter": "τ_dec",
            "Estimate": (
                f"{record['tau_dec_h']:.4g}"
                if record["tau_identifiable"]
                else ("prior-supported" if record["prior_supported_tau"] else "—")
            ),
            "Unit": "h",
            "Approx. local 90% interval": tau_interval,
            "Status": tau_status,
        },
        {
            "Parameter": "t₁₀",
            "Estimate": (
                f"{record['t10_h']:.4g}" if not record["t10_censored"] else "right-censored"
            ),
            "Unit": "h",
            "Status": "DERIVED" if not record["t10_censored"] else "RIGHT_CENSORED",
        },
        {
            "Parameter": "k_dis",
            "Estimate": (
                f"{record['k_dis_per_h']:.4g}" if record["dis_identifiable"] else "—"
            ),
            "Unit": "h⁻¹",
            "Approx. local 90% interval": "not available",
            "Status": (
                "DATA_IDENTIFIED"
                if record["dis_identifiable"]
                else (
                    "UNIDENTIFIABLE"
                    if record["regime"] == "disintegrating"
                    else "NOT_APPLICABLE"
                )
            ),
        },
        {
            "Parameter": "ρ_floor",
            "Estimate": (
                f"{record['rho_floor']:.4g}" if record["dis_identifiable"] else "—"
            ),
            "Unit": "dimensionless",
            "Approx. local 90% interval": "not available",
            "Status": (
                "DATA_IDENTIFIED"
                if record["dis_identifiable"]
                else (
                    "UNIDENTIFIABLE"
                    if record["regime"] == "disintegrating"
                    else "NOT_APPLICABLE"
                )
            ),
        },
    ]
    st.dataframe(pd.DataFrame(parameter_rows), use_container_width=True, hide_index=True)
    st.caption(
        "Parameter intervals are local Gaussian approximations from the fitted parameter "
        "covariance, not experiment-level calibrated intervals. Estimates are conditional on "
        "the selected phenotype model; prior-supported and unidentifiable parameters are "
        "labelled explicitly."
    )

    st.subheader("Front-radius forecast")
    future_speed_export = None
    if record["future_t_h"]:
        future_t = np.asarray(record["future_t_h"], dtype=float)
        repo_forecast_px = anchored_forecast(
            float(r_core[k_sel]),
            float(t_h[k_sel]),
            np.asarray(saved["repo_decelerating_prior"], dtype=float),
            future_t,
            model="decelerating",
        )[0]
        repo_forecast_rho = repo_forecast_px / float(r_core[0])
        forecast_df = pd.DataFrame(
            {
                "CSIDT posterior forecast": record["rho_core_mean"],
                "CSIDT raw interval lower": record["raw_rho_core_lo90"],
                "CSIDT raw interval upper": record["raw_rho_core_hi90"],
                "Best validated forecast (repo_decelerating)": repo_forecast_rho,
                "Extent normalized forecast": record["rho_extent_mean"],
            },
            index=pd.Index(future_t, name="future_time_h"),
        )
        st.line_chart(forecast_df)

        origin_t_h = float(t_h[k_sel])
        origin_rho = float(r_core[k_sel] / r_core[0])
        future_grid_t = np.concatenate(([origin_t_h], future_t))
        csidt_grid_rho = np.concatenate(
            ([origin_rho], np.asarray(record["rho_core_mean"], dtype=float))
        )
        repo_grid_rho = np.concatenate(([origin_rho], repo_forecast_rho))
        csidt_velocity = interval_front_velocity(
            future_grid_t, csidt_grid_rho, initial_radius_px=float(r_core[0])
        )
        repo_velocity = interval_front_velocity(
            future_grid_t, repo_grid_rho, initial_radius_px=float(r_core[0])
        )
        speed_df = pd.DataFrame(
            {
                "CSIDT apparent front speed (px/h)": csidt_velocity["speed_px_per_h"],
                "Best-validated baseline apparent speed (px/h)": repo_velocity[
                    "speed_px_per_h"
                ],
                "CSIDT normalized speed (h⁻¹)": csidt_velocity["speed_norm_per_h"],
                "Baseline normalized speed (h⁻¹)": repo_velocity["speed_norm_per_h"],
            },
            index=pd.Index(
                csidt_velocity["interval_midpoint_h"], name="forecast_interval_midpoint_h"
            ),
        )
        st.subheader("Forecast-implied radial-front speed")
        st.line_chart(speed_df)

        initial_radius_px = float(r_core[0])
        csidt_area_px2 = np.pi * np.square(initial_radius_px * csidt_grid_rho[1:])
        repo_area_px2 = np.pi * np.square(initial_radius_px * repo_grid_rho[1:])
        area_forecast_df = pd.DataFrame(
            {
                "CSIDT equivalent connected-core area (px²)": csidt_area_px2,
                "Best-validated baseline equivalent area (px²)": repo_area_px2,
            },
            index=pd.Index(future_t, name="future_time_h"),
        )
        st.subheader("Forecast-derived equivalent core area")
        st.line_chart(area_forecast_df)

        if csidt_velocity["speed_px_per_h"].size >= 2:
            acceleration_time_h = 0.5 * (
                np.asarray(csidt_velocity["interval_midpoint_h"][:-1], dtype=float)
                + np.asarray(csidt_velocity["interval_midpoint_h"][1:], dtype=float)
            )
            csidt_acceleration = np.diff(csidt_velocity["speed_px_per_h"]) / np.diff(
                csidt_velocity["interval_midpoint_h"]
            )
            repo_acceleration = np.diff(repo_velocity["speed_px_per_h"]) / np.diff(
                repo_velocity["interval_midpoint_h"]
            )
            acceleration_df = pd.DataFrame(
                {
                    "CSIDT apparent front acceleration (px/h²)": csidt_acceleration,
                    "Best-validated baseline apparent acceleration (px/h²)": repo_acceleration,
                },
                index=pd.Index(acceleration_time_h, name="forecast_acceleration_time_h"),
            )
            st.subheader("Forecast-implied radial-front acceleration")
            st.line_chart(acceleration_df)

        st.caption(
            "These are interval-average apparent speeds derived by finite differences of "
            "the predicted radius trajectories. They describe the image invasion front, "
            "not individual-cell migration. Positive values mean expansion; negative "
            "values mean apparent contraction. Units are pixels/hour and h⁻¹ because "
            "the source images have no verified physical pixel calibration."
        )
        future_speed_export = {
            "interpretation": "forecast_implied_interval_average_apparent_radial_front_speed",
            "not_individual_cell_migration_speed": True,
            "pixel_size_um": None,
            "interval_midpoint_h": csidt_velocity["interval_midpoint_h"].tolist(),
            "csidt_speed_norm_per_h": csidt_velocity["speed_norm_per_h"].tolist(),
            "csidt_speed_px_per_h": csidt_velocity["speed_px_per_h"].tolist(),
            "repo_decelerating_speed_norm_per_h": repo_velocity[
                "speed_norm_per_h"
            ].tolist(),
            "repo_decelerating_speed_px_per_h": repo_velocity[
                "speed_px_per_h"
            ].tolist(),
            "csidt_equivalent_core_area_px2": csidt_area_px2.tolist(),
            "repo_decelerating_equivalent_core_area_px2": repo_area_px2.tolist(),
            "csidt_acceleration_px_per_h2": (
                csidt_acceleration.tolist()
                if csidt_velocity["speed_px_per_h"].size >= 2
                else []
            ),
            "repo_decelerating_acceleration_px_per_h2": (
                repo_acceleration.tolist()
                if repo_velocity["speed_px_per_h"].size >= 2
                else []
            ),
            "acceleration_time_h": (
                acceleration_time_h.tolist()
                if csidt_velocity["speed_px_per_h"].size >= 2
                else []
            ),
            "effective_area_definition": "pi_times_predicted_effective_radius_squared",
            "method": "finite_difference_of_forecast_normalized_core_radius",
        }
        st.info(
            "Deployment choice: repo_decelerating is the primary forecast because it "
            "currently has lower held-out RMSE than sequential CSIDT. CSIDT remains the "
            "state and parameter estimator; its posterior forecast is shown for comparison."
        )
        st.caption(
            "CSIDT intervals are raw model-based uncertainty intervals, not calibrated "
            "90% coverage guarantees. The current independent calibration sample is too "
            "small for a distribution-free 90% conformal claim."
        )
    else:
        st.info("No unrevealed frames remain after this observation origin.")

    if saved["history"]:
        history_df = pd.DataFrame(
            [
                {
                    "time_h": item["origin_t_h"],
                    "v0 (h⁻¹)": item["v0_per_h"],
                    "t0 (h)": item["t0_h"],
                    "tau_dec (h)": item["tau_dec_h"],
                }
                for item in saved["history"]
            ]
        ).set_index("time_h")
        st.subheader("Sequential parameter updates")
        st.line_chart(history_df)

    st.caption(
        f"Population prior uses other spheroids only: {', '.join(training_ids)}. "
        f"Batch confounded: {batch_confounded}. {prior_limitation}"
    )
    if rejected:
        with st.expander(f"{len(rejected)} QC-rejected training series"):
            st.write(rejected)

    evaluation_paths = [
        ROOT / "reports/experiments/phase13/real_evaluation.json",
        ROOT / "reports/experiments/phase12/real_evaluation.json",
    ]
    eval_path = next((path for path in evaluation_paths if path.is_file()), None)
    if eval_path is not None:
        ev = json.loads(eval_path.read_text())
        promo = ev["promotion_decision"]
        coverage = promo.get(
            "sequential_csidt_adjusted_coverage90",
            promo.get("sequential_csidt_cal_coverage90"),
        )
        coverage_text = f"{coverage:.1%}" if coverage is not None else "not available"
        st.markdown(
            f"**Held-out benchmark (Phase {ev['phase']}, {ev['data_source']}):** "
            f"strongest baseline {promo['strongest_existing_baseline']} "
            f"(spheroid RMSE {promo['strongest_baseline_spheroid_rmse']:.4f}) vs "
            f"sequential_csidt ({promo['sequential_csidt_spheroid_rmse']:.4f}). "
            f"Adjusted interval coverage: {coverage_text}. "
            f"Promoted: {promo['promoted']} "
            f"(default engine: {promo['default_forecast_engine']})."
        )
        bench_rows = [
            {
                "Method": method,
                "Spheroid mean RMSE": round(values["spheroid_mean_rmse_rho"], 4),
                "Short RMSE (1–4 h)": round(values["short_rmse_rho"], 4),
                "Long RMSE (5–9 h)": round(values["long_rmse_rho"], 4),
            }
            for method, values in ev["by_method"].items()
        ]
        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

    export_payload = {
        "model_version": "phase13_csidt",
        "scope": "retrospective_in_vitro_research_not_clinical",
        "provenance": {
            "dataset_id": "a549_mv3_spheroids",
            "source_doi": "10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c",
            "cell_line": "MV3",
            "matrix": "collagen 2.4 mg/mL",
            "treatment": condition,
            "spheroid": spheroid,
            "pixel_size_um": None,
        },
        "qc": saved["qc"],
        "prior": {
            "mean": saved["prior_mean"],
            "sd": saved["prior_sd"],
            "repo_decelerating_parameters": saved["repo_decelerating_prior"],
            "tau_prior_mean": saved["tau_prior_mean"],
            "tau_prior_sd": saved["tau_prior_sd"],
            "has_tau_prior": saved["has_tau"],
            "training_spheroids": saved["training_ids"],
            "batch_confounded": saved["batch_confounded"],
        },
        "posterior_and_forecast": record,
        "forecast_implied_front_speed": future_speed_export,
        "deployment_forecast_engine": "repo_decelerating",
        "deployment_forecast_parameters": saved["repo_decelerating_prior"],
        "sequential_history": saved["history"],
        "feedback_scores": saved["feedback_scores"],
        "observations_up_to_origin": saved["observations"],
    }
    st.download_button(
        "Export Phase 13 CSIDT JSON record",
        data=json.dumps(export_payload, indent=2),
        file_name=f"csidt_phase13_{condition}_{spheroid}_t{k_sel}h.json",
        mime="application/json",
        key="track_b_csidt_export",
    )

def _render_track_b_legacy_lab() -> None:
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
