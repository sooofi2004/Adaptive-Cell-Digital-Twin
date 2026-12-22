"""Interactive scenario laboratory for the MDCK digital twin.

The scenario's latent future is generated only for simulation and scoring. The
Kalman estimator receives a chronological ObservationStream with masked, noisy
measurements. This is not a live microscope connector or a clinical model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from digital_twin.limited_obs import (
    KalmanTwin,
    KFConfig,
    ObservationStream,
    ObsSetting,
    static_reconstruction,
)
from digital_twin.parameter_subspace import estimate_parameter_subspace
from digital_twin.simulation import (
    Intervention,
    make_initial_condition_like,
    scatter_observations,
    score_scenario_forecast,
    simulate_scenario,
    summarise_trajectory,
)

ROOT = Path(__file__).resolve().parents[1]
DT_H = 1.0 / 3.0
DT_LABEL = "20 minutes"


@st.cache_resource
def _fold_for_experiment(k: int, _cfg, _exps, _sim):
    """Build every reference quantity from the other seven MDCK experiments."""
    from phase7_limited_obs import Fold

    p7 = yaml.safe_load((ROOT / "configs/phase7_limited_obs.yaml").read_text())
    fits_path = ROOT / "reports/experiments/phase7/fits.json"
    fits = None
    if fits_path.exists():
        fits = {int(key): np.asarray(value, dtype=float)
                for key, value in json.loads(fits_path.read_text()).items()}
    return Fold(k, _exps, _sim, _cfg, fits, p7)


def _make_setting(pattern: str, fraction: float, every: int, sigma_add: float) -> ObsSetting:
    if pattern == "all":
        return ObsSetting("full", "all", every=every, sigma_add=sigma_add)
    if pattern == "random":
        return ObsSetting("random", "random", fraction=fraction, every=every,
                          sigma_add=sigma_add)
    return ObsSetting("rows10", "rows", row_step=10, every=every, sigma_add=sigma_add)


def _noise_frames(frames: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if sigma <= 0:
        return np.asarray(frames, dtype=float)
    rng = np.random.default_rng([seed, 9182])
    noise = rng.normal(0.0, sigma, size=frames.shape)
    return np.maximum(np.asarray(frames, dtype=float) + noise, 0.0)


def _run_scenario_twin(
    cfg,
    exps,
    sim,
    holdout: int,
    latent_frames: np.ndarray,
    setting: ObsSetting,
    origin: int,
    seed: int,
    update_subspace: bool,
):
    fold = _fold_for_experiment(holdout, cfg, exps, sim)
    reference_shape = tuple(exps[holdout].density.shape[1:])
    if tuple(latent_frames.shape[1:]) != reference_shape:
        raise ValueError(
            f"scenario grid {latent_frames.shape[1:]} does not match Track A grid "
            f"{reference_shape}; build synthetic inputs with make_initial_condition_like"
        )
    # Same analysis as phase3/identifiability.json, rerun with the script version that
    # also stores the Fisher matrices the subspace estimate needs.
    ident_path = ROOT / "reports/experiments/identifiability_fisher/identifiability.json"
    ident = json.loads(ident_path.read_text())
    subspace = estimate_parameter_subspace(
        ident, fold.train, setting, latent_frames.shape[1:], fold.obs_sd,
        short_window=24, long_window=76, ratio=0.5,
    )
    measured_frames = _noise_frames(latent_frames, fold.obs_sd, seed)
    observation_var = fold.obs_sd**2 + setting.sigma_add**2
    basis = subspace["basis"] if update_subspace else None
    twin = KalmanTwin(
        sim, fold.clim, fold.pm["state"], fold.phi,
        observation_var, latent_frames.shape[1:],
        KFConfig(
            open_params=(False, False, False),
            use_process_noise=True,
            param_prior_sd=fold.phi_sd,
            param_bounds=fold.bounds,
            parameter_basis=basis,
        ),
    )
    stream = ObservationStream(measured_frames, setting, seed, holdout)
    result = twin.run(stream, [origin])[origin]
    twin_mean, twin_var, analysis_mean, analysis_var = result
    horizon = latent_frames.shape[0] - origin - 1
    twin_mean = twin_mean.reshape((horizon, *latent_frames.shape[1:]))
    twin_var = twin_var.reshape((horizon, *latent_frames.shape[1:]))
    truth = latent_frames[origin + 1:]

    # A memoryless comparison uses exactly the same observation mask/noise at the
    # origin, but deliberately ignores the preceding observation history.
    static_stream = ObservationStream(measured_frames, setting, seed, holdout)
    static_stream.reveal(origin)
    obs = static_stream.observe(origin)
    if obs is None:
        raise RuntimeError("forecast origin must coincide with an observation time")
    idx, values = obs
    static_mean, static_var = static_reconstruction(
        fold.clim, origin, idx, values, observation_var)
    static_forecast = np.asarray(
        sim(static_mean.reshape(latent_frames.shape[1:]), fold.phi, horizon),
        dtype=float,
    )
    twin_scores = score_scenario_forecast(
        twin_mean, twin_var, truth, observation_variance=0.0)
    static_scores = {
        "rmse": np.sqrt(np.mean((static_forecast - truth)**2, axis=(1, 2))),
        "mae": np.mean(np.abs(static_forecast - truth), axis=(1, 2)),
    }

    observed_image = scatter_observations(latent_frames.shape[1:], idx, values)
    if update_subspace and twin.diagnostics:
        candidate_sd = np.asarray(twin.diagnostics[-1]["phi_sd"], dtype=float)
        posterior_log_sd = (
            candidate_sd if candidate_sd.shape == (3,) and np.isfinite(candidate_sd).all()
            else fold.phi_sd.copy()
        )
        uncertainty_source = "filter covariance (Gaussian approximation; not calibrated)"
    else:
        posterior_log_sd = fold.phi_sd.copy()
        uncertainty_source = "training-fold prior spread (parameters frozen)"
    return {
        "latent_frames": latent_frames,
        "measured_frames": measured_frames,
        "truth": truth,
        "twin_mean": twin_mean,
        "twin_var": twin_var,
        "static_forecast": static_forecast,
        "static_mean": static_mean.reshape(latent_frames.shape[1:]),
        "static_var": static_var.reshape(latent_frames.shape[1:]),
        "analysis_mean": analysis_mean.reshape(latent_frames.shape[1:]),
        "analysis_var": analysis_var.reshape(latent_frames.shape[1:]),
        "observed_image": observed_image,
        "twin_scores": twin_scores,
        "static_scores": static_scores,
        "phi_prior": np.exp(fold.phi),
        "phi_prior_sd": fold.phi_sd.copy(),
        "phi_estimate": np.exp(twin.phi),
        "phi_estimate_log": twin.phi.copy(),
        "phi_estimate_sd_log": posterior_log_sd,
        "phi_uncertainty_source": uncertainty_source,
        "parameter_history": list(twin.diagnostics),
        "subspace_rank": subspace["rank"],
        "subspace_directions": subspace["directions"],
        "train_ids": list(fold.train),
        "observation_sd": float(fold.obs_sd),
        "observation_count": int(idx.size),
        "nis_median": float(np.median([d["nis"] for d in twin.diagnostics]))
        if twin.diagnostics else float("nan"),
        "origin": int(origin),
        "seed": int(seed),
    }


def _render_field(field: np.ndarray, vmax: float, caption: str):
    safe_field = np.nan_to_num(np.asarray(field), nan=0.0)
    st.image(np.clip(safe_field / max(vmax, 1e-9), 0.0, 1.0),
             clamp=True, caption=caption, use_container_width=True)


def render_scenario_lab(cfg, exps, sim) -> None:
    st.header("Scenario digital twin")
    st.caption(
        "Intervention-aware Fisher–KPP simulator + reduced-rank Kalman state assimilation. "
        "The future shown here is a simulated latent trajectory, not a live experiment."
    )

    exp_ids = sorted(exps)
    with st.expander("1 · Scenario and model setup", expanded=True):
        c1, c2, c3 = st.columns(3)
        holdout = c1.selectbox(
            "MDCK reference experiment (withheld from reference training)",
            exp_ids, index=0, format_func=lambda k: f"{k} · {exps[k].geometry}",
            key="scenario_holdout",
        )
        source = c2.selectbox(
            "Initial condition",
            ["Synthetic colony", "Recorded MDCK initial frame"],
            key="scenario_source",
        )
        geometry = c3.selectbox(
            "Synthetic geometry",
            ["circular", "elliptical", "triangular", "gaussian", "ring"],
            key="scenario_geometry",
            disabled=source != "Synthetic colony",
        )
        c1, c2, c3 = st.columns(3)
        total_hours = c1.select_slider(
            "Simulation horizon (hours)", options=[4, 8, 12, 16, 20, 24], value=24,
            key="scenario_total_hours",
        )
        origin_hours_requested = c2.select_slider(
            "Forecast origin (hours)", options=[
                x for x in [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22] if x < total_hours
            ], value=min(8, total_hours - 2), key="scenario_origin_hours",
        )
        seed = c3.number_input("Observation seed", min_value=0, max_value=9999,
                               value=7, step=1, key="scenario_seed")

        st.markdown("**Ground-truth physical parameters**")
        c1, c2, c3 = st.columns(3)
        diffusion = c1.slider("D (µm²/h)", 200, 5000, 1300, 50, key="scenario_D")
        growth = c2.slider("r (1/h)", 0.02, 0.8, 0.28, 0.01, key="scenario_r")
        capacity = c3.slider("K (cells/mm²)", 800, 8000, 2600, 100, key="scenario_K")
        c1, c2, c3 = st.columns(3)
        peak = c1.slider("Initial peak density", 500, 5000, 2200, 100,
                         key="scenario_peak", disabled=source != "Synthetic colony")
        radius = c2.slider("Initial radius (µm)", 250, 1600, 700, 25,
                           key="scenario_radius", disabled=source != "Synthetic colony")
        threshold = c3.slider("Front threshold (cells/mm²)", 100, 3000, 1000, 50,
                              key="scenario_threshold")

    with st.expander("2 · Observation system and intervention", expanded=True):
        c1, c2, c3 = st.columns(3)
        pattern_label = c1.selectbox(
            "Observation geometry",
            ["Random pixels", "Every pixel", "Fixed sensor rows"],
            key="scenario_pattern",
        )
        fraction = c2.select_slider(
            "Random pixel fraction", options=[0.02, 0.05, 0.10, 0.20, 0.30],
            value=0.10, format_func=lambda x: f"{100*x:.0f}%",
            disabled=pattern_label != "Random pixels", key="scenario_fraction",
        )
        cadence_label = c3.selectbox(
            "Observation cadence", ["Every 20 min", "Hourly"],
            key="scenario_cadence",
        )
        c1, c2, c3 = st.columns(3)
        noise_label = c1.selectbox(
            "Additional sensor noise", ["None", "Moderate (SD 150)", "High (SD 300)"],
            key="scenario_noise",
        )
        update_mode = c2.selectbox(
            "Twin parameter strategy",
            ["Freeze physical parameters", "Identifiability-aware subspace (experimental)"],
            key="scenario_update_mode",
        )
        intervention_label = st.selectbox(
            "Intervention applied to the simulated truth",
            ["None", "Proliferation suppression", "Motility suppression",
             "Reduced carrying capacity", "Combined suppression"],
            key="scenario_intervention",
        )
        event_hour = st.slider(
            "Intervention start time (hours)", 1, max(2, total_hours - 1),
            min(8, max(2, total_hours - 1)),
            key="scenario_event_hour", disabled=intervention_label == "None",
        )
        st.caption(
            "The Twin does not receive the intervention label or future parameter schedule. "
            "It sees only the same noisy observations as the static baseline."
        )

    if source == "Recorded MDCK initial frame":
        initial = np.asarray(exps[holdout].density[0], dtype=np.float64)
        dx_um = exps[holdout].dx_um
    else:
        dx_um = float(exps[holdout].dx_um)
        initial = make_initial_condition_like(
            exps[holdout].density,
            dx_um=dx_um,
            geometry=geometry,
            peak_density=float(peak),
            radius_um=float(radius),
        )

    n_future = int(round(total_hours / DT_H))
    setting_every = 3 if cadence_label == "Hourly" else 1
    origin_frame = int(round(origin_hours_requested / DT_H))
    origin_frame = max(setting_every, origin_frame - origin_frame % setting_every)
    origin_frame = min(origin_frame, n_future - 1)
    sigma_add = 0.0 if noise_label == "None" else (150.0 if "150" in noise_label else 300.0)
    pattern = {"Random pixels": "random", "Every pixel": "all",
               "Fixed sensor rows": "rows"}[pattern_label]
    setting = _make_setting(pattern, float(fraction), setting_every, sigma_add)

    interventions: list[Intervention] = []
    event_frame = int(round(event_hour / DT_H))
    if intervention_label == "Proliferation suppression":
        interventions.append(Intervention(event_frame, r_multiplier=0.4,
                                          label=intervention_label))
    elif intervention_label == "Motility suppression":
        interventions.append(Intervention(event_frame, d_multiplier=0.5,
                                          label=intervention_label))
    elif intervention_label == "Reduced carrying capacity":
        interventions.append(Intervention(event_frame, k_multiplier=0.7,
                                          label=intervention_label))
    elif intervention_label == "Combined suppression":
        interventions.append(Intervention(event_frame, d_multiplier=0.5,
                                          r_multiplier=0.4, k_multiplier=0.8,
                                          label=intervention_label))

    event_frames = tuple(event_frame for _ in interventions)
    signature = (
        holdout, source, geometry, total_hours, origin_frame, int(seed), diffusion,
        growth, capacity, peak, radius, threshold, pattern, fraction, setting_every,
        sigma_add, update_mode, intervention_label, event_frames,
    )
    run_clicked = st.button("Run digital twin scenario", type="primary",
                             key="scenario_run_button")
    if run_clicked:
        with st.spinner("Simulating latent trajectory and assimilating revealed observations..."):
            trajectory = simulate_scenario(
                initial, np.log([diffusion, growth, capacity]), n_future,
                dx_um=dx_um, dt_h=DT_H,
                pad_cells=int(cfg["physics"]["pad_cells"]),
                interventions=interventions,
            )
            result = _run_scenario_twin(
                cfg, exps, sim, holdout, trajectory.frames, setting,
                origin_frame, int(seed), update_mode.startswith("Identifiability"),
            )
            counterfactual = (
                trajectory if not interventions else simulate_scenario(
                    initial, np.log([diffusion, growth, capacity]), n_future,
                    dx_um=dx_um, dt_h=DT_H,
                    pad_cells=int(cfg["physics"]["pad_cells"]),
                )
            )
            result["scenario_frames"] = trajectory.frames
            result["counterfactual_frames"] = counterfactual.frames
            # The field observed at frame k was produced by the step k-1 -> k.
            # Do not score against an intervention that starts exactly at the origin:
            # its effect has not yet appeared in the observations available to the Twin.
            result["truth_phi_at_origin"] = trajectory.phi_by_step[
                max(origin_frame - 1, 0)
            ].copy()
            result["phi_by_step"] = trajectory.phi_by_step
            result["dx_um"] = float(dx_um)
            result["dt_h"] = DT_H
            result["threshold"] = float(threshold)
            result["signature"] = signature
            result["intervention_label"] = intervention_label
            result["intervention_hour"] = event_hour if interventions else None
            result["setting_name"] = setting.name
            result["pattern_label"] = pattern_label
            result["cadence_label"] = cadence_label
            result["update_mode"] = update_mode
            st.session_state["scenario_result"] = result

    result = st.session_state.get("scenario_result")
    if result is None or result.get("signature") != signature:
        st.info(
            "Set the scenario controls and press Run digital twin scenario to generate results."
        )
        return

    frames = result["scenario_frames"]
    summaries = summarise_trajectory(
        frames, dx_um=result["dx_um"], front_threshold=result["threshold"])
    counterfactual_summaries = summarise_trajectory(
        result["counterfactual_frames"], dx_um=result["dx_um"],
        front_threshold=result["threshold"])
    origin = result["origin"]
    forecast_h = np.arange(1, len(result["truth"]) + 1) * DT_H
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observed pixels at origin", f"{result['observation_count']:,}")
    c2.metric("Origin", f"{origin * DT_H:.1f} h")
    c3.metric("Subspace rank", str(result["subspace_rank"]))
    c4.metric("Median NIS", f"{result['nis_median']:.2f}")

    st.subheader("State reconstruction at forecast origin")
    vmax = max(float(frames.max()), 1.0)
    observation_columns = st.columns(4)
    observation_panels = [
        (result["observed_image"], "Sparse noisy measurements"),
        (result["analysis_mean"], "Kalman Twin state estimate"),
        (result["static_mean"], "Memoryless static reconstruction"),
        (frames[origin], "Latent simulator state (scoring only)"),
    ]
    for column, (field, caption) in zip(
        observation_columns, observation_panels, strict=True
    ):
        with column:
            _render_field(field, vmax, caption)

    st.subheader("Forecast and counterfactual comparison")
    end = len(frames) - 1
    forecast_columns = st.columns(4)
    forecast_panels = [
        (result["twin_mean"][-1], f"Twin mean at {end * DT_H:.1f} h"),
        (result["truth"][-1], f"Intervention truth at {end * DT_H:.1f} h"),
        (result["counterfactual_frames"][-1], "Model counterfactual: no intervention"),
        (
            np.abs(result["twin_mean"][-1] - result["truth"][-1]),
            "Absolute Twin forecast error",
        ),
    ]
    for column, (field, caption) in zip(
        forecast_columns, forecast_panels, strict=True
    ):
        with column:
            _render_field(field, vmax, caption)
    metric_frame = pd.DataFrame({
        "horizon_h": forecast_h,
        "Kalman Twin RMSE": result["twin_scores"]["rmse"],
        "Static PDE RMSE": result["static_scores"]["rmse"],
        "Kalman Twin 90% coverage": result["twin_scores"]["coverage90"],
        "Kalman Twin 90% width": result["twin_scores"]["width90"],
    })
    m1, m2 = st.columns(2)
    m1.line_chart(metric_frame.set_index("horizon_h")[["Kalman Twin RMSE", "Static PDE RMSE"]])
    m2.line_chart(metric_frame.set_index("horizon_h")[["Kalman Twin 90% coverage"]])
    st.metric("Mean 90% interval width",
              f"{metric_frame['Kalman Twin 90% width'].mean():.1f} cells/mm²")
    st.dataframe(metric_frame, use_container_width=True, hide_index=True)

    st.subheader("Physical state and intervention")
    times = np.arange(len(frames)) * DT_H
    scenario_parameters = np.exp(np.vstack([
        np.log([diffusion, growth, capacity]),
        result["phi_by_step"],
    ]))
    truth_df = pd.DataFrame({
        "D (µm²/h)": scenario_parameters[:, 0],
        "r (1/h)": scenario_parameters[:, 1],
        "K (cells/mm²)": scenario_parameters[:, 2],
    }, index=pd.Index(times, name="time_h"))
    p1, p2, p3 = st.columns(3)
    p1.line_chart(truth_df[["D (µm²/h)"]])
    p2.line_chart(truth_df[["r (1/h)"]].mul(1000).rename(
        columns={"r (1/h)": "r (1/h) × 1000"}))
    p3.line_chart(truth_df[["K (cells/mm²)"]])
    truth_parameters = np.exp(result["truth_phi_at_origin"])
    estimated_parameters = result["phi_estimate"]
    estimate_sd = result["phi_estimate_sd_log"]
    parameter_specs = [
        ("D", "µm²/h", 1),
        ("r", "1/h", 4),
        ("K", "cells/mm²", 0),
    ]
    p1, p2, p3 = st.columns(3)
    for column, (name, unit, decimals), index in zip(
            (p1, p2, p3), parameter_specs, range(3), strict=True):
        estimate = float(estimated_parameters[index])
        truth_value = float(truth_parameters[index])
        relative_error = 100.0 * (estimate / truth_value - 1.0)
        log_sd = float(estimate_sd[index])
        low = float(np.exp(np.log(estimate) - 1.6448536269514722 * log_sd))
        high = float(np.exp(np.log(estimate) + 1.6448536269514722 * log_sd))
        column.metric(
            f"{name} estimate",
            f"{estimate:.{decimals}f} {unit}",
            delta=f"{relative_error:+.1f}% vs simulated truth",
        )
        column.caption(
            f"Truth: {truth_value:.{decimals}f} {unit}. "
            f"Approx. 90% interval: [{low:.{decimals}f}, {high:.{decimals}f}]"
        )
    st.caption(
        "The simulated truth is available only to this evaluator, not to the Twin. "
        + result["phi_uncertainty_source"]
    )
    if result["update_mode"].startswith("Identifiability"):
        st.write("Training-fold parameter directions:")
        st.json(result["subspace_directions"])
    else:
        st.caption("Physical parameters were held fixed in this Twin run.")

    if result["parameter_history"]:
        history = result["parameter_history"]
        p_times = np.asarray([item["k"] * DT_H for item in history])
        p_values = np.exp(np.asarray([item["phi"] for item in history]))
        history_df = pd.DataFrame({
            "D estimate (µm²/h)": p_values[:, 0],
            "r estimate (1/h) × 1000": 1000 * p_values[:, 1],
            "K estimate (cells/mm²)": p_values[:, 2],
        }, index=pd.Index(p_times, name="time_h"))
        st.caption("Parameter estimates are updated only when an observation is assimilated.")
        st.line_chart(history_df)
    if result["intervention_label"] != "None":
        st.warning(
            f"Simulated intervention: {result['intervention_label']} from "
            f"{result['intervention_hour']} h. This is a modelled perturbation, not a "
            "measured biological treatment response."
        )

    st.subheader("Invasion trajectory indicators")
    summary_frame = pd.DataFrame({
        "time_h": times,
        "Equivalent front radius · intervention (µm)": summaries["equivalent_radius_um"],
        "Equivalent front radius · no intervention (µm)": (
            counterfactual_summaries["equivalent_radius_um"]),
        "Occupied area · intervention (mm²)": summaries["occupied_area_mm2"],
        "Occupied area · no intervention (mm²)": (
            counterfactual_summaries["occupied_area_mm2"]),
        "Mean density (cells/mm²)": summaries["mean_density_cells_mm2"],
        "Total cell count (area-weighted)": summaries["integrated_density_cells"],
    }).set_index("time_h")
    st.line_chart(summary_frame[[
        "Equivalent front radius · intervention (µm)",
        "Equivalent front radius · no intervention (µm)",
    ]])
    radius_change = (
        summaries["equivalent_radius_um"][-1]
        - counterfactual_summaries["equivalent_radius_um"][-1]
    )
    area_change = (
        summaries["occupied_area_mm2"][-1]
        - counterfactual_summaries["occupied_area_mm2"][-1]
    )
    delta1, delta2 = st.columns(2)
    delta1.metric("Final front-radius change vs no intervention",
                  f"{radius_change:+.1f} µm")
    delta2.metric("Final occupied-area change vs no intervention",
                  f"{area_change:+.3f} mm²")
    st.caption(
        "Counterfactual differences are model-based scenario comparisons, not measured "
        "treatment effects."
    )
    st.dataframe(summary_frame, use_container_width=True)

    export = {
        "track": "A / MDCK-informed synthetic scenario",
        "warning": "simulated latent truth; not a live measurement or clinical prediction",
        "reference_experiment_held_out": holdout,
        "training_experiments": result["train_ids"],
        "observation": {
            "pattern": result["pattern_label"], "cadence": result["cadence_label"],
            "sigma_add": sigma_add, "seed": int(seed),
            "measurement_sd_from_training": result["observation_sd"],
        },
        "origin_frame": origin,
        "origin_hour": origin * DT_H,
        "prior_parameters_D_r_K": result["phi_prior"].tolist(),
        "twin_parameters_D_r_K": result["phi_estimate"].tolist(),
        "simulated_truth_parameters_at_origin_D_r_K": truth_parameters.tolist(),
        "estimated_log_parameter_sd": result["phi_estimate_sd_log"].tolist(),
        "parameter_uncertainty_source": result["phi_uncertainty_source"],
        "parameter_subspace_rank": result["subspace_rank"],
        "counterfactual_no_intervention_metrics": {
            key: value.tolist() for key, value in counterfactual_summaries.items()
        },
        "forecast_rmse": result["twin_scores"]["rmse"].tolist(),
        "static_baseline_rmse": result["static_scores"]["rmse"].tolist(),
        "forecast_interval_coverage90": result["twin_scores"]["coverage90"].tolist(),
        "forecast_interval_width90": result["twin_scores"]["width90"].tolist(),
        "scenario_metrics": {key: value.tolist() for key, value in summaries.items()},
    }
    st.download_button(
        "Export scenario report (JSON)",
        data=json.dumps(export, indent=2),
        file_name="adaptive_cell_digital_twin_scenario.json",
        mime="application/json",
    )
