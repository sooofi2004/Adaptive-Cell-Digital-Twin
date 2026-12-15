"""Adaptive Cell Digital Twin: scenario simulation and historical replay.

Run with: streamlit run app/streamlit_app.py

The scenario laboratory is an intervention-aware model simulation. The historical
replay tab uses recorded MDCK frames. Neither mode is connected to a microscope.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "app"))

from reporter_lab import render_reporter_lab  # noqa: E402
from scenario_lab import render_scenario_lab  # noqa: E402
from track_b_lab import render_track_b_lab, render_track_c_benchmark  # noqa: E402

from digital_twin.config import fold_setup, load_config, setup  # noqa: E402
from digital_twin.twin import DigitalTwin, ReplayStream, TwinConfig, fd_propagator  # noqa: E402

FRAME_H = 1.0 / 3.0


@st.cache_resource
def load():
    import jax

    jax.config.update("jax_enable_x64", True)
    cfg = load_config(ROOT / "configs/mdck.yaml")
    exps, sim = setup(cfg, ROOT)
    return cfg, exps, sim


@st.cache_resource
def replay(k: int, upto: int, horizon: int):
    """Run the historical twin through revealed frames and keep issued forecasts."""
    cfg, exps, sim = load()
    tc = cfg["twin"]
    fs = fold_setup(exps, sim, cfg, {k})
    phis, pod, obs_sd = fs.phis, fs.pod, fs.obs_sd
    twin = DigitalTwin(
        fd_propagator(sim), pod, phis.mean(0), np.asarray(tc["prior_sd_log"]),
        TwinConfig(
            n_members=tc["n_members"], obs_sd=obs_sd,
            inflation=tc["inflation"], param_jitter=tc["param_jitter"],
            seed=tc["seed"], state_update="insert",
        ),
    )
    stream = ReplayStream(exps[k].density)
    twin.initialize(stream.reveal(0), 0)
    params, issued, latency = [np.exp(twin.phis()).mean(0)], {}, []
    for j in range(1, upto + 1):
        t0 = time.perf_counter()
        twin.advance_to(j)
        twin.assimilate(stream.reveal(j))
        latency.append(time.perf_counter() - t0)
        params.append(np.exp(twin.phis()).mean(0))
        issued[j] = twin.forecast_fields(horizon)[:, -1]
    ens = twin.forecast_fields(horizon)
    gains = twin.expected_gain(min(12, exps[k].density.shape[0] - 1 - upto) or 1, "params")
    return {
        "obs": stream.get(upto), "params": np.array(params), "issued": issued,
        "forecast": ens[:, -1], "gains": gains, "latency": latency, "obs_sd": obs_sd,
    }


def render_historical_replay(cfg, exps):
    st.subheader("Historical MDCK replay")
    st.caption(
        "Recorded frames are revealed chronologically. Unrevealed frames are never "
        "shown to the estimator; the app is not connected to a microscope."
    )
    with st.sidebar:
        st.header("Historical replay controls")
        k = st.selectbox(
            "MDCK experiment", list(exps),
            format_func=lambda i: f"{i} ({exps[i].geometry})",
        )
        n_t = exps[k].density.shape[0]
        horizon = st.slider("Forecast horizon (frames, 20 min each)", 1, 12, 6)
        upto = st.slider("Frames revealed", 1, n_t - 1 - horizon, 12)
    result = replay(k, upto, horizon)

    c1, c2, c3 = st.columns(3)
    vmax = float(exps[k].density.max())
    c1.subheader(f"Observed, t = {upto * FRAME_H:.1f} h")
    c1.image(result["obs"] / vmax, clamp=True, use_container_width=True)
    c2.subheader(f"Forecast mean, t = {(upto + horizon) * FRAME_H:.1f} h")
    c2.image(result["forecast"].mean(0) / vmax, clamp=True, use_container_width=True)
    c3.subheader("Forecast SD (ensemble)")
    sd = result["forecast"].std(0)
    c3.image(sd / max(sd.max(), 1e-9), clamp=True, use_container_width=True)

    d1, d2 = st.columns(2)
    d1.subheader("Parameter estimates (ensemble mean)")
    p = result["params"]
    d1.line_chart({
        "D (µm²/h)": p[:, 0], "r (1/h) × 1000": 1000 * p[:, 1], "K": p[:, 2],
    })
    d2.subheader("Forecast issued earlier vs frame revealed now")
    past = upto - horizon
    if past >= 1:
        pred = result["issued"][past].mean(0)
        rmse = float(np.sqrt(np.mean((pred - result["obs"]) ** 2)))
        d2.metric(f"RMSE of the forecast issued at frame {past}", f"{rmse:.0f} cells/mm²")
        d2.image(
            np.abs(pred - result["obs"]) / vmax, clamp=True,
            caption="|forecast − observed|", use_container_width=True,
        )
    else:
        d2.info("Reveal more frames to score an earlier forecast.")

    st.subheader("Recommended next observation (identifiability-aware, simulated)")
    gains = result["gains"]
    best = int(np.argmax(gains / np.arange(1, len(gains) + 1))) + 1
    st.write(
        f"Frame {upto + best} (in {best * 20} min): expected log-det reduction of the "
        "parameter covariance per frame waited is highest there."
    )
    st.bar_chart({"expected gain": gains})
    st.caption(
        f"Mean forecast + analysis latency per frame: "
        f"{1000 * np.mean(result['latency']):.0f} ms; observation noise SD "
        f"{result['obs_sd']:.0f} cells/mm²."
    )


def main() -> None:
    st.set_page_config(page_title="Adaptive Cell Digital Twin", layout="wide")
    st.title("Adaptive Cell Digital Twin — Multi-track research workspace")
    st.caption(
        "Three independent research tracks with separate observations, units and physics: "
        "MDCK epithelial density; MV3 front radii and CAGA12-GFP reporter intensity; "
        "retrospective GBM MRI."
    )
    cfg, exps, sim = load()
    scenario_tab, track_b_tab, reporter_tab, track_c_tab, replay_tab, scope_tab = st.tabs([
        "Track A · MDCK simulator",
        "Track B · MV3 spheroid Twin",
        "Track B · CAGA12-GFP kinetics",
        "Track C · GBM benchmark",
        "Historical MDCK replay",
        "Model scope and limitations",
    ])
    with scenario_tab:
        render_scenario_lab(cfg, exps, sim)
    with track_b_tab:
        render_track_b_lab()
    with reporter_tab:
        render_reporter_lab()
    with track_c_tab:
        render_track_c_benchmark()
    with replay_tab:
        render_historical_replay(cfg, exps)
    with scope_tab:
        st.subheader("What this application represents")
        st.markdown(
            "**Track A — MDCK epithelial barrier assays**\n"
            "- Two-dimensional Fisher–KPP density field with parameters D, r and K.\n"
            "- Scenario interventions, sparse/noisy observation assimilation, "
            "multi-horizon forecasting and uncertainty.\n\n"
            "**Track B — two independent spheroid observables**\n"
            "- MV3: bright-field image-derived effective/extent radii in pixels, with "
            "independent constant, decelerating and diffusive front models and same-condition "
            "EnKF parameter assimilation.\n"
            "- CAGA12-GFP: normalized ROI reporter intensity with first-order signaling "
            "kinetics; COMSOL flow is a simulated covariate.\n\n"
            "**Track C — PREDICT-GBM**\n"
            "- Three-dimensional heterogeneous Fisher–KPP recurrence-pattern benchmark.\n"
            "- Retrospective only: one pre-operative MRI and recurrence labels after "
            "surgery/therapy; no sequential MRI assimilation.\n\n"
            "No physical parameters are shared between tracks. The application is a "
            "research simulator and retrospective replay/benchmark tool. It does not "
            "connect to a microscope, infer a clinical treatment response, or constitute "
            "a validated patient-specific digital twin."
        )


if __name__ == "__main__":
    main()
