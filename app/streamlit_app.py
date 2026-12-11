"""Historical replay monitor for the Track A (MDCK) digital twin.

Run:  streamlit run app/streamlit_app.py

REPLAY MODE ONLY: frames of a recorded experiment are revealed one at a time;
there is no microscope connection. The twin (frame insertion + parameter EnKF,
finite-difference Fisher–KPP forecaster, prior from the other seven
experiments) only sees revealed frames. Forecasts beyond the current frame are
shown without ground truth; the prediction-vs-observation panel compares the
forecast issued h frames ago with the frame revealed now.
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

from digital_twin.config import fold_setup, load_config, setup  # noqa: E402
from digital_twin.twin import DigitalTwin, ReplayStream, TwinConfig, fd_propagator  # noqa: E402

FRAME_H = 1 / 3


@st.cache_resource
def load():
    import jax

    jax.config.update("jax_enable_x64", True)
    cfg = load_config(ROOT / "configs/mdck.yaml")
    exps, sim = setup(cfg, ROOT)
    return cfg, exps, sim


@st.cache_resource
def replay(k: int, upto: int, horizon: int):
    """Run the twin through frames 0..upto; keep per-step summaries and forecasts."""
    cfg, exps, sim = load()
    tc = cfg["twin"]
    fs = fold_setup(exps, sim, cfg, {k})
    phis, pod, obs_sd = fs.phis, fs.pod, fs.obs_sd
    twin = DigitalTwin(fd_propagator(sim), pod, phis.mean(0), np.asarray(tc["prior_sd_log"]),
                       TwinConfig(n_members=tc["n_members"], obs_sd=obs_sd,
                                  inflation=tc["inflation"], param_jitter=tc["param_jitter"],
                                  seed=tc["seed"], state_update="insert"))
    stream = ReplayStream(exps[k].density)
    twin.initialize(stream.reveal(0), 0)
    params, issued, latency = [np.exp(twin.phis()).mean(0)], {}, []
    for j in range(1, upto + 1):
        t0 = time.perf_counter()
        twin.advance_to(j)
        twin.assimilate(stream.reveal(j))
        latency.append(time.perf_counter() - t0)
        params.append(np.exp(twin.phis()).mean(0))
        issued[j] = twin.forecast_fields(horizon)[:, -1]  # forecast for frame j + horizon
    ens = twin.forecast_fields(horizon)
    gains = twin.expected_gain(min(12, exps[k].density.shape[0] - 1 - upto) or 1, "params")
    return {"obs": stream.get(upto), "params": np.array(params), "issued": issued,
            "forecast": ens[:, -1], "gains": gains, "latency": latency, "obs_sd": obs_sd}


def main() -> None:
    st.set_page_config(page_title="MDCK digital twin — replay", layout="wide")
    st.title("MDCK digital twin — historical replay")
    st.caption("Replay of recorded data. Not connected to a microscope. "
               "Unrevealed frames are never displayed.")
    cfg, exps, _ = load()
    k = st.sidebar.selectbox("Experiment", list(exps), format_func=lambda i:
                             f"{i} ({exps[i].geometry})")
    n_t = exps[k].density.shape[0]
    horizon = st.sidebar.slider("Forecast horizon (frames, 20 min each)", 1, 12, 6)
    upto = st.sidebar.slider("Frames revealed", 1, n_t - 1 - horizon, 12)
    r = replay(k, upto, horizon)

    c1, c2, c3 = st.columns(3)
    vmax = float(exps[k].density.max())
    c1.subheader(f"Observed, t = {upto * FRAME_H:.1f} h")
    c1.image(r["obs"] / vmax, clamp=True, use_container_width=True)
    c2.subheader(f"Forecast mean, t = {(upto + horizon) * FRAME_H:.1f} h")
    c2.image(r["forecast"].mean(0) / vmax, clamp=True, use_container_width=True)
    c3.subheader("Forecast SD (ensemble)")
    sd = r["forecast"].std(0)
    c3.image(sd / max(sd.max(), 1e-9), clamp=True, use_container_width=True)

    d1, d2 = st.columns(2)
    d1.subheader("Parameter estimates (ensemble mean)")
    p = r["params"]
    d1.line_chart({"D (µm²/h)": p[:, 0], "r (1/h) × 1000": 1000 * p[:, 1], "K": p[:, 2]})
    d2.subheader("Forecast issued earlier vs frame revealed now")
    past = upto - horizon
    if past >= 1:
        pred = r["issued"][past].mean(0)
        rmse = float(np.sqrt(np.mean((pred - r["obs"]) ** 2)))
        d2.metric(f"RMSE of the forecast issued at frame {past}", f"{rmse:.0f} cells/mm²")
        d2.image(np.abs(pred - r["obs"]) / vmax, clamp=True, caption="|forecast − observed|",
                 use_container_width=True)
    else:
        d2.info("Reveal more frames to score an earlier forecast.")

    st.subheader("Recommended next observation (identifiability-aware, simulated)")
    g = r["gains"]
    best = int(np.argmax(g / np.arange(1, len(g) + 1))) + 1
    st.write(f"Frame {upto + best} (in {best * 20} min): expected log-det reduction of the "
             f"parameter covariance per frame waited is highest there.")
    st.bar_chart({"expected gain": g})
    st.caption(f"Mean forecast + analysis latency per frame: "
               f"{1000 * np.mean(r['latency']):.0f} ms; observation noise SD "
               f"{r['obs_sd']:.0f} cells/mm².")


if __name__ == "__main__":
    main()
