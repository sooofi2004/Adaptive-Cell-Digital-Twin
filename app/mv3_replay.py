"""Chronological MV3 replay, also usable independently of the MDCK downloads."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from digital_twin.mv3_continuity import NOMINAL, THRESHOLDS, checked_frame, overlap
from digital_twin.mv3_folds import ORIGINS, fit_prior, split
from digital_twin.mv3_frames import UNITS
from digital_twin.mv3_online import OnlineTwin, digest

ROOT = Path(__file__).resolve().parents[1]


@st.cache_data(show_spinner="Cross-fitting prediction intervals on training spheroids…")
def _training_prior(training: dict, uid: str, search: bool) -> dict:
    return fit_prior(training, uid, search=search)


def _plot(states, issues, channel):
    fig, ax = plt.subplots(figsize=(8, 3.3), layout="constrained")
    ax.plot(
        [s["time"] for s in states],
        [s["observed"][channel] for s in states],
        "o-",
        ms=4,
        c="#24334a",
        label="Revealed",
    )
    if issues:
        times = [r["target"] for r in issues]
        if channel == "radius":
            ax.plot(
                times, [r["baseline"] for r in issues], c="#bb5128", label="Decelerating • default"
            )
            if all("search" in r for r in issues):
                ax.plot(
                    times,
                    [r["search"]["radius"] for r in issues],
                    c="#6846b5",
                    marker=".",
                    ls="--",
                    label="Selected • experimental",
                )
        values = [r["prediction"][channel] for r in issues]
        if all(v is not None for v in values):
            ax.plot(times, values, c="#007b73", label="Adaptive • experimental")
            if all(channel in r["interval90"] for r in issues):
                limits = [r["interval90"][channel] for r in issues]
                ax.fill_between(
                    times,
                    *zip(*limits, strict=True),
                    alpha=0.16,
                    color="#007b73",
                    label="Adaptive 90% band",
                )
        else:
            st.info("This channel has no valid forecast at this origin. Check the QC flags.")
    ax.axvline(states[-1]["time"], color="#777", ls="--", lw=1)
    ax.set(xlim=(0, 25), xlabel="Hours since first frame", ylabel=f"{channel} ({UNITS[channel]})")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    st.pyplot(fig)
    plt.close(fig)


def _inspect_masks(root: Path, uid: str, previous: dict, current: dict) -> None:
    """Display only the two most recently revealed raw frames."""
    raw = root / "data/raw/a549_mv3/MV3_collagen_2.4"
    if not raw.is_dir():
        st.info("The replay is available. To inspect masks, download the 4TU archive.")
        return
    try:
        before = checked_frame(raw, uid, previous)
        after = checked_frame(raw, uid, current)
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"Cannot verify the source images for this pair. {exc}")
        return
    k = st.radio(
        "Texture threshold multiplier",
        THRESHOLDS,
        index=THRESHOLDS.index(NOMINAL),
        horizontal=True,
        key="online_k",
    )
    a, b = before.masks[k], after.masks[k]
    details = overlap(a, b)
    fig, panels = plt.subplots(1, 2, figsize=(8, 4.2), layout="constrained")
    for panel, frame, mask in zip(panels, (before, after), (a, b), strict=True):
        panel.imshow(frame.image, cmap="gray", vmin=0, vmax=255)
        if mask.any():
            panel.contour(mask, levels=[0.5], colors="#e65b00", linewidths=1.1)
        panel.set_title(f"Hour {frame.hour}   ·   {int(mask.sum()):,} px²")
        panel.axis("off")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Orange outlines show the selected connected region. The forecast always uses "
        "the nominal radius at k = 3.0. Changing this display leaves the ledger intact. "
        "Images from van der Net, Rahman et al. · 4TU · CC BY 4.0."
    )
    if details["iou"] is None:
        st.warning("At least one mask is empty. Overlap is unavailable.")
        return
    cols = st.columns(3)
    cols[0].metric("Intersection / union", f"{details['iou']:.1%}")
    cols[1].metric("Prior area retained", f"{details['previous_retained']:.1%}")
    cols[2].metric("Centroid shift", f"{details['shift_px']:.1f} px")
    if details["iou"] == 0:
        st.warning("The masks share no pixels. Check whether the selected component changed.")
    st.caption(
        "Overlap uses the original image coordinates. Motion, focus and segmentation "
        "can all affect it. These measures cannot confirm biological core loss."
    )


def _search_panel(issues, prefix, training):
    st.markdown("#### Similar spheroids and forecast selection")
    lead = st.selectbox("Hours ahead", [int(i["horizon"]) for i in issues], key="search_lead")
    record = next(i for i in issues if i["horizon"] == lead)
    result = record["search"]
    lo, hi = result["band"]
    cols = st.columns(3)
    cols[0].metric(f"Hour {int(record['target'])} · selected", f"{result['radius']:.1f} px")
    cols[1].metric("Model", result["model"].capitalize())
    cols[2].metric("Empirical band", f"{lo:.1f}–{hi:.1f} px")
    st.caption(
        "Experimental radius forecast. Selection uses held-out training errors at this origin "
        "for leads 1–3, 4–8 or 9+ hours. Four references give very uncertain interval widths. "
        "Changing the lead only inspects the existing ledger."
    )
    a, b = st.columns(2)
    a.markdown("**Nearest prefixes**")
    a.dataframe(pd.DataFrame(result["matches"]), hide_index=True)
    b.markdown("**Model comparison**")
    b.dataframe(
        pd.DataFrame(
            [
                dict(model=k, px=v, inner_RMSE=result["risk"][k])
                for k, v in result["candidates"].items()
            ]
        ).sort_values("inner_RMSE"),
        hide_index=True,
    )
    st.caption(
        "Smaller distances mean closer four-channel histories. Flagged counts hours with an "
        "edge or quality flag in either series. The neighbors candidate uses the top two. "
        "Inner RMSE is in initial-radius units. The default remains deceleration."
    )
    with st.expander("Compare reference histories and inspect the radial estimate"):
        options = [m["uid"] for m in result["matches"]]
        chosen = st.multiselect("Reference spheroids", options, default=options[:2])
        fig, ax = plt.subplots(figsize=(7, 2.7), layout="constrained")
        for name in [prefix[0]["uid"], *chosen]:
            rows = training[name][: len(prefix)] if name in training else prefix
            radii = [o["values"]["radius"] for o in rows]
            ax.plot(
                [o["t"] for o in rows],
                [r / radii[0] for r in radii],
                label=name,
                lw=1.5 if name in training else 3,
            )
        ax.set(xlabel="Revealed hour", ylabel="Radius / initial radius")
        ax.legend(frameon=False, ncol=2, fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
        p = result["radial"]
        st.write(
            f"Relative area rate {p['rate']:+.3f} per hour · local SD {p['sd']:.3f} · {p['status']}"
        )
        st.caption("A frozen estimate uses zero drift. This describes the segmented image area.")


def _external_masks(path: Path) -> None:
    st.markdown("#### How closely does the measured radius match a human outline?")
    st.caption(
        "Independent FaDu images · [S-BIAD1637](https://doi.org/10.6019/S-BIAD1637) · "
        "H1 manual masks. This checks single images only. No MV3 forecasts are scored here."
    )
    follow_up = st.radio(
        "Image split",
        ["Original test · 104", "Follow-up validation · 108"],
        horizontal=True,
        key="external_mask_split",
    ).startswith("Follow-up")
    if follow_up:
        path = path.parent / "transfer" / "scores.csv"
        st.caption(
            "After the original audit, the dark core method was calibrated on 32 separate "
            "FaDu training images. Compare methods within the same split."
        )
    scores = pd.read_csv(path)
    method = st.radio(
        "Measurement",
        ["dark core", "k=3.0", "otsu"] if follow_up else ["k=3.0", "otsu", "k=2.5", "k=3.5"],
        horizontal=True,
        key="external_transfer_method" if follow_up else "external_mask_method",
    )
    rows = scores[scores.method == method].sort_values("iou")
    poor = rows.iou < 0.5
    a, b, c = st.columns(3)
    a.metric("Median Dice", f"{rows.dice.median():.3f}")
    b.metric("Median absolute radius error", f"{rows.absolute_pct.median():.1f}%")
    c.metric("IoU below 0.5", f"{poor.sum()} / {len(rows)}")
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    limit = 1.05 * scores[["predicted_px", "reference_px"]].max().max()
    ax.plot([0, limit], [0, limit], ls="--", color="#64748b", label="Equal radii")
    for flag, color, label in [(False, "#007b73", "IoU ≥ 0.5"), (True, "#bb5128", "IoU < 0.5")]:
        group = rows[poor == flag]
        ax.scatter(
            group.reference_px, group.predicted_px, s=22, alpha=0.8, color=color, label=label
        )
    ax.set(
        xlabel="Human radius (px)",
        ylabel="Measured radius (px)",
        xlim=(0, limit),
        ylim=(-0.02 * limit, limit),
    )
    ax.legend(frameon=False, fontsize=8)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Each dot represents one image. Points above the line have an overestimated radius. "
        "Dice and intersection over union (IoU) measure mask overlap, with 1 for a perfect match. "
        "The table starts with the lowest overlap. The replay uses k=3.0 regardless of this choice."
    )
    st.dataframe(rows.round(4).reset_index(drop=True))
    st.download_button("Download all mask scores", path.read_bytes(), "mask-scores.csv", "text/csv")


def render(root: Path = ROOT) -> None:
    st.subheader("Online MV3 replay")
    st.caption(
        "Historical 4TU images · no live microscope. Hours 0–25, sampled hourly. "
        "The model sees only the selected prefix. Bands pool training residuals across "
        "conditions at registered origins 4, 8, 12 and 16 h. Coverage elsewhere is exploratory."
    )
    external = root / "reports/experiments/external_masks/scores.csv"
    if (
        external.is_file()
        and (external.parent / "transfer/scores.csv").is_file()
        and st.checkbox("Show independent FaDu mask evaluation", key="external_mask_view")
    ):
        _external_masks(external)
        st.divider()
        st.markdown("#### MV3 replay controls")
    cache = root / "data/processed/mv3_online.json"
    if not cache.is_file():
        st.info("Prepare the MV3 measurements once from the repository root.")
        st.code("python scripts/download_datasets.py a549_mv3\npython scripts/prepare_mv3.py")
        return
    try:
        data = json.loads(cache.read_text())["series"]
        if not data:
            raise ValueError("No eligible MV3 series")
        uid = st.selectbox("Condition / spheroid", sorted(data), key="online_uid")
        series = data[uid]
        search = st.checkbox(
            "Search similar spheroids and select a radius model",
            value=True,
            help="Turn off to resume a legacy checkpoint.",
            key="online_search",
        )
        training = split(data, uid)
        prior = _training_prior(training, uid, search)
        resume_key = f"resume_state_{uid}_{search}"
        key = "online_time_" + uid
        if key not in st.session_state:
            st.session_state[key] = 4
        uploaded = st.file_uploader(
            "Resume a JSON checkpoint for this spheroid", type="json", key="resume_" + uid
        )
        if uploaded and st.button("Resume saved replay"):
            source = uploaded.getvalue().decode()
            payload = json.loads(source)["payload"]
            hour = payload["state"]["time"]
            if (
                payload["uid"] != uid
                or hour not in range(4, 26)
                or payload["prior"] != prior
                or payload["history"] != series[: int(hour) + 1]
            ):
                raise ValueError("Checkpoint does not match these measurements and fold")
            saved = OnlineTwin.load_checkpoint(source, through=hour)
            st.session_state[resume_key] = saved.checkpoint()
            st.session_state[key] = int(hour)
        if st.button("Reveal next hour", disabled=st.session_state[key] >= 25, key="online_next"):
            st.session_state[key] += 1
        end = st.slider("Last revealed hour", 4, 25, key=key)
        twin = OnlineTwin(uid, prior)
        states = []
        saved_text = st.session_state.get(resume_key)
        resume_at = json.loads(saved_text)["payload"]["state"]["time"] if saved_text else None
        for i in range(end + 1):
            twin.observe(series[i])
            states.append(twin.get_state())
            if i >= 4 and i < 25:
                twin.forecast(range(1, 26 - i))
            if i == resume_at:
                twin = OnlineTwin.load_checkpoint(saved_text, through=i)
        s = states[-1]
        st.caption("Registered evaluation origin" if end in ORIGINS else "Exploratory replay hour")
        col1, col2, col3 = st.columns(3)
        col1.metric("Visible frames", end + 1)
        col2.metric("Segmented core", s["core_status"])
        col3.metric("Settled forecasts", len(twin.scores))
        channel = st.selectbox("Trajectory", list(UNITS), key="online_channel")
        ledger = twin.ledger
        current = [f for f in ledger if f["origin"] == end]
        _plot(states, current, channel)
        st.caption(
            "Radius is connected area-equivalent radius. Extent is the texture q90. "
            "Speed is apparent extent change. Integrity is segmented area / initial area. "
            "Gaps are missing or censored. Apparent core loss may reflect segmentation."
        )
        if channel == "radius" and current and "search" in current[0]:
            _search_panel(current, series[: end + 1], training)
        if current:
            st.dataframe(
                pd.DataFrame(
                    [
                        dict(
                            hour=r["target"],
                            adaptive=r["prediction"][channel],
                            interval=r["interval90"].get(channel),
                            **(
                                {"selected": r["search"]["radius"], "model": r["search"]["model"]}
                                if channel == "radius" and "search" in r
                                else {}
                            ),
                            **({"decelerating": r["baseline"]} if channel == "radius" else {}),
                        )
                        for r in current
                    ]
                )
            )
        if st.checkbox("Inspect source images and core masks", key="online_masks"):
            _inspect_masks(root, uid, series[end - 1], series[end])
        with st.expander("Revealed observations, filtered parameters and QC"):
            st.dataframe(
                pd.DataFrame(
                    [dict(hour=r["time"], **r["observed"], flags=r["flags"]) for r in states]
                )
            )
            st.json(s)
        st.markdown("#### Previously issued forecasts scored on arrival")
        issued = {digest(f): f for f in ledger}
        rows = []
        for score in twin.scores:
            f = issued[score["issue_hash"]]
            actual = score["actual"][channel]
            error = score["error"].get(channel)
            rows.append(
                dict(
                    origin=f["origin"],
                    target=f["target"],
                    observed=actual,
                    adaptive=f["prediction"][channel],
                    absolute_error=abs(error) if error is not None else None,
                    flags=score["flags"],
                    **(
                        dict(
                            selected=f["search"]["radius"],
                            model=f["search"]["model"],
                            selected_absolute_error=abs(score["error"]["selected_radius"]),
                        )
                        if channel == "radius" and "search" in f
                        else {}
                    ),
                    **(
                        {"default_absolute_error": abs(f["baseline"] - actual)}
                        if channel == "radius"
                        else {}
                    ),
                )
            )
        if rows:
            scored = pd.DataFrame(rows[::-1])
            st.dataframe(scored)
            st.download_button(
                "Download scored rows",
                scored.to_csv(index=False),
                f"mv3-{channel}-scores.csv",
                "text/csv",
            )
        else:
            st.info("Reveal the next hour to score this forecast.")
        st.download_button(
            "Save checkpoint", twin.checkpoint(), "mv3-replay.json", "application/json"
        )
        st.download_button(
            "Export ledger and scores",
            json.dumps(dict(ledger=ledger, scores=twin.scores)),
            "mv3-ledger.json",
            "application/json",
        )
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        st.error(f"Cannot replay these measurements or checkpoint. {exc}")


if __name__ == "__main__":
    render()
