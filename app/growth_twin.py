"""Research dashboard for projected diameter and growth of one spheroid."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from digital_twin.growth_validation import (
    calibration,
    fit,
    matrices,
    outcomes,
    references,
)

DATA = Path(__file__).resolve().parents[1] / "data/external/growth/plate21.csv"
st.set_page_config(page_title="Spheroid growth", layout="wide")
st.title("How fast is this spheroid growing?")
st.caption("FaDu and SAS · bright-field microscopy · in vitro only · no patient predictions")
frame = pd.read_csv(DATA)
meta, radii = matrices(frame)
grid = radii.columns.to_numpy()
line = st.sidebar.selectbox("Cell line", sorted(meta.group.unique()))
mode = st.sidebar.radio("Measurements", ["Replay a held-out well", "Enter a new series"])
if mode.startswith("Replay"):
    uid = st.sidebar.selectbox("Well", sorted(meta.index[meta.group == line]))
    keys = references(meta, uid)
    cutoff = st.sidebar.select_slider("Last day revealed", options=grid[2:-1].tolist(), value=7)
    values = radii.loc[uid, :cutoff].to_numpy()
    visible = frame[(frame.uid == uid) & (frame.time <= cutoff)]
    sensitive = (visible.high_px - visible.low_px) / visible.radius_px > 0.05
    flagged = visible.loc[sensitive | visible.border | visible.border_replaced, "time"].tolist()
    if flagged:
        st.warning(
            f"Check day(s) {flagged}. A border object was removed or the radius varies "
            "by more than 5% across thresholds. The forecast still includes these days."
        )
    st.sidebar.caption("The whole column of the selected well stays out of the reference set.")
else:
    uid = "unseen/new"
    keys = sorted(meta.index[meta.group == line])
    st.sidebar.write(
        "Enter equivalent diameters in pixels in the same imaging setup, starting on day 0."
    )
    st.sidebar.caption(
        "Days in order · 0, 3, 5, 7, 10, 12, 14. Enter at least three. No patient data."
    )
    raw = st.sidebar.text_input("Comma-separated diameters", value="")
    try:
        values = np.array([float(v) for v in raw.split(",")]) / 2
        if not (3 <= len(values) < len(grid) and np.isfinite(values).all() and (values > 0).all()):
            raise ValueError
    except ValueError:
        st.info("Enter 3 to 7 positive, finite diameters or choose replay.")
        st.stop()
    cutoff = int(grid[len(values) - 1])
    if any(np.allclose(values, x, atol=0.51, rtol=0) for x in radii.to_numpy()[:, : len(values)]):
        st.warning("These measurements match an archived well. Use replay to exclude its column.")
        st.stop()
    st.warning("Use matching resolution, timing and segmentation. Intervals may not transfer.")
bank = fit(radii, keys)
widths = calibration(meta.loc[keys], radii.loc[keys], keys, [cutoff])
twin = bank.start(uid)
for t, r in zip(grid[: len(values)], values, strict=True):
    twin.observe(t, r)
state = twin.state()
rows = []
for f in twin.forecast():
    day = int(f["target"])
    w = widths[cutoff, day]
    p = f["prediction"]
    rows.append(
        dict(
            day=day,
            **outcomes(p, values[-1], day - cutoff),
            low_diameter_px=2 * max(0.0, p - w),
            high_diameter_px=2 * (p + w),
            proportional_diameter_px=2
            * values[-1]
            * (radii.loc[keys, day] / radii.loc[keys, cutoff]).mean(),
            anchored_diameter_px=2
            * max(0.0, values[-1] + (radii.loc[keys, day] - radii.loc[keys, cutoff]).mean()),
        )
    )
pred = pd.DataFrame(rows).set_index("day")
day = st.sidebar.selectbox("Forecast for day", list(pred.index), index=len(pred) - 1)
r = pred.loc[day]
st.subheader(f"{line}   /   day {cutoff} → day {day}")
if cutoff == 14:
    st.warning("Day 14 forecasts are exploratory. This origin was outside the benchmark.")
a, b, c = st.columns(3)
a.metric(
    "Predicted equivalent diameter", f"{r.diameter_px:.1f} px", f"{r.diameter_change_pct:+.1f}%"
)
b.metric("Projected area change", f"{r.area_change_pct:+.1f}%")
c.metric("Average radial change", f"{r.radial_speed_px_per_time:+.2f} px/day")
st.write(
    f"Last measured diameter **{2 * values[-1]:.1f} px**. Day {day} empirical 90% band "
    f"**{r.low_diameter_px:.1f}–{r.high_diameter_px:.1f} px**. "
    f"The proportional forecast gives **{r.proportional_diameter_px:.1f} px** "
    f"and the anchored forecast gives **{r.anchored_diameter_px:.1f} px**."
)
st.caption(
    "All changes are relative to the last revealed day. The three outputs use one outline. "
    "The band comes from past errors in other columns and has no guaranteed coverage."
)
reveal = False
if mode.startswith("Replay"):
    reveal = st.checkbox(
        "Show subsequent measurements and score this forecast",
        value=False,
        key=f"show-{uid}-{cutoff}",
    )
fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
ax.plot(grid[: len(values)], 2 * values, "o-", color="#122f47", label="Observed")
ax.plot(
    [cutoff, *pred.index], [2 * values[-1], *pred.diameter_px], "o-", color="#008477", label="Twin"
)
ax.fill_between(
    pred.index, pred.low_diameter_px, pred.high_diameter_px, color="#57b9ab", alpha=0.22
)
ax.plot(pred.index, pred.proportional_diameter_px, "--", color="#a66221", label="Proportional")
ax.axvline(cutoff, color="#999999", ls=":")
if reveal:
    actual = 2 * radii.loc[uid, pred.index]
    ax.plot(pred.index, actual, "x", ms=9, color="#923c59", label="Later measurements")
    pred["actual_diameter_px"] = actual
    pred["proportional_error_px"] = (pred.proportional_diameter_px - actual).abs()
    pred["absolute_error_px"] = (pred.diameter_px - actual).abs()
    st.write(
        f"Observed on day {day} · **{actual[day]:.1f} px**. Absolute error · "
        f"**{pred.loc[day, 'absolute_error_px']:.1f} px**."
    )
ax.set(xlabel="Day", ylabel="Equivalent diameter (px)", xticks=grid)
ax.legend(frameon=False, ncol=2)
ax.spines[["top", "right"]].set_visible(False)
st.pyplot(fig)
plt.close(fig)
st.caption(
    f"{len(keys)} reference wells · latest interval velocity estimate "
    f"{state['velocity']:.2f} px/day (model SD {state['velocity_sd']:.2f}). "
    "This measures the projected boundary, not single-cell movement."
)
with st.expander("Full forecast and measurement notes"):
    st.dataframe(pred.round(2))
    st.write(
        "The equivalent diameter is the diameter of a circle with the segmented area. "
        "Percentage changes in projected area and diameter differ. These estimates do not measure "
        "cell density, division rate, viability, 3D volume or clinical response."
    )
    st.write(
        "One plate from [BioImage Archive S-BIAD2312](https://doi.org/10.6019/S-BIAD2312). "
        "Reference wells extend through day 17. Use matching conditions for new series."
    )
st.download_button("Download forecast", pred.to_csv().encode(), "growth_forecast.csv", "text/csv")
