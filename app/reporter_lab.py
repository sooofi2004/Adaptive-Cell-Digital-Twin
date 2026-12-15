"""Track B CAGA12-GFP reporter kinetics view.

The observable is normalized reporter intensity, not cell number/density.
Pressure drop is an experimental condition; flow rate is a COMSOL covariate.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from digital_twin.data.reporter import kinetic

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports/experiments/reporter_kinetics.json"


def render_reporter_lab() -> None:
    st.header("Track B · CAGA12-GFP reporter kinetics")
    st.caption(
        "Independent signaling observable: normalized GFP intensity in a fixed "
        "spheroid ROI. It is not cell density or invasion-front radius."
    )
    if not RESULTS.exists():
        st.info(
            "The precomputed reporter fit table is not present in this checkout. "
            "See scripts/run_reporter_analysis.py and the interstitial-flow dataset manifest."
        )
        return

    report = json.loads(RESULTS.read_text())
    fits = report.get("fits", [])
    if not fits:
        st.warning("No reporter kinetic fits are available in the checked-in result table.")
        return

    labels = [
        f"{i + 1:02d} · {fit['condition']} · {fit['label']}"
        for i, fit in enumerate(fits)
    ]
    selected = st.selectbox(
        "Spheroid reporter series",
        list(range(len(fits))),
        format_func=lambda i: labels[i],
        key="reporter_series",
    )
    fit = fits[int(selected)]
    hours = np.asarray(fit["hours"], dtype=float)
    observed = np.asarray(fit["normalized"], dtype=float)
    predicted = kinetic(hours, float(fit["A"]), float(fit["tau_h"]))

    st.subheader("Observed reporter trajectory and first-order fit")
    chart = pd.DataFrame({
        "Measured normalized GFP": observed,
        "First-order fit": predicted,
    }, index=pd.Index(hours, name="time_h"))
    st.line_chart(chart)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Condition", fit["condition"])
    c2.metric("Initial signaling rate A/τ", f"{fit['initial_rate_per_h']:.3f} h⁻¹")
    c3.metric("Time constant τ", f"{fit['tau_h']:.1f} h")
    c4.metric("Fit RMSE", f"{fit['fit_rmse']:.3f}")

    if fit.get("A_at_bound", False):
        st.warning(
            "The fitted amplitude A reached its upper optimization bound. The derived "
            "initial rate and time constant are therefore boundary-sensitive and should "
            "not be interpreted as unconstrained mechanistic estimates."
        )

    aggregate = report.get("by_condition", {})
    if aggregate:
        rows = []
        for condition, summary in aggregate.items():
            rows.append({
                "Condition": condition,
                "Spheroid series (n)": summary["n"],
                "Mean initial rate (h⁻¹)": summary["initial_rate_mean_per_h"],
                "Mean τ (h)": summary["tau_mean_h"],
                "Amplitude at bound": (
                    f"{summary['n_A_at_bound']}/{summary['n']}"
                ),
                "Mean terminal fold change": summary["fold_change_end_mean"],
            })
        st.subheader("Condition-level kinetic summaries")
        table = pd.DataFrame(rows).set_index("Condition")
        st.dataframe(table, use_container_width=True)

        rates = table[["Mean initial rate (h⁻¹)"]]
        st.bar_chart(rates)

    forecasts = report.get("forecasts", [])
    if forecasts:
        st.subheader("Retrospective forecast error")
        forecast_table = pd.DataFrame(forecasts)
        forecast_table["series"] = (
            forecast_table["condition"] + " · " + forecast_table["label"]
        )
        forecast_table = forecast_table.set_index("series")[
            ["kinetic", "persistence", "linear"]
        ]
        st.caption("Errors are normalized RMSE; lower is better.")
        st.dataframe(forecast_table, use_container_width=True)
        forecast_means = report.get("forecast_mean", {})
        if forecast_means:
            st.bar_chart(pd.DataFrame.from_dict(
                forecast_means, orient="index", columns=["Mean normalized RMSE"]
            ))

    skipped = report.get("skipped_tables", [])
    if skipped:
        with st.expander("Dataset tables not represented"):
            st.write(skipped)

    st.warning(
        "This reporter measures TGF-β/Smad transcriptional activity. The flow-rate "
        "covariate comes from COMSOL simulation, not direct flow measurement. These "
        "first-order fits describe reporter kinetics; they do not prove a causal flow "
        "mechanism or predict clinical drug response."
    )
