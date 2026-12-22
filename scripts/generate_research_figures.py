"""Research figures for Tracks A and B, with captions and an input manifest.

    python scripts/generate_research_figures.py \
        [--phenotypes reports/experiments/phase16/spatial_phenotypes_real_evaluation.json] \
        [--only fig1 fig6] [--out reports/figures/research]

Every figure is a vector PDF and a 400 dpi PNG, 7.2 in wide. Inputs are committed result
tables and the vendored oxygen workbooks; nothing is trained here.

  fig1_mv3_forecasts            radius history, forecasts and retrospective truth
  fig1s_mv3_all_spheroids       the same at 8 h for every usable spheroid
  fig2_forecast_comparison      error by horizon and per spheroid, all methods
  fig3_parameter_trajectories   prefix-wise front parameters and identifiability
  fig4_phenotype_trajectories   Phase 16 phenotypes (needs --phenotypes)
  fig5_phenotype_summary        last-frame phenotypes by condition (needs --phenotypes)
  fig6_oxygen_radii             melanoma zone radii by cell line and oxygen scenario
  fig6s_oxygen_fractions        the corresponding 2-D area fractions
  fig7_track_a_operator         Fisher-KPP solver and PI-DeepONet, stored results

fig4 and fig5 need the raw MV3 images (0.85 GB) through
``scripts/evaluate_spatial_phenotypes.py``; without its output they are skipped and
listed as skipped in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from digital_twin.figure_data import (  # noqa: E402
    bootstrap_mean_ci,
    check_against_registered_errors,
    default_front_forecasts,
    median_error_spheroids,
    prefix_parameters,
    radius_series,
    spheroid_rmse,
)
from digital_twin.oxygen_adaptation import (  # noqa: E402
    SCENARIO_CONDITION_CODES,
    canonicalize_oxygen_measurements,
)

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "reports/experiments"
RADII = EXP / "spheroid_radius_px.csv"
ROWS = EXP / "phase12/real_evaluation_rows.csv"
OXYGEN = sorted((ROOT / "data/external/oxygen_adaptation/raw").glob("*.xlsx"))
ORIGINS = (4, 8, 12, 16)
WIDTH = 7.2
GREY, DARK, BLUE = "#6b6b6b", "#222222", "#0072B2"
CONDITIONS = {  # label, colour, marker
    "control": ("Control", "#0072B2", "o"),
    "mmp_inhibitor": ("MMP inhibitor", "#D55E00", "s"),
    "tgf_beta": ("TGF-β", "#8E5A9E", "^"),
}
METHODS = {  # label, colour, dash
    "repo_decelerating": ("Decelerating front (default)", BLUE, "-"),
    "repo_diffusive": ("Square-root front", "#009E73", "--"),
    "repo_constant": ("Constant-speed front", "#B8860B", "-."),
    "pooled_condition_prior": ("Condition prior only", "#999999", ":"),
    "sequential_csidt": ("Sequential state twin", "#D55E00", (0, (5, 1, 1, 1))),
    "persistence": ("Persistence", DARK, (0, (1, 1))),
    "onset_decelerating": ("Onset + decelerating fit", "#999999", ":"),
    "hybrid_regime": ("Hybrid-regime fit", "#999999", ":"),
    "linear_last_window": ("Last-window line", "#999999", ":"),
    "onset_linear": ("Onset + linear fit", "#999999", ":"),
}
SCENARIOS = {
    "normoxia_21pct_all_days": "21 % O₂",
    "hypoxia_2pct_all_days": "2 % O₂",
    "deoxygenation_21_to_2pct_after_day2": "21 → 2 % (day 2)",
    "reoxygenation_2_to_21pct_after_day2": "2 → 21 % (day 2)",
    "reoxygenation_2_to_21pct_after_day4": "2 → 21 % (day 4)",
}
CELL_LINES = {"WM164": "WM164", "WM793": "WM793b", "WM983": "WM983b"}


def style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def letter(ax, text: str, x: float = -0.16) -> None:
    ax.text(x, 1.05, text, transform=ax.transAxes, fontweight="bold", fontsize=10,
            va="bottom", ha="left")


def name_of(key) -> str:
    return f"{CONDITIONS[key[0]][0]} {key[1]}"


# ---------------------------------------------------------------- Track B forecasts


def mv3():
    rows = pd.read_csv(ROWS)
    radii = radius_series(pd.read_csv(RADII))
    keys = sorted(set(zip(rows["condition"], rows["spheroid"], strict=True)))
    forecasts = default_front_forecasts(radii, keys, ORIGINS)
    worst = check_against_registered_errors(forecasts, rows)
    return rows, radii, keys, forecasts, worst


def draw_forecast(ax, radius, forecasts, key, origin) -> None:
    hours = np.arange(radius.size)
    case = forecasts[(forecasts["condition"] == key[0]) & (forecasts["spheroid"] == key[1])
                     & (forecasts["origin_frame"] == origin)]
    ax.axvline(origin, color="#cccccc", lw=0.8, zorder=0)
    ax.axhline(radius[origin], xmin=0, xmax=1, color="none")
    ax.plot([origin, hours[-1]], [radius[origin]] * 2, color=GREY, lw=1.0, ls=(0, (1, 1)))
    ax.plot(np.r_[origin, origin + case["horizon_h"]],
            np.r_[radius[origin], case["forecast_px"]], color=BLUE, lw=1.6)
    ax.plot(hours[: origin + 1], radius[: origin + 1], "o", ms=2.8, color=DARK)
    ax.plot(hours[origin + 1:], radius[origin + 1:], "o", ms=2.8, mfc="white", mec=DARK, mew=0.7)


def forecast_legend(fig, y: float) -> None:
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=4, color=DARK, label="Observed, available"),
        Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=DARK,
               label="Observed later, scoring only"),
        Line2D([], [], color=BLUE, lw=1.6, label="Forecast"),
        Line2D([], [], color=GREY, lw=1.0, ls=(0, (1, 1)), label="Persistence"),
    ], loc="lower center", ncol=4, bbox_to_anchor=(0.5, y), handlelength=1.8)


def fig1(_args):
    rows, radii, keys, forecasts, worst = mv3()
    errors = spheroid_rmse(rows)
    chosen = median_error_spheroids(errors, "repo_decelerating")
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 5.0), sharex=True, sharey="row")
    for r, key in enumerate(chosen):
        for c, origin in enumerate(ORIGINS):
            ax = axes[r, c]
            draw_forecast(ax, radii[key], forecasts, key, origin)
            ax.margins(y=0.08)
            if r == 0:
                ax.set_title(f"Forecast from {origin} h")
        axes[r, 0].set_ylabel(f"{name_of(key)}\ncore radius (px)")
        letter(axes[r, 0], "abc"[r], x=-0.42)
    fig.supxlabel("Time (h)", fontsize=9, y=0.03)
    fig.subplots_adjust(hspace=0.16, wspace=0.08, bottom=0.12)
    forecast_legend(fig, -0.03)
    rmse = errors[errors["method"] == "repo_decelerating"].set_index(["condition", "spheroid"])
    listed = "; ".join(f"{name_of(k)}, RMSE {rmse.loc[k, 'rmse']:.3f} R0" for k in chosen)
    return fig, (
        "Default MV3 forecasts at the four registered origins. One spheroid per condition, "
        "chosen by rule: the median forecast error of its condition "
        f"({listed}). The forecast is the mean decelerating-front "
        "law of the other same-condition spheroids, anchored at the last available radius; "
        "it has no calibrated interval, so none is drawn. Open circles were never available "
        "to the forecast. The front parameters come from complete series of the training "
        "spheroids only. Radius is the equivalent radius of the connected textured core in "
        "pixels (no µm calibration). In the TGF-β spheroid the forecast coincides with "
        "persistence and misses the later loss of the core. Forecasts recomputed from the "
        f"radius table; largest difference from the registered errors {worst:.1e} R0."
    ), [RADII, ROWS]


def fig1s(_args):
    rows, radii, keys, forecasts, _ = mv3()
    fig, axes = plt.subplots(3, 5, figsize=(WIDTH, 5.0), sharex=True)
    for r, condition in enumerate(CONDITIONS):
        for ax, key in zip(axes[r], [k for k in keys if k[0] == condition], strict=True):
            draw_forecast(ax, radii[key], forecasts, key, 8)
            ax.set_title(name_of(key), fontsize=8)
            ax.margins(y=0.08)
        axes[r, 0].set_ylabel("Core radius (px)")
    fig.supxlabel("Time (h)", fontsize=9, y=0.03)
    fig.subplots_adjust(hspace=0.32, wspace=0.36, bottom=0.12)
    forecast_legend(fig, -0.03)
    return fig, (
        "Forecasts from 8 h for all 15 usable spheroids (5 per condition); y-axes differ. "
        "Same forecast rule and symbols as Figure 1. In all five TGF-β spheroids the "
        "forecast is nearly flat: the training spheroids lose their core, so their fitted "
        "front speed is close to zero."
    ), [RADII, ROWS]


def fig2(_args):
    rows = pd.read_csv(ROWS)
    n = rows.groupby(["condition", "spheroid"]).ngroups
    by_horizon = spheroid_rmse(rows, by=("horizon_h",))
    overall = spheroid_rmse(rows).pivot(index=["condition", "spheroid"], columns="method",
                                        values="rmse")
    focal = ("repo_decelerating", "repo_diffusive", "repo_constant", "sequential_csidt",
             "persistence")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.5), width_ratios=(1.0, 0.95))
    a.axvline(9.5, color="#aaaaaa", lw=0.8)
    for method in focal:
        label, colour, dash = METHODS[method]
        table = by_horizon[by_horizon["method"] == method].pivot(
            index="horizon_h", columns=["condition", "spheroid"], values="rmse")
        stats = np.array([bootstrap_mean_ci(v) for v in table.to_numpy()])
        if method in ("repo_decelerating", "persistence"):
            a.fill_between(table.index, stats[:, 1], stats[:, 2], color=colour, alpha=0.15, lw=0)
        a.plot(table.index, stats[:, 0], color=colour, ls=dash,
               lw=2.0 if method == "repo_decelerating" else 1.3, label=label)
    a.set(xlabel="Forecast horizon (h)", ylabel="RMSE (initial radii, R₀)", xlim=(0.6, 21.4))
    a.set_ylim(bottom=0)
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1, handlelength=2.6)
    a.set_title("Error grows with horizon")
    order = overall.mean().sort_values(ascending=False).index
    rng = np.random.default_rng(0)
    for y, method in enumerate(order):
        for condition, (_, colour, marker) in CONDITIONS.items():
            values = overall.loc[condition, method].to_numpy()
            b.plot(values, y + rng.uniform(-0.2, 0.2, values.size), marker, ms=3.4, color=colour,
                   alpha=0.75, mew=0)
        mean, low, high = bootstrap_mean_ci(overall[method])
        b.plot([low, high], [y, y], color=DARK, lw=1.2, zorder=3)
        b.plot(mean, y, "D", ms=4.5, mfc="white", mec=DARK, mew=1.1, zorder=4)
    b.set_yticks(range(len(order)), [METHODS[m][0] for m in order])
    b.tick_params(axis="y", labelsize=8, length=0)
    b.set(xscale="log", xlabel="RMSE per spheroid (R₀, log scale)")
    b.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    b.minorticks_off()
    b.set_title("TGF-β spheroids carry the largest errors")
    b.legend(handles=[
        *(Line2D([], [], marker=m, ls="", ms=4, color=c, label=text)
          for text, c, m in CONDITIONS.values()),
        Line2D([], [], marker="D", color=DARK, mfc="white", ms=4.5, label="Mean, 95 % CI"),
    ], loc="upper center", bbox_to_anchor=(0.4, -0.17), ncol=2, columnspacing=1.2)
    letter(a, "a")
    letter(b, "b", x=-0.62)
    fig.subplots_adjust(wspace=0.75)
    default = overall["repo_decelerating"]
    gain, low, high = bootstrap_mean_ci(overall["persistence"] - default)
    split = {c: float((overall["persistence"] - default).loc[c].mean()) for c in CONDITIONS}
    half, half_low, half_high = bootstrap_mean_ci(overall["repo_diffusive"] - default)
    return fig, (
        f"Registered Phase 12 forecasts, n = {n} spheroids (5 per condition); the spheroid is "
        "the unit. a, RMSE per spheroid and horizon, averaged over spheroids; bands are 95 % "
        "percentile bootstrap intervals over spheroids, shown for two methods. All four "
        "origins contribute up to 9 h; right of the grey line fewer origins remain (only the "
        "4 h origin beyond 17 h), so the curve mixes horizon and origin. b, RMSE over all "
        "origins and horizons. Paired reduction of the default against persistence: "
        f"{gain:.3f} R0 (95 % interval {low:.3f} to {high:.3f}); by condition "
        f"{split['control']:.3f} (control), {split['mmp_inhibitor']:.3f} (MMP inhibitor) and "
        f"{split['tgf_beta']:.3f} (TGF-β). Against the square-root front: {half:.3f} R0 "
        f"({half_low:.3f} to {half_high:.3f}). Intervals ignore multiple comparisons and any "
        "shared batch, whose identity is unknown."
    ), [ROWS]


def fig3(_args):
    rows, radii, keys, _, _ = mv3()
    chosen = median_error_spheroids(spheroid_rmse(rows), "repo_decelerating")
    table = prefix_parameters(radii, keys)
    labels = {"speed_px_per_h": "Initial front speed\n(px h⁻¹)", "tau_h": "Deceleration\ntime (h)"}
    fig = plt.figure(figsize=(WIDTH, 5.4))
    grid = fig.add_gridspec(3, 3, height_ratios=(1, 1, 0.85), hspace=0.62, wspace=0.28)
    for r, (parameter, label) in enumerate(labels.items()):
        for c, key in enumerate(chosen):
            ax = fig.add_subplot(grid[r, c])
            case = table[(table["condition"] == key[0]) & (table["spheroid"] == key[1])
                         & (table["parameter"] == parameter)]
            colour = CONDITIONS[key[0]][1]
            ax.fill_between(case["frame"], case["lower90"], case["upper90"], color=colour,
                            alpha=0.18, lw=0)
            ax.plot(case["frame"], case["estimate"], color=colour, lw=1.0)
            for flag, face in ((True, colour), (False, "white")):
                part = case[case["data_identifiable"] == flag]
                ax.plot(part["frame"], part["estimate"], "o", ms=3.4, mfc=face, mec=colour,
                        mew=0.8)
            ax.axhline(case["prior_mean"].iloc[0], color=GREY, lw=0.9, ls=(0, (4, 2)))
            ax.set_yscale("log")
            low, high = ax.get_ylim()
            steps = [1e-6, 1e-4, 1e-2, 1, 100] if high / low > 1e3 else [
                m * 10.0**e for e in range(-2, 3)
                for m in ((1, 2, 5) if high / low > 5 else (1, 1.5, 2, 3, 4, 5, 6, 8))]
            ticks = [t for t in steps if low <= t <= high]
            ax.set_yticks(ticks, [f"{t:g}" if t >= 0.01 else f"$10^{{{np.log10(t):.0f}}}$"
                                  for t in ticks])
            ax.minorticks_off()
            if c == 0:
                ax.set_ylabel(label)
                letter(ax, "ab"[r], x=-0.36)
            if r == 0:
                ax.set_title(name_of(key))
            ax.set_xlabel("Last frame used (h)")
    ax = fig.add_subplot(grid[2, :2])
    share = table.groupby(["parameter", "frame"])["data_identifiable"].sum().unstack(0)
    ax.plot(share.index, share["speed_px_per_h"], "o-", ms=3, lw=1.3, color=DARK,
            label="Front speed")
    ax.plot(share.index, share["tau_h"], "s--", ms=3, lw=1.3, color="#B8860B",
            label="Deceleration time")
    ax.set(xlabel="Last frame used (h)", ylabel="Identified\n(of 15)", ylim=(0, 15.6))
    ax.set_yticks([0, 5, 10, 15])
    ax.legend(loc="lower right")
    letter(ax, "c", x=-0.157)
    fig.legend(handles=[
        Line2D([], [], marker="o", color=GREY, mfc=GREY, ms=4, label="Identified by the data"),
        Line2D([], [], marker="o", color=GREY, mfc="white", ms=4, label="Not identified"),
        Patch(color=GREY, alpha=0.25, lw=0, label="Local 90 % interval"),
        Line2D([], [], color=GREY, lw=0.9, ls=(0, (4, 2)), label="Training prior mean"),
    ], loc="center left", bbox_to_anchor=(0.66, 0.18))
    final = share.iloc[-1]
    return fig, (
        "Decelerating-front parameters refitted on every growing prefix with the optional "
        "adaptive twin's estimator (y-axes differ; the default forecast engine does not update its "
        "parameters). a, b, same three spheroids as Figure 1. Intervals are local Gaussian "
        "approximations in log space under an assumed measurement SD of 2 % of R0, because "
        "the committed radius table has none; they are not calibrated. Identification is the "
        "estimator's data-only criterion; unidentified values are set mainly by the prior. "
        f"c, all 15 usable spheroids: at 25 h {int(final['speed_px_per_h'])} have an "
        f"identified speed and {int(final['tau_h'])} an identified deceleration time. For "
        "a shrinking core this law cannot fit, and its parameters have no biological reading."
    ), [RADII, ROWS]


# ---------------------------------------------------------------- Phase 16 phenotypes

PHENOTYPES = {  # label, scale, log axis
    "core_area_px2": ("Core area\n(10³ px²)", 1e-3),
    "invasion_burden_ratio": ("Dispersed /\ncore area", 1.0),
    "dispersed_texture_area_px2": ("Dispersed area\n(10³ px²)", 1e-3),
    "angular_occupancy_cv": ("Angular\noccupancy CV", 1.0),
    "front_roughness_cv": ("Front\nroughness CV", 1.0),
}


def load_phenotypes(path: Path) -> dict:
    report = json.loads(path.read_text())
    if report.get("feature_version") != "mv3_spatial_phenotype_v3":
        raise ValueError(f"unsupported phenotype version {report.get('feature_version')!r}")
    return report


def frame_state(item: dict, feature: str) -> tuple[np.ndarray, np.ndarray]:
    """Edge-censored frames, and frames whose burden denominator is too small."""
    censored = np.array(item["frame_edge_clipped"], dtype=bool)
    weak = ~np.array(item["invasion_burden_denominator_ok"], dtype=bool)
    return censored, weak if feature == "invasion_burden_ratio" else np.zeros_like(weak)


def fig4(args):
    report = load_phenotypes(args.phenotypes)
    fig, axes = plt.subplots(len(PHENOTYPES), 3, figsize=(WIDTH, 7.6), sharex=True, sharey="row")
    for c, (condition, (label, colour, _)) in enumerate(CONDITIONS.items()):
        items = [i for i in report["spheroids"] if i["condition"] == condition]
        axes[0, c].set_title(f"{label} (n = {len(items)})")
        for r, (feature, (ylabel, scale)) in enumerate(PHENOTYPES.items()):
            ax = axes[r, c]
            for item in items:
                hours = np.array(item["t_h"], dtype=float)
                values = np.array(item["features"][feature], dtype=float) * scale
                censored, weak = frame_state(item, feature)
                ax.plot(hours, values, color=colour, lw=0.7, alpha=0.5)
                good = ~censored & ~weak
                ax.plot(hours[good], values[good], "o", ms=2.4, color=colour, mew=0)
                ax.plot(hours[censored & ~weak], values[censored & ~weak], "o", ms=2.6,
                        mfc="white", mec=colour, mew=0.6)
                ax.plot(hours[weak], values[weak], "x", ms=3.2, color=DARK, mew=0.8)
            if feature == "invasion_burden_ratio":
                ax.set_yscale("symlog", linthresh=0.1)
            if c == 0:
                ax.set_ylabel(ylabel)
                letter(ax, "abcde"[r], x=-0.36)
    fig.supxlabel("Time (h)", fontsize=9, y=0.055)
    fig.legend(handles=[
        Line2D([], [], marker="o", color=GREY, ms=4, label="Complete field of view"),
        Line2D([], [], marker="o", color=GREY, mfc="white", ms=4, label="Edge-censored frame"),
        Line2D([], [], marker="x", ls="", color=DARK, ms=4,
               label="Ratio not interpretable (small core)"),
    ], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(hspace=0.16, wspace=0.08, bottom=0.11)
    counts = report["frame_flag_counts"]
    return fig, (
        "Phase 16 image phenotypes of every usable MV3 spheroid (one line each; mean over "
        "three texture thresholds). Two-dimensional bright-field texture descriptors, not "
        "cell counts or cell tracks. Open symbols: the field of view truncates the frame "
        f"({counts['frame_edge_clipped']} of {counts['n_frames']} frames), so extent-related "
        "values are lower bounds or biased. Crosses: the core is below a quarter of its "
        "frame-0 area at one or more thresholds, an assumed limit below which the ratio "
        "mainly reflects core loss; values are shown, not removed. The ratio axis is linear "
        "below 0.1 and logarithmic above."
    ), [args.phenotypes]


def fig5(args):
    report = load_phenotypes(args.phenotypes)
    features = {k: v for k, v in PHENOTYPES.items() if k != "core_area_px2"}
    features["core_circularity"] = ("Core\ncircularity", 1.0)
    features["dispersed_texture_fraction"] = ("Dispersed share\nof texture", 1.0)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.4))
    counts = {}
    for panel, (ax, (feature, (ylabel, scale))) in enumerate(
        zip(axes.flat, features.items(), strict=True)
    ):
        for x, (condition, (_, colour, marker)) in enumerate(CONDITIONS.items()):
            items = [i for i in report["spheroids"] if i["condition"] == condition]
            values = np.array([i["features"][feature][-1] for i in items], dtype=float) * scale
            state = [frame_state(i, feature) for i in items]
            censored = np.array([s[0][-1] for s in state], dtype=bool)
            weak = np.array([s[1][-1] for s in state], dtype=bool)
            offset = np.linspace(-0.2, 0.2, len(items))
            good = ~censored & ~weak & np.isfinite(values)
            counts[condition] = (int((~censored).sum()), len(items))
            ax.plot(x + offset[good], values[good], marker, ms=4.5, color=colour, mew=0)
            hollow = censored & ~weak
            ax.plot(x + offset[hollow], values[hollow], marker, ms=4.5, mfc="white", mec=colour)
            ax.plot(x + offset[weak], values[weak], "x", ms=4.5, color=DARK)
            if good.sum() >= 2:
                ax.plot([x - 0.3, x + 0.3], [np.median(values[good])] * 2, color=DARK, lw=1.6)
        if feature == "invasion_burden_ratio":
            ax.set_yscale("symlog", linthresh=0.1)
        ax.set_xticks(range(3), [
            f"{label.replace('inhibitor', 'inh.')}\n{counts[c][0]}/{counts[c][1]}"
            for c, (label, _, _) in CONDITIONS.items()
        ])
        ax.set(xlim=(-0.5, 2.5), ylabel=ylabel)
        ax.margins(y=0.1)
        letter(ax, "abcdef"[panel], x=-0.32)
    fig.subplots_adjust(hspace=0.5, wspace=0.5)
    return fig, (
        "Phase 16 phenotypes at the last frame, one symbol per spheroid. Under each "
        "condition (MMP inh.: MMP inhibitor): spheroids without edge censoring / usable "
        "spheroids. Bars are medians of "
        "filled symbols, drawn when at least two remain. Open: edge-censored; cross: ratio "
        "not interpretable (small core); neither enters the median. Descriptive only: no "
        "test was made, and condition may be confounded with an unrecorded batch."
    ), [args.phenotypes]


# ---------------------------------------------------------------- oxygen reference


def oxygen() -> pd.DataFrame:
    table = pd.concat([
        canonicalize_oxygen_measurements(pd.read_excel(p), source_file=p.name) for p in OXYGEN
    ], ignore_index=True)
    return table[table["radial_order_valid"]]


def oxygen_grid(draw, table, height):
    fig, axes = plt.subplots(3, 5, figsize=(WIDTH, height), sharex=True, sharey="row")
    for r, line in enumerate(CELL_LINES):
        for c, scenario in enumerate(SCENARIOS):
            ax = axes[r, c]
            if r == 0:
                ax.set_title(SCENARIOS[scenario], fontsize=8)
            if scenario not in SCENARIO_CONDITION_CODES[line]:
                ax.set_axis_off()
                ax.text(0.5, 0.5, "not defined\nin source", transform=ax.transAxes,
                        ha="center", va="center", color=GREY, fontsize=8)
                continue
            subset = table[(table["cell_line"] == line)
                           & table["scenario_memberships"].str.split(";").map(
                               lambda names, s=scenario: s in names)]
            draw(ax, subset)
            ax.set_xticks([0, 2, 4, 6, 8])
            ax.margins(x=0.06)
            if c == 3 and r == 1:
                ax.tick_params(labelbottom=True)
            if c == 4 and r == 1:
                ax.tick_params(labelbottom=True)
    fig.supxlabel("Day of measurement", fontsize=9, y=0.03)
    return fig, axes


def oxygen_counts(table) -> str:
    per_day = table.groupby(["cell_line", "condition_code", "time_days"]).size()
    lines = ", ".join(f"{CELL_LINES[k]} {v}" for k, v in table["cell_line"].value_counts(
        sort=False).items())
    return (f"n = {len(table)} spheroid measurements ({lines}; {per_day.min()} to "
            f"{per_day.max()} per condition and day)")


OXYGEN_CAVEAT = (
    "Different spheroids are measured on different days (cross-sectional): lines join "
    "medians and are not trajectories. Scenarios share their early measurements. The "
    "workbooks list one experiment ID per cell line, so there is no replication at the "
    "experiment level and no test is made. Published processed measurements of Murphy et "
    "al., doi:10.1371/journal.pcbi.1010833, kept separate from the MV3 data."
)


def fig6(_args):
    table = oxygen()
    zones = {"outer_radius_um": ("Outer", DARK, "o", "-"),
             "inhibited_boundary_radius_um": ("Growth-inhibited", BLUE, "s", "--"),
             "necrotic_core_radius_um": ("Necrotic core", "#D55E00", "^", "-.")}

    def draw(ax, subset):
        for column, (_, colour, marker, dash) in zones.items():
            ax.plot(subset["time_days"], subset[column], marker, ms=2.0, color=colour,
                    alpha=0.3, mew=0)
            medians = subset.groupby("time_days")[column].median()
            ax.plot(medians.index, medians, marker=marker, ms=3.6, color=colour, lw=1.2, ls=dash)

    fig, axes = oxygen_grid(draw, table, 5.0)
    for r, label in enumerate(CELL_LINES.values()):
        axes[r, 0].set_ylabel(f"{label}\nradius (µm)")
        axes[r, 0].set_ylim(bottom=-12)
    fig.legend(handles=[Line2D([], [], color=c, marker=m, ls=d, ms=4, lw=1.2, label=text)
                        for text, c, m, d in zones.values()],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), handlelength=2.6)
    fig.subplots_adjust(hspace=0.16, wspace=0.08, bottom=0.12)
    return fig, (
        f"Zone radii of melanoma spheroids by oxygen scenario; {oxygen_counts(table)}. Small "
        f"symbols are spheroids, large symbols medians. {OXYGEN_CAVEAT}"
    ), OXYGEN


def fig6s(_args):
    table = oxygen()
    zones = {"necrotic_core_area_fraction_2d": ("Necrotic core", "#D55E00", ""),
             "growth_inhibited_region_area_fraction_2d": ("Growth-inhibited", "#9CC4E4", "///"),
             "proliferative_rim_area_fraction_2d": ("Outer rim", "#4d4d4d", "")}

    def draw(ax, subset):
        means = subset.groupby("time_days")[list(zones)].mean()
        base = np.zeros(len(means))
        for column, (_, colour, hatch) in zones.items():
            ax.bar(means.index, means[column], bottom=base, width=0.75, color=colour,
                   hatch=hatch, edgecolor="white", lw=0.4)
            base += means[column].to_numpy()

    fig, axes = oxygen_grid(draw, table, 4.6)
    for r, label in enumerate(CELL_LINES.values()):
        axes[r, 0].set_ylabel(f"{label}\narea fraction")
        axes[r, 0].set_ylim(0, 1.02)
        axes[r, 0].set_yticks([0, 0.5, 1])
    fig.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="white", label=text)
                        for text, c, h in zones.values()],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(hspace=0.16, wspace=0.08, bottom=0.12)
    return fig, (
        "Mean 2-D cross-sectional area fractions derived from the radii of Figure 6 "
        f"((r/R)² differences; they sum to one); {oxygen_counts(table)}. Geometric proxies, "
        "not cell fractions, viability or volume fractions. 'Outer rim' is the zone outside "
        f"the growth-inhibited boundary. {OXYGEN_CAVEAT}"
    ), OXYGEN


# ---------------------------------------------------------------- Track A


def fig7(_args):
    loo_path = EXP / "phase2/loo/per_fold_rmse.csv"
    block_path = EXP / "phase2/operator/per_fold_rmse.csv"
    runs_path = EXP / "phase5/runs.csv"
    loo, block = pd.read_csv(loo_path), pd.read_csv(block_path)
    runs = pd.read_csv(runs_path).set_index("run")["primary"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.1), width_ratios=(1, 1.15))
    names = {"persistence": "Persistence", "enkf_state_params": "State +\nparameter\nfilter",
             "offline_pde": "Fisher–KPP,\ntraining\nprior",
             "offline_pde_corrected": "Fisher–KPP\n+ learned\ncorrection"}
    values = loo[list(names)].to_numpy()
    for row in values:
        a.plot(range(len(names)), row, "o-", ms=3, lw=0.6, color="#9a9a9a")
    a.plot(range(len(names)), values.mean(0), "_", ms=22, mew=2.2, color=BLUE)
    a.set_xticks(range(len(names)), names.values())
    a.set(ylabel="Density RMSE (cells mm⁻²)", xlim=(-0.4, 3.4), ylim=(0, 850))
    a.set_title(f"All {len(loo)} experiments, each held out")
    groups = [("PI-DeepONet", "pi_s", "#D55E00"), ("Data-only\nDeepONet", "data_s", "#B8860B"),
              ("Residual\nPI-DeepONet", "res_pi_s", "#D55E00")]
    for x, (_, prefix, colour) in enumerate(groups):
        seeds = runs[[f"{prefix}{s}" for s in range(3)]].to_numpy()
        b.plot(x + np.array([-0.12, 0, 0.12]), seeds, "o", ms=4, color=colour)
        b.plot([x - 0.27, x + 0.27], [seeds.mean()] * 2, color=DARK, lw=1.6)
    solver, persistence = block["offline_pde"].mean(), block["persistence"].mean()
    for value, text, colour in ((persistence, "Persistence", DARK),
                                (solver, "Fisher–KPP solver", BLUE)):
        b.axhline(value, color=colour, lw=1.2, ls=(0, (4, 2)))
        b.text(2.42, value + 10, text, color=colour, ha="right", va="bottom", fontsize=8)
    b.set_xticks(range(3), [g[0] for g in groups])
    b.set(ylabel="Density RMSE (cells mm⁻²)", xlim=(-0.45, 2.45), ylim=(0, 900))
    b.set_title("Experiments 2 and 7 held out: operators")
    for ax in (a, b):
        ax.tick_params(axis="x", labelsize=7.0, length=0)
    letter(a, "a", x=-0.2)
    letter(b, "b", x=-0.2)
    fig.subplots_adjust(wspace=0.3)
    means = {p: runs[[f"{p}{s}" for s in range(3)]].mean() for p in ("pi_s", "data_s", "res_pi_s")}
    return fig, (
        "Track A (MDCK monolayer expansion, not cancer) from stored results; nothing was "
        "retrained. a, one line per held-out experiment (n = 8), blue bars are means "
        f"(persistence {loo['persistence'].mean():.0f}, Fisher–KPP "
        f"{loo['offline_pde'].mean():.0f}, corrected {loo['offline_pde_corrected'].mean():.0f}). "
        "b, points are three training seeds, each averaged over the only two held-out "
        f"experiments; black bars are seed means ({means['pi_s']:.0f}, {means['data_s']:.0f}, "
        f"{means['res_pi_s']:.0f}); lines are the solver ({solver:.0f}) and persistence "
        f"({persistence:.0f}) on the same two experiments. No learned operator reaches the "
        "solver it emulates, and with two test experiments no comparison in b can be called "
        "significant. Primary RMSE of protocol v2 (origins 6 to 48 frames)."
    ), [loo_path, block_path, runs_path]


FIGURES = {
    "fig1": ("fig1_mv3_forecasts", "Figure 1", fig1),
    "fig1s": ("fig1s_mv3_all_spheroids", "Figure 1 supplement", fig1s),
    "fig2": ("fig2_forecast_comparison", "Figure 2", fig2),
    "fig3": ("fig3_parameter_trajectories", "Figure 3", fig3),
    "fig4": ("fig4_phenotype_trajectories", "Figure 4", fig4),
    "fig5": ("fig5_phenotype_summary", "Figure 5", fig5),
    "fig6": ("fig6_oxygen_radii", "Figure 6", fig6),
    "fig6s": ("fig6s_oxygen_fractions", "Figure 6 supplement", fig6s),
    "fig7": ("fig7_track_a_operator", "Figure 7", fig7),
}


def relative(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/figures/research")
    parser.add_argument("--phenotypes", type=Path,
                        default=EXP / "phase16/spatial_phenotypes_real_evaluation.json")
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), default=list(FIGURES))
    args = parser.parse_args()
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    # A partial run updates its own entries and keeps the others.
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for key in args.only:
        stem, title, draw = FIGURES[key]
        if key in ("fig4", "fig5") and not args.phenotypes.exists():
            manifest[stem] = {"title": title, "status": "skipped", "reason": (
                "needs scripts/evaluate_spatial_phenotypes.py output from the raw MV3 images")}
            print(f"skipped {stem}: {args.phenotypes} not found")
            continue
        fig, caption, sources = draw(args)
        fig.savefig(args.out / f"{stem}.png")
        fig.savefig(args.out / f"{stem}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        manifest[stem] = {
            "title": title, "status": "generated", "caption": caption,
            "command": f"python scripts/generate_research_figures.py --only {key}",
            "inputs": {relative(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                       for p in sources},
        }
        print(f"wrote {stem}")
    order = [stem for stem, _, _ in FIGURES.values() if stem in manifest]
    manifest = {stem: manifest[stem] for stem in order}
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    lines = ["# Research figures", "",
             "Written by `python scripts/generate_research_figures.py`; do not edit by hand.", ""]
    for stem, entry in manifest.items():
        lines += [f"## {entry['title']}: `{stem}`", ""]
        if entry["status"] == "skipped":
            lines += [f"Not generated: {entry['reason']}.", ""]
            continue
        lines += [f"![{entry['title']}]({stem}.png)", "", entry["caption"], "",
                  f"Regenerate: `{entry['command']}`. Inputs: "
                  + ", ".join(f"`{name}`" for name in entry["inputs"]) + ".", ""]
    (args.out / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
