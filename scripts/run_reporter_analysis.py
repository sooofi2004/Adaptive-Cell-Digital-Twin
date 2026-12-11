"""Interstitial-flow reporter analysis (Track B).

1. Parse the authors' per-spheroid tables (normalised CAGA12-GFP intensity,
   every 5 h) for all Figure 2 conditions; tables with fewer than three time
   points (30 mbar, 0.1 ng/mL: endpoints only) are listed and skipped.
2. Cross-check the observation model: our ROI measurement from the raw TIFFs
   of 30 mbar / 10 ng/mL / experiment 1 against the authors' values.
3. Fit first-order reporter kinetics F(t) = 1 + A (1 − e^{−t/τ}) per spheroid
   and compare amplitudes across pressure and TGF-β conditions (descriptive;
   flow enters only through the pressure label, its velocity being simulated).
   When the signal has not saturated by 70 h, A and τ are not separately
   identifiable; the initial rate A/τ (h⁻¹) is, and is what conditions are
   compared on. Fits with A at its bound are flagged.
4. Forecast 25–70 h from the first 20 h with the kinetic model fitted to that
   spheroid's early data only, against persistence and linear extrapolation.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from digital_twin.data import reporter as rp

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("reporter")
EARLY_H = 20.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "data/raw/interstitial_flow")
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/reporter_kinetics.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    series, skipped = [], []
    for f in sorted((args.root / "fig2_tables").rglob("*.xlsx")):
        cond = f.relative_to(args.root / "fig2_tables").parts[0]
        found = rp.parse_table(f, cond)
        if not found:
            skipped.append(str(f.relative_to(args.root)))
        for s in found:
            series.append(s)
    log.info("%d series parsed; skipped (no time series): %s", len(series), skipped)

    exp1 = args.root / "30mbar_TGFb10_exp1"
    auth = {s.label: s for s in rp.parse_table(exp1 / "Analysis_30mbar_10ngmL_1.xlsx", "x")}
    check = {}
    for sph in sorted(auth):
        ours = rp.roi_signal(rp.load_frames(exp1 / sph / "GFP"))
        a = auth[sph].normalized
        n = min(len(ours), len(a))
        check[sph] = {"ours": ours[:n].tolist(), "authors": a[:n].tolist(),
                      "corr": float(np.corrcoef(ours[:n], a[:n])[0, 1])}

    fits, forecasts = [], []
    for s in series:
        amp, tau, rmse = rp.fit_kinetic(s.hours, s.normalized)
        fits.append({"condition": s.condition, "label": s.label, "A": amp, "tau_h": tau,
                     "initial_rate_per_h": amp / tau, "A_at_bound": bool(amp > 49.9),
                     "fit_rmse": rmse, "fold_change_end": float(s.normalized[-1]),
                     "hours": s.hours.tolist(), "normalized": s.normalized.tolist()})
        early = s.hours <= EARLY_H
        late = ~early
        if early.sum() >= 4 and late.any():
            ae, te, _ = rp.fit_kinetic(s.hours[early], s.normalized[early])
            truth = s.normalized[late]
            last = s.normalized[early][-1]
            slope = np.polyfit(s.hours[early][-3:], s.normalized[early][-3:], 1)[0]
            pred = {"kinetic": rp.kinetic(s.hours[late], ae, te),
                    "persistence": np.full(late.sum(), last),
                    "linear": last + slope * (s.hours[late] - s.hours[early][-1])}
            forecasts.append({"condition": s.condition, "label": s.label,
                              **{m: float(np.mean(np.abs(v - truth) / truth))
                                 for m, v in pred.items()}})
    groups = {}
    for f in fits:
        groups.setdefault(f["condition"], []).append(f)
    summary = {c: {"n": len(v), "A_mean": float(np.mean([x["A"] for x in v])),
                   "initial_rate_mean_per_h": float(np.mean([x["initial_rate_per_h"] for x in v])),
                   "n_A_at_bound": int(sum(x["A_at_bound"] for x in v)),
                   "fold_change_end_mean": float(np.mean([x["fold_change_end"] for x in v])),
                   "tau_mean_h": float(np.mean([x["tau_h"] for x in v]))}
               for c, v in groups.items()}
    methods = ("kinetic", "persistence", "linear")
    fc = {m: float(np.mean([x[m] for x in forecasts])) for m in methods}
    for c, v in summary.items():
        log.info("%-22s n=%d  initial rate %.3f /h  fold change at end %.2f  (A at bound: %d)",
                 c, v["n"], v["initial_rate_mean_per_h"], v["fold_change_end_mean"],
                 v["n_A_at_bound"])
    log.info("forecast 25-70 h from first 20 h, mean relative error over %d spheroids: %s",
             len(forecasts), {k: round(v, 3) for k, v in fc.items()})
    log.info("observation-model check (ours vs authors): %s",
             {k: round(v["corr"], 3) for k, v in check.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"skipped_tables": skipped, "observation_check": check,
                                    "fits": fits, "by_condition": summary,
                                    "forecasts": forecasts, "forecast_mean": fc}, indent=1) + "\n")


if __name__ == "__main__":
    main()
