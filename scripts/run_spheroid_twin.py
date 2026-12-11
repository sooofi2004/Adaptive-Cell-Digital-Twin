"""Track B: MV3 spheroid invasion-front twin, leave-one-spheroid-out within condition.

1. Segment every frame and compute the effective radius (pixels).
2. Exclude series that fail the radius quality check (reason recorded).
3. For each remaining spheroid, build the parameter prior from the other
   accepted spheroids of the same condition (never across conditions), and
   the observation noise from their fit residuals.
4. Replay chronologically and forecast to the last frame from several origins.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

from digital_twin.data import spheroids as sp
from digital_twin.spheroid_twin import curve, fit_curve, run_replay

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("spheroid")
ORIGINS = (3, 6, 9, 12, 15)
METHODS = ("persistence", "linear", "offline", "twin")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "data/raw/a549_mv3/MV3_collagen_2.4")
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/spheroid_twin.json")
    p.add_argument("--members", type=int, default=200)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    series, qc = {}, {}
    for cond in sp.CONDITIONS:
        for s in sp.list_spheroids(args.root, cond):
            ser = sp.load_series(args.root, cond, s)
            r = sp.effective_radius(ser.frames)
            ok, why = sp.quality_check(r)
            series[(cond, s)] = (r, ser.t_h)
            qc[f"{cond}/{s}"] = {"accepted": ok, "reason": why, "radius_px": r.tolist()}
    radius_csv = args.out.with_name("spheroid_radius_px.csv")
    radius_csv.parent.mkdir(parents=True, exist_ok=True)
    with radius_csv.open("w", newline="") as f:
        w = csv.writer(f)
        header = ["condition", "spheroid", "accepted", "qc_reason"]
        w.writerow(header + [f"t{h}h" for h in range(26)])
        for (cond, s), (r, _) in series.items():
            q = qc[f"{cond}/{s}"]
            w.writerow([cond, s, q["accepted"], q["reason"]] + [f"{x:.2f}" for x in r])

    results = {"origins_frames": ORIGINS, "frame_h": sp.FRAME_H, "qc": qc, "spheroids": {}}
    for cond in sp.CONDITIONS:
        acc = [s for (c, s) in series if c == cond and qc[f"{c}/{s}"]["accepted"]]
        if len(acc) < 3:
            log.info("%s: %d accepted series, too few for leave-one-out; skipped", cond, len(acc))
            continue
        fits = {s: fit_curve(*series[(cond, s)]) for s in acc}
        for s in acc:
            r, t = series[(cond, s)]
            others = [x for x in acc if x != s]
            phis = np.stack([fits[x] for x in others])
            resid = np.concatenate([series[(cond, x)][0] - curve(series[(cond, x)][0][0], fits[x],
                                                                 series[(cond, x)][1])[0]
                                    for x in others])
            prior_mean = phis.mean(0)
            prior_sd = np.maximum(phis.std(0, ddof=1), [0.2, 1.0])
            obs_sd = float(resid.std())
            out = run_replay(r, t, ORIGINS, prior_mean, prior_sd, obs_sd, args.members)
            out.update(prior_mean=prior_mean.tolist(), prior_sd=prior_sd.tolist(), obs_sd_px=obs_sd,
                       full_fit=fits[s].tolist())
            results["spheroids"][f"{cond}/{s}"] = out
            o = ORIGINS[-1]
            log.info("%s/%s origin %dh mean |err|/R0: %s  cov90 %.2f", cond, s, o,
                     {m: round(float(np.mean(out["origins"][o][m])), 3) for m in METHODS},
                     out["origins"][o]["twin_coverage90"])
    args.out.write_text(json.dumps(results, indent=1) + "\n")

    rows = []
    for cond in sp.CONDITIONS:
        keys = [k for k in results["spheroids"] if k.startswith(cond + "/")]
        for o in ORIGINS:
            for m in METHODS:
                v = [np.mean(results["spheroids"][k]["origins"][o][m]) for k in keys]
                if v:
                    rows.append({"condition": cond, "origin_h": o, "method": m,
                                 "mean_abs_err_over_R0": np.mean(v), "n_spheroids": len(v)})
            if keys:
                rows.append({"condition": cond, "origin_h": o, "method": "twin_coverage90",
                             "mean_abs_err_over_R0": np.mean(
                                 [results["spheroids"][k]["origins"][o]["twin_coverage90"]
                                  for k in keys]), "n_spheroids": len(keys)})
    with args.out.with_name("spheroid_twin_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
