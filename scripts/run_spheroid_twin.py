"""Track B: MV3 spheroid invasion-front twin, leave-one-spheroid-out within condition.

For each observable (effective radius of the connected region; extent radius
enclosing 90 % of textured pixels) and each front model (constant speed;
decelerating):

1. Compute the radius series (pixels) for every spheroid and apply the radius
   quality check; excluded series are recorded with the reason.
2. For each accepted spheroid, build the parameter prior from the other
   accepted spheroids of the same condition (never across conditions) and the
   observation noise from their fit residuals.
3. Replay chronologically and forecast to the last frame from several origins.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

from digital_twin.data import spheroids as sp
from digital_twin.spheroid_twin import MODELS, curve, fit_curve, run_replay

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("spheroid")
ORIGINS = (3, 6, 9, 12, 15)
METHODS = ("persistence", "linear", "offline", "twin")
OBSERVABLES = {"effective": sp.effective_radius, "extent": sp.extent_radius}


def evaluate(series: dict, qc: dict, model: str, members: int) -> dict:
    res = {}
    for cond in sp.CONDITIONS:
        acc = [s for (c, s) in series if c == cond and qc[f"{c}/{s}"]["accepted"]]
        if len(acc) < 3:
            log.info("%s: %d accepted series, too few for leave-one-out; skipped", cond, len(acc))
            continue
        fits = {s: fit_curve(*series[(cond, s)], model=model) for s in acc}
        for s in acc:
            r, t = series[(cond, s)]
            others = [x for x in acc if x != s]
            phis = np.stack([fits[x] for x in others])
            resid = np.concatenate([series[(cond, x)][0]
                                    - curve(series[(cond, x)][0][0], fits[x],
                                            series[(cond, x)][1], model)[0] for x in others])
            prior_mean = phis.mean(0)
            prior_sd = np.maximum(phis.std(0, ddof=1), [0.2, 0.5])
            obs_sd = float(resid.std())
            out = run_replay(r, t, ORIGINS, prior_mean, prior_sd, obs_sd, members, model=model)
            out.update(prior_mean=prior_mean.tolist(), prior_sd=prior_sd.tolist(),
                       obs_sd_px=obs_sd, full_fit=fits[s].tolist(),
                       full_fit_rmse_px=float(np.sqrt(np.mean(
                           (curve(r[0], fits[s], t, model)[0] - r) ** 2))))
            res[f"{cond}/{s}"] = out
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "data/raw/a549_mv3/MV3_collagen_2.4")
    p.add_argument("--out", type=Path, default=ROOT / "reports/experiments/spheroid_twin.json")
    p.add_argument("--members", type=int, default=200)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    frames = {(c, s): sp.load_series(args.root, c, s)
              for c in sp.CONDITIONS for s in sp.list_spheroids(args.root, c)}
    results = {"origins_frames": ORIGINS, "frame_h": sp.FRAME_H, "observables": {}}
    rows, radius_rows = [], []
    for obs_name, fn in OBSERVABLES.items():
        series, qc = {}, {}
        for key, ser in frames.items():
            r = fn(ser.frames)
            ok, why = sp.quality_check(r)
            series[key] = (r, ser.t_h)
            qc[f"{key[0]}/{key[1]}"] = {"accepted": ok, "reason": why, "radius_px": r.tolist()}
            radius_rows.append([obs_name, key[0], key[1], ok, why] + [f"{x:.2f}" for x in r])
        block = {"qc": qc, "models": {}}
        for model in MODELS:
            res = evaluate(series, qc, model, args.members)
            block["models"][model] = res
            for cond in sp.CONDITIONS:
                keys = [k for k in res if k.startswith(cond + "/")]
                if not keys:
                    continue
                fit_rmse = np.mean([res[k]["full_fit_rmse_px"] for k in keys])
                for o in ORIGINS:
                    row = {"observable": obs_name, "model": model, "condition": cond,
                           "origin_h": o, "n_spheroids": len(keys),
                           "full_fit_rmse_px": fit_rmse}
                    for m in METHODS:
                        row[m] = np.mean([np.mean(res[k]["origins"][o][m]) for k in keys])
                    row["twin_coverage90"] = np.mean([res[k]["origins"][o]["twin_coverage90"]
                                                      for k in keys])
                    rows.append(row)
                log.info("%s/%s/%s (n=%d) fit RMSE %.1f px; 15 h origin |err|/R0: %s", obs_name,
                         model, cond, len(keys), fit_rmse,
                         {m: round(rows[-1][m], 3) for m in METHODS})
        results["observables"][obs_name] = block

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    with args.out.with_name("spheroid_radius_px.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["observable", "condition", "spheroid", "accepted", "qc_reason"]
                   + [f"t{h}h" for h in range(26)])
        w.writerows(radius_rows)
    with args.out.with_name("spheroid_twin_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
