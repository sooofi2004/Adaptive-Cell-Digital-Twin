"""Improved twin + nested discrepancy correction (Track A, Phase 3 baseline 8).

For each outer fold k, the twin uses the settings selected for k by
twin_nested_search.py (chosen on the seven training experiments only). The
correction's candidate and penalty are then chosen by the nested procedure of
``digital_twin.nested`` with that forecaster. The twin settings were selected on the
same inner validation experiments, so the correction's inner scores are not fully
independent of that choice; the outer test experiment is untouched by both.

Residual blocks for pixel-sampling seeds 1–4 are cached alongside seed 0 from the same
forecasts, for the multi-seed analysis of Phase 4.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import jax
import numpy as np
import yaml

from digital_twin.config import fit_experiment, load_config, setup
from digital_twin.nested import TwinForecaster, nested_fold

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("twin_corrected")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=ROOT / "configs/track_a_protocol.yaml")
    p.add_argument("--search-dir", type=Path,
                   default=ROOT / "reports/experiments/phase3/twin_search")
    p.add_argument("--out-dir", type=Path,
                   default=ROOT / "reports/experiments/phase3/twin_corrected")
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--extra-seeds", type=int, nargs="*", default=[1, 2, 3, 4])
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    proto = yaml.safe_load(args.protocol.read_text())
    cfg = load_config(ROOT / proto["model_config"])
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in exps.items()}
    d, e0 = proto["discrepancy"], next(iter(exps.values()))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for k in sorted(exps):
        path = args.out_dir / f"fold_{k}.json"
        if path.exists():
            continue
        t0 = time.time()
        sel = json.loads((args.search_dir / f"fold_{k}.json").read_text())["selected_overrides"]
        fc = TwinForecaster(sim, exps, cfg, fits, overrides=sel or None)
        r = nested_fold(fc, exps, k, {k}, proto["origins"], train_origins=d["train_origins"],
                        lams=[float(x) for x in d["lambdas"]], strategies=d["strategies"],
                        dt=e0.dt_h, dx=e0.dx_um, pix=d["pixels_per_frame"],
                        seed=d["sampling_seed"],
                        front_threshold=cfg["evaluation"]["front_threshold"],
                        cache_dir=args.cache_dir, extra_seeds=args.extra_seeds)
        r["test_primary"] = {m: float(np.mean([np.mean(v["rmse"]) for v in sc.values()]))
                             for m, sc in r["scores"].items()}
        r.update(experiment=k, twin_overrides=sel, forecaster=fc.name,
                 seconds=time.time() - t0)
        path.write_text(json.dumps(r) + "\n")
        log.info("fold %d (%.0fs): selected %s, primary none %.1f selected %.1f", k,
                 time.time() - t0, r["selected"], r["test_primary"]["none"],
                 r["test_primary"]["selected"])


if __name__ == "__main__":
    main()
