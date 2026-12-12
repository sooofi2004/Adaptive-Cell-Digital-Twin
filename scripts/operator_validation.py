"""Operator validation on the held-out experiments (Track A, Phase 5).

For each run in configs/phase5_operator.yaml (both the selected and the final-step
parameters for runs with a validation experiment), on experiments 2 and 7, which every
run withholds:

* primary metric of configs/track_a_protocol.yaml, forecasting each origin to the last
  frame by chaining direct 4 h blocks (as in the Phase 2 operator block);
* direct RMSE at 1 frame (20 min) and 12 frames (4 h), and at horizon 0 (how well the
  operator reproduces its input field);
* one-frame autoregressive rollout from frame 6 for 48 frames;
* parameter sensitivity: central finite differences (± ``sensitivity_step_log`` in each
  log-parameter) of the 4 h forecast, for the operator and for the numerical solver;
  reported as the correlation of the two sensitivity fields and the ratio of their norms;
* input-noise robustness: RMSE between 4 h forecasts from clean and noisy input fields.

The numerical solver and persistence are scored the same way, with the solver's
parameters the mean of the six training experiments' fits.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import yaml

from digital_twin.config import fit_experiment, load_config, setup
from digital_twin.experiments import run_replay
from digital_twin.twin import fd_propagator, operator_propagator

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("op_val")


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def primary(res):
    return float(np.mean([np.mean(v["rmse"]) for v in res["origins"].values()]))


class Solver:
    """Same interface as an operator bundle's forecasting, for the numerical model."""

    def __init__(self, sim):
        self.prop = fd_propagator(sim)

    def forecast(self, field, phi, horizons):
        h = np.atleast_1d(horizons)
        out = self.prop(field[None], np.asarray(phi)[None], int(h.max()))[0]
        return np.stack([field if x == 0 else out[x - 1] for x in h])


def evaluate(model, prop, phi, exps, ev, cfg, noise_rng):
    out = {}
    for k in ev["held"]:
        d, dx = exps[k].density, exps[k].dx_um
        common = dict(obs_sd=ev["input_noise_sd"], dx=dx,
                      front_threshold=cfg["evaluation"]["front_threshold"])
        if prop is None:
            res = run_replay(d, ev["origins"], **common)
        else:
            res = run_replay(d, ev["origins"], point_forecast=prop, prior_mean=phi, **common)
        rec = {"primary": primary(res),
               "origins": {int(o): {m: v[m] for m in ("rmse", "mae", "rel_l2", "front_um")}
                           for o, v in res["origins"].items()}}
        if model is not None:
            H = ev["sensitivity_horizon_frames"]
            rec["direct_h0"] = float(np.mean([rmse(model.forecast(d[o], phi, [0])[0], d[o])
                                              for o in ev["origins"]]))
            # The branch sees the field only through its POD coefficients, so the POD
            # reconstruction error of the input is a floor for a non-residual operator
            # at horizon 0.
            sc, pod = model.scales.density, model.pod
            rec["pod_reconstruction"] = float(np.mean([
                rmse(pod.reconstruct(pod.project(d[o] / sc)).reshape(d[o].shape) * sc, d[o])
                for o in ev["origins"]]))
            for h, name in ((1, "direct_h1"), (H, "direct_h12")):
                rec[name] = float(np.mean([rmse(model.forecast(d[o], phi, [h])[0], d[o + h])
                                           for o in ev["origins"]]))
            cur, ar = d[6], []
            for t in range(1, 49):
                cur = np.maximum(model.forecast(cur, phi, [1])[0], 0.0)
                ar.append(rmse(cur, d[6 + t]))
            rec["ar1_rmse"] = ar
            noisy = []
            for o in ev["origins"]:
                clean = model.forecast(d[o], phi, [H])[0]
                for _ in range(ev["noise_replicates"]):
                    pert = np.maximum(d[o] + noise_rng.normal(0, ev["input_noise_sd"], d[o].shape),
                                      0.0)
                    noisy.append(rmse(model.forecast(pert, phi, [H])[0], clean))
            rec["input_noise_response"] = float(np.mean(noisy))
        out[int(k)] = rec
    return out


def sensitivities(model, solver, phi, exps, ev):
    eps, H, res = ev["sensitivity_step_log"], ev["sensitivity_horizon_frames"], {}
    for i, name in enumerate(("D", "r", "K")):
        cors, ratios = [], []
        for k in ev["held"]:
            for o in ev["sensitivity_origins"]:
                f = exps[k].density[o]
                dp = np.zeros(3)
                dp[i] = eps

                def fd(m, f=f, dp=dp):
                    return (m.forecast(f, phi + dp, [H])[0] - m.forecast(f, phi - dp, [H])[0]) / (
                        2 * eps)

                so, op = fd(solver).ravel(), fd(model).ravel()
                cors.append(float(np.corrcoef(so, op)[0, 1]) if op.std() > 0 else np.nan)
                ratios.append(float(np.linalg.norm(op) / np.linalg.norm(so)))
        res[name] = {"corr": cors, "norm_ratio": ratios}
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/phase5_operator.yaml")
    p.add_argument("--out", type=Path,
                   default=ROOT / "reports/experiments/phase5/operator_validation.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p5 = yaml.safe_load(args.config.read_text())
    ev = p5["evaluation"]
    cfg = load_config(ROOT / "configs/mdck.yaml")
    jax.config.update("jax_enable_x64", True)
    exps, sim = setup(cfg, ROOT)
    held = set(ev["held"])
    fits = {k: fit_experiment(sim, e, cfg).phi for k, e in exps.items() if k not in held}
    phi_solver = np.mean(list(fits.values()), axis=0)
    jax.config.update("jax_enable_x64", False)
    solver = Solver(sim)
    out = {"solver": evaluate(None, fd_propagator(sim), phi_solver, exps, ev, cfg,
                              np.random.default_rng(0)),
           "persistence": evaluate(None, None, None, exps, ev, cfg, np.random.default_rng(0)),
           "runs": {}}
    for name, run in p5["runs"].items():
        rec_path = ROOT / "reports/experiments" / f"operator_training_{run['tag']}.json"
        train_rec = json.loads(rec_path.read_text())
        if set(train_rec["test_experiments"]) != held or held & set(train_rec["train_experiments"]):
            raise ValueError(f"{run['tag']} does not withhold exactly {sorted(held)}")
        with (ROOT / "checkpoints" / f"operator_{run['tag']}.pkl").open("rb") as f:
            bundle = pickle.load(f)
        phi = np.log(np.array(list(train_rec["theta_fits_physical"].values()))).mean(0)
        variants = {"selected": bundle}
        if getattr(bundle, "params_final", None) is not None:
            variants["final_step"] = replace(bundle, params=bundle.params_final)
        for vname, b in variants.items():
            key = name if vname == "selected" else f"{name}:final_step"
            r = {"tag": run["tag"], "residual": bool(getattr(b, "residual", False)),
                 "w_pde": run["w_pde"], "seed": run["seed"],
                 "val_experiments": run.get("val_experiments", []),
                 "train_seconds": train_rec["history"].get("seconds"),
                 "best_val_step": train_rec["history"].get("best_val_step"),
                 "held_out": evaluate(b, operator_propagator(b), phi, exps, ev, cfg,
                                      np.random.default_rng(run["seed"])),
                 "sensitivity": sensitivities(b, solver, phi, exps, ev)}
            r["primary_mean"] = float(np.mean([v["primary"] for v in r["held_out"].values()]))
            out["runs"][key] = r
            log.info("%s: primary %.1f, h0 %.1f, h1 %.1f, h12 %.1f", key, r["primary_mean"],
                     np.mean([v["direct_h0"] for v in r["held_out"].values()]),
                     np.mean([v["direct_h1"] for v in r["held_out"].values()]),
                     np.mean([v["direct_h12"] for v in r["held_out"].values()]))
    out["solver_sensitivity_reference"] = "central differences of the explicit solver"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out) + "\n")
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
