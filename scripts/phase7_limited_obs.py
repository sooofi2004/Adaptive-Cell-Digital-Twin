"""Phase 7: Track A forecasting from limited observations (configs/phase7_limited_obs.yaml).

Parts
  gate       parameter-gate decisions per fold and setting (training experiments only)
  main       persistence, offline-from-static-reconstruction and the Kalman-twin variants
             for every fold x setting x seed -> phase7/main/<setting>_s<seed>_fold_<k>.json
  corrected  offline_static + nested correction (digital_twin.nested) for every setting x
             seed -> phase7/corrected/<setting>_s<seed>_fold_<k>.json
  summary    tables -> phase7/tables.md, phase7/per_experiment.csv

Leakage controls: each fold's climatology, process model, discrepancy model, parameter
prior, noise level and gate use training experiments only; the held-out experiment is seen
by the estimators only through an ObservationStream (simulated observations, revealed in
order); its full frames are used only to score forecasts and reconstructions.

    PYTHONPATH=src python scripts/phase7_limited_obs.py --part main
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from digital_twin import config as dtc
from digital_twin.discrepancy import mean_prior
from digital_twin.experiments import score_point
from digital_twin.limited_obs import (
    KalmanTwin,
    KFConfig,
    ObservationStream,
    climatology,
    gaussian_interval_scores,
    one_step_residuals,
    parameter_gate,
    process_model,
    settings_from_config,
    static_reconstruction,
)
from digital_twin.nested import nested_fold
from digital_twin.parameter_subspace import estimate_parameter_subspace

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/phase7"
KF_METHODS = ("kf_identity", "kf_noQ", "kf_state", "kf_disc", "kf_disc_gated",
              "kf_disc_allparams")


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def load(args):
    p7 = yaml.safe_load(args.config.read_text())
    cfg = dtc.load_config(ROOT / p7["model_config"])
    proto = yaml.safe_load((ROOT / p7["protocol_config"]).read_text())
    exps, sim = dtc.setup(cfg, ROOT)
    fits_path = OUT / "fits.json"
    if fits_path.exists():
        fits = {int(k): np.array(v) for k, v in json.loads(fits_path.read_text()).items()}
    else:
        fits = {k: dtc.fit_experiment(sim, e, cfg).phi for k, e in exps.items()}
        OUT.mkdir(parents=True, exist_ok=True)
        fits_path.write_text(json.dumps({k: v.tolist() for k, v in fits.items()}, indent=1))
    return p7, cfg, proto, exps, sim, fits


class Fold:
    """Everything an estimator of held-out experiment k may use (training data only)."""

    def __init__(self, k, exps, sim, cfg, fits, p7, exclude=None, with_process=True):
        self.k = k
        exclude = {k} if exclude is None else set(exclude)
        self.train = [j for j in sorted(exps) if j not in exclude]
        fs = dtc.fold_setup(exps, sim, cfg, exclude, fits)
        self.obs_sd = fs.obs_sd
        self.phis = fs.phis
        self.phi = fs.phis.mean(0)
        self.phi_sd = fs.phis.std(0, ddof=1)
        self.clim = climatology([exps[j].density for j in self.train], p7["climatology_rank"])
        ph = cfg["physics"]
        self.bounds = (np.log(ph["fit_lower"]), np.log(ph["fit_upper"]))
        if not with_process:
            return
        res_f, res_i = [], []
        for j in self.train:
            phi_j = mean_prior(fits, exclude | {j})          # cross-fitted
            res_f.append(one_step_residuals(sim, exps[j].density, phi_j, "fkpp"))
            res_i.append(one_step_residuals(sim, exps[j].density, phi_j, "identity"))
        B = self.clim.basis
        self.pm = {"identity": process_model(res_i, B, "identity"),
                   "state": process_model(res_f, B, "fkpp"),
                   "disc": process_model(res_f, B, "fkpp", n_disc=p7["discrepancy_modes"])}


def static_forecasts(fold, exps, sim, setting, seed, k, origins):
    """Static reconstruction at each origin (that origin's observations only)."""
    d = exps[k].density
    st = ObservationStream(d, setting, seed, k)
    r_var = fold.obs_sd**2 + setting.sigma_add**2
    out = {}
    for o in origins:
        st.reveal(o)
        idx, y = st.observe(o)
        mean, var = static_reconstruction(fold.clim, o, idx, y, r_var)
        out[o] = (mean.reshape(d.shape[1:]), var.reshape(d.shape[1:]))
    return out


class StaticOfflineForecaster:
    """Fisher–KPP from the static reconstruction; a forecaster for digital_twin.nested."""

    def __init__(self, exps, sim, cfg, fits, p7, setting, seed):
        self.exps, self.sim, self.cfg, self.fits, self.p7 = exps, sim, cfg, fits, p7
        self.setting, self.seed = setting, seed
        self.name = f"p7static_{setting.name}_s{seed}"
        self._folds = {}

    def _fold(self, k, exclude):
        key = frozenset(exclude)
        if key not in self._folds:
            self._folds[key] = Fold(k, self.exps, self.sim, self.cfg, self.fits, self.p7,
                                    exclude, with_process=False)
        return self._folds[key]

    def run(self, k, exclude, origins):
        if k not in exclude:
            raise ValueError("the forecast experiment must be excluded")
        fold = self._fold(k, exclude)
        rec = static_forecasts(fold, self.exps, self.sim, self.setting, self.seed, k, origins)
        n = self.exps[k].density.shape[0] - 1
        phi = mean_prior(self.fits, exclude)
        return {o: np.asarray(self.sim(m, phi, n - o)) for o, (m, _) in rec.items()}


def write_json(path: Path, rec: dict) -> None:
    """Results are stored gzip-compressed (lossless)."""
    with gzip.open(path, "wt") as f:
        json.dump(rec, f)


def done(path: Path) -> bool:
    return path.exists() or path.with_suffix(".json.gz").exists()


def kf_config(method, fold, gate_open, parameter_basis=None):
    if method == "kf_state_subspace":
        return KFConfig(open_params=(False, False, False), use_process_noise=True,
                        param_prior_sd=fold.phi_sd, param_bounds=fold.bounds,
                        parameter_basis=parameter_basis)
    open_ = {"kf_disc_gated": tuple(gate_open), "kf_disc_allparams": (True, True, True)}.get(
        method, (False, False, False))
    return KFConfig(open_params=open_, use_process_noise=method != "kf_noQ",
                    param_prior_sd=fold.phi_sd, param_bounds=fold.bounds)


def kf_process(method, fold):
    return fold.pm["identity" if method == "kf_identity" else
                   "disc" if method.startswith("kf_disc") else "state"]


def score(pred, truth, dx, thr, var=None, obs_var=0.0):
    s = score_point(pred, truth, dx, thr)
    if var is not None:
        cov, wid = gaussian_interval_scores(pred.reshape(pred.shape[0], -1),
                                            var.reshape(var.shape[0], -1),
                                            truth.reshape(truth.shape[0], -1), obs_var)
        s["coverage90"], s["width90"] = cov.tolist(), wid.tolist()
        err = np.abs(truth - pred).reshape(truth.shape[0], -1)
        sd = np.sqrt(var.reshape(var.shape[0], -1))
        s["spread_error_corr"] = [float(np.corrcoef(sd[h], err[h])[0, 1])
                                  if sd[h].std() > 0 else float("nan")
                                  for h in range(truth.shape[0])]
    return s


def run_main(args, p7, cfg, proto, exps, sim, fits):
    settings = {s.name: s for s in settings_from_config(p7["settings"])}
    sub_cfg = p7.get("parameter_subspace")
    ident_path = (sub_cfg or {}).get(
        "identifiability_source", p7["gate"]["identifiability"])
    ident = json.loads((ROOT / ident_path).read_text())
    origins = proto["origins"]
    thr = cfg["evaluation"]["front_threshold"]
    out_dir = args.out_dir / "main"
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = args.folds or sorted(exps)
    for k in folds:
        t0 = time.time()
        fold = Fold(k, exps, sim, cfg, fits, p7)
        t_fold = time.time() - t0
        d = exps[k].density
        dx = exps[k].dx_um
        for sname in args.settings or list(settings):
            setting = settings[sname]
            seeds = [0] if setting.pattern == "all" else (args.seeds or p7["seeds"])
            gate = parameter_gate(ident, fold.train, setting, d.shape[1:], fold.obs_sd,
                                  p7["gate"]["short_window"], p7["gate"]["long_window"],
                                  p7["gate"]["ratio"])
            subspace = None
            if sub_cfg is not None:
                subspace = estimate_parameter_subspace(
                    ident, fold.train, setting, d.shape[1:], fold.obs_sd,
                    sub_cfg["short_window"], sub_cfg["long_window"], sub_cfg["ratio"])
            for seed in seeds:
                path = out_dir / f"{sname}_s{seed}_fold_{k}.json"
                if done(path) and not args.overwrite:
                    continue
                rec = {"commit": commit(), "experiment": k, "geometry": exps[k].geometry,
                       "setting": sname, "seed": seed, "train": fold.train,
                       "budget_px_per_h": setting.budget_per_hour(d.shape[1:], exps[k].dt_h),
                       "obs_sd_train": fold.obs_sd, "phi_prior": fold.phi.tolist(),
                       "phi_prior_sd": fold.phi_sd.tolist(), "gate": gate,
                       "rho": fold.pm["disc"].rho.tolist(), "mu_c": fold.pm["disc"].mu_c.tolist(),
                       "fold_setup_seconds": t_fold, "methods": {}, "runtime_s": {}}
                if subspace is not None:
                    rec["parameter_subspace"] = {
                        "rank": subspace["rank"], "basis": subspace["basis"].tolist(),
                        "directions": subspace["directions"],
                        "training_ids": subspace["training_ids"]}
                obs_var = fold.obs_sd**2
                t1 = time.time()
                stat = static_forecasts(fold, exps, sim, setting, seed, k, origins)
                t_static = time.time() - t1
                for name in ("persistence", "offline_static") + (
                        ("offline_rawframe",) if setting.pattern == "all" else ()):
                    t1 = time.time()
                    rec["methods"][name] = {}
                    for o, (m, v) in stat.items():
                        truth = d[o + 1:]
                        if name == "persistence":
                            pred = np.repeat(m[None], truth.shape[0], 0)
                        elif name == "offline_static":
                            pred = np.asarray(sim(m, fold.phi, truth.shape[0]))
                        else:
                            pred = np.asarray(sim(d[o], fold.phi, truth.shape[0]))
                        s = score(pred, truth, dx, thr)
                        s["analysis_rmse"] = float(np.sqrt(np.mean((m - d[o]) ** 2)))
                        s["analysis_cov90"] = float(np.mean(
                            np.abs(d[o] - m) <= 1.6448536 * np.sqrt(v + obs_var)))
                        rec["methods"][name][int(o)] = s
                    rec["runtime_s"][name] = t_static + time.time() - t1
                methods = KF_METHODS + (("kf_state_subspace",) if subspace is not None else ())
                for name in methods:
                    t1 = time.time()
                    tw = KalmanTwin(sim, fold.clim, kf_process(name, fold), fold.phi,
                                    obs_var + setting.sigma_add**2, d.shape[1:],
                                    kf_config(name, fold, gate["open"],
                                              subspace["basis"] if name == "kf_state_subspace"
                                              else None))
                    st = ObservationStream(d, setting, seed, k)
                    res = tw.run(st, origins)
                    if max(st.requests) > max(origins):
                        raise RuntimeError("the twin read beyond the last origin")
                    rec["methods"][name] = {}
                    for o, (mean, var, ua, va) in res.items():
                        truth = d[o + 1:]
                        s = score(mean.reshape(truth.shape), truth, dx, thr,
                                  var.reshape(truth.shape), obs_var)
                        s["analysis_rmse"] = float(np.sqrt(np.mean((ua - d[o].ravel()) ** 2)))
                        s["analysis_cov90"] = float(np.mean(
                            np.abs(d[o].ravel() - ua) <= 1.6448536 * np.sqrt(va + obs_var)))
                        rec["methods"][name][int(o)] = s
                    dg = tw.diagnostics
                    rec.setdefault("diagnostics", {})[name] = {
                        "n_analyses": len(dg),
                        "nis_mean": float(np.mean([x["nis"] for x in dg])),
                        "nis_median": float(np.median([x["nis"] for x in dg])),
                        "nis_last10_mean": float(np.mean([x["nis"] for x in dg[-10:]])),
                        "innovation_rms_mean": float(np.mean([x["innovation_rms"] for x in dg])),
                        "pred_sd_rms_mean": float(np.mean([x["pred_sd_rms"] for x in dg])),
                        "omega_min_eig": float(min(x["omega_min_eig"] for x in dg)),
                        "omega_max_eig": float(max(x["omega_max_eig"] for x in dg)),
                        "phi_final": dg[-1]["phi"], "phi_sd_final": dg[-1]["phi_sd"],
                        "c_final": dg[-1]["c"]}
                    rec["runtime_s"][name] = time.time() - t1
                write_json(path.with_suffix(".json.gz"), rec)
                prim = {m: np.mean([np.mean(v["rmse"]) for v in r.values()])
                        for m, r in rec["methods"].items()}
                print(f"fold {k} {sname} s{seed}: " + ", ".join(
                    f"{m} {v:.1f}" for m, v in prim.items()), flush=True)


def run_corrected(args, p7, cfg, proto, exps, sim, fits):
    settings = {s.name: s for s in settings_from_config(p7["settings"])}
    d = proto["discrepancy"]
    e0 = next(iter(exps.values()))
    out_dir = args.out_dir / "corrected"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sname in args.settings or list(settings):
        setting = settings[sname]
        for seed in ([0] if setting.pattern == "all" else (args.seeds or p7["seeds"])):
            fc = StaticOfflineForecaster(exps, sim, cfg, fits, p7, setting, seed)
            for k in args.folds or sorted(exps):
                path = out_dir / f"{sname}_s{seed}_fold_{k}.json"
                if done(path) and not args.overwrite:
                    continue
                t0 = time.time()
                r = nested_fold(fc, exps, k, {k}, proto["origins"],
                                train_origins=d["train_origins"],
                                lams=[float(x) for x in d["lambdas"]],
                                strategies=d["strategies"], dt=e0.dt_h, dx=e0.dx_um,
                                pix=d["pixels_per_frame"], seed=d["sampling_seed"],
                                front_threshold=cfg["evaluation"]["front_threshold"],
                                cache_dir=args.cache_dir)
                rec = {"commit": commit(), "experiment": k, "setting": sname, "seed": seed,
                       "selected": r["selected"], "best_lambda": r["best_lambda"],
                       "inner_mean": r["inner_mean"], "seconds": time.time() - t0,
                       "scores": {m: {int(o): s for o, s in v.items()}
                                  for m, v in r["scores"].items()}}
                write_json(path.with_suffix(".json.gz"), rec)
                p = {m: np.mean([np.mean(s["rmse"]) for s in v.values()])
                     for m, v in rec["scores"].items()}
                print(f"corrected {sname} s{seed} fold {k} ({rec['seconds']:.0f}s): selected "
                      f"{r['selected']}; none {p['none']:.1f} selected {p['selected']:.1f}",
                      flush=True)


def run_gate(args, p7, cfg, proto, exps, sim, fits):
    settings = settings_from_config(p7["settings"])
    ident = json.loads((ROOT / p7["gate"]["identifiability"]).read_text())
    rows = {}
    for k in sorted(exps):
        fs = dtc.fold_setup(exps, sim, cfg, {k}, fits)
        train = [j for j in sorted(exps) if j != k]
        for s in settings:
            g = parameter_gate(ident, train, s, exps[k].density.shape[1:], fs.obs_sd,
                               p7["gate"]["short_window"], p7["gate"]["long_window"],
                               p7["gate"]["ratio"])
            rows[f"{s.name}_fold_{k}"] = g
            print(k, s.name, g["open"], np.round(g["drift"], 3), np.round(g["prior_sd"], 3),
                  np.round(g["crlb_scaled"], 4))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "gate.json").write_text(json.dumps({"commit": commit(), "gates": rows},
                                                       indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True, choices=["gate", "main", "corrected", "summary"])
    p.add_argument("--config", type=Path, default=ROOT / "configs/phase7_limited_obs.yaml")
    p.add_argument("--out-dir", type=Path, default=OUT)
    p.add_argument("--baseline-dir", type=Path, default=None,
                   help="optional directory containing immutable baseline/correction artifacts "
                        "for summary-only comparisons")
    p.add_argument("--extension-config", type=Path, default=None,
                   help="optional Phase 8 identifiability-subspace specification")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--folds", type=int, nargs="*")
    p.add_argument("--settings", nargs="*")
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.part == "summary":
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from phase7_summary import summarize  # noqa: PLC0415
        summarize(args)
        return
    p7, cfg, proto, exps, sim, fits = load(args)
    if args.extension_config is not None:
        p7["parameter_subspace"] = yaml.safe_load(args.extension_config.read_text())
    {"gate": run_gate, "main": run_main, "corrected": run_corrected}[args.part](
        args, p7, cfg, proto, exps, sim, fits)


if __name__ == "__main__":
    main()
