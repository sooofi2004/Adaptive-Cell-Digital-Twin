"""Phase 10 leave-one-experiment-out evaluation of the parameter-adaptive twin.

For every fold × observation setting × seed (configs/phase10_parameter_estimation.yaml):

1. The Phase 7 state twin (kf_state: training-fold climatology, process noise and prior
   parameters) assimilates the held-out experiment's simulated observations in order.
2. At each origin o, the window [s, o] (s = max(0, o − 12)) is fitted from the twin's
   analysis at s with the observations of frames s+1..o only (fit_window), giving a
   least-squares estimate with naive and cluster-robust information. Initial-state
   uncertainty is added from refits started at draws of the twin's analysis
   distribution at s (amendment A1).
3. Parameters for the forecast:
     kf_state           training-prior parameters (no estimation)
     twin_pop_future    population mean of the training experiments' future-window fits
     twin_param_all     the ungated window estimate
     twin_param_window  gated posterior of the window (prior: training past-window fits)
     twin_param_hier    hierarchical prediction of the future-window parameters from the
                        gated window estimate (PRIMARY)
4. Each forecast starts from the same analysis at o. Variance = twin state variance +
   parameter variance propagated by finite differences.

The held-out experiment's own future-window fit is read only to score parameter
prediction, after the forecast is made.

    PYTHONPATH=src python scripts/phase10_loo.py --part main [--settings ...] [--folds ...]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import jax
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase7_limited_obs import (  # noqa: E402
    Fold,
    kf_config,
    kf_process,
    score,
)

from digital_twin import config as dtc  # noqa: E402
from digital_twin.limited_obs import (  # noqa: E402
    KalmanTwin,
    ObservationStream,
    settings_from_config,
)
from digital_twin.param_estimation import (  # noqa: E402
    A_PSI,
    WindowObs,
    bivariate_predictive,
    combined_information,
    cov_phi_to_psi,
    fit_window,
    gated_update,
    initial_state_covariance,
    phi_to_psi,
    psi_to_phi,
)

jax.config.update("jax_enable_x64", True)
OUT = ROOT / "reports/experiments/phase10/loo"
METHODS = ("kf_state", "twin_pop_future", "twin_param_all", "twin_param_window",
           "twin_param_hier")


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def psi_prior(psis: np.ndarray):
    """Diagonal prior in front coordinates, returned in φ coordinates (mean, cov)."""
    m_psi = psis.mean(0)
    s_psi = psis.std(0, ddof=1)
    ai = np.linalg.inv(A_PSI)
    return psi_to_phi(m_psi), ai @ np.diag(s_psi**2) @ ai.T, m_psi, s_psi


def forecast(sim, u, phi, n, shape):
    return np.asarray(sim(u.reshape(shape), phi, n)).reshape(n, -1)


def param_variance(sim, u, phi, cov_phi, n, shape, base, step=0.01):
    """diag(S Σ Sᵀ) with S = ∂u_h/∂φ by one-sided finite differences."""
    cols = []
    for i in range(3):
        p = np.asarray(phi, float).copy()
        p[i] += step
        cols.append((forecast(sim, u, p, n, shape) - base) / step)
    S = np.stack(cols, -1)                                  # (n, pixels, 3)
    return np.einsum("hpi,ij,hpj->hp", S, cov_phi, S)


def run_record(k, sname, seed, ctx):
    p10, p7, cfg, proto, exps, sim, fits, ident, settings = ctx
    est = p10["estimator"]
    setting = settings[sname]
    origins = proto["origins"]
    W = est["window_frames"]
    d = exps[k].density
    shape, last = d.shape[1:], d.shape[0] - 1
    fold = Fold(k, exps, sim, cfg, fits, p7)
    train = fold.train
    obs_var = fold.obs_sd**2
    sigma = float(np.sqrt(obs_var + setting.sigma_add**2))
    starts = sorted({max(0, o - W) for o in origins})
    tw = KalmanTwin(sim, fold.clim, kf_process("kf_state", fold), fold.phi,
                    obs_var + setting.sigma_add**2, shape, kf_config("kf_state", fold, (0, 0, 0)))
    st = ObservationStream(d, setting, seed, k)
    t0 = time.time()
    # KalmanTwin.run, keeping the analysis covariance at window starts as well
    res, cov_at = {}, {}
    tw.initialize(0)
    for kk in range(0, max(origins) + 1):
        if kk > 0:
            tw.forecast_step()
        st.reveal(kk)
        ob = st.observe(kk)
        if ob is not None:
            tw.assimilate(*ob)
        if kk in origins or kk in starts:
            mean, var = tw.forecast(last - kk)
            res[kk] = (mean, var, tw.u.copy(), tw.field_var())
            cov_at[kk] = (tw.Om.copy(), tw.d.copy())
    if max(st.requests) > max(origins):
        raise RuntimeError("the twin read beyond the last origin")
    t_twin = time.time() - t0
    ph = cfg["physics"]
    bounds = (np.log(ph["fit_lower"]), np.log(ph["fit_upper"]))
    rec = {"commit": commit(), "config_hash": ctx[-1], "experiment": k,
           "geometry": exps[k].geometry,
           "setting": sname, "seed": seed, "train": train, "twin_seconds": t_twin,
           "methods": {m: {} for m in METHODS}, "params": {}, "runtime_s": {}}
    runtime = dict.fromkeys(METHODS, 0.0)
    for o in origins:
        s = max(0, o - W)
        n = last - o
        truth = d[o + 1:]
        mean_kf, var_kf, ua, va = res[o]
        # --- window observations s+1..o (all revealed by o) --------------------------
        wst = ObservationStream(d, setting, seed, k)
        wst.reveal(o)
        steps, idx, ys = [], [], []
        for kk in range(s + 1, o + 1):
            ob = wst.observe(kk)
            if ob is not None:
                steps.append(kk - s)
                idx.append(ob[0])
                ys.append(ob[1])
        if max(wst.requests) > o:
            raise RuntimeError("window read beyond the origin")
        u_s = res[s][2]
        win = WindowObs(u_s.reshape(shape), steps, idx, ys)
        # --- training-only population priors (past / future windows) ----------------
        past = np.array([ident["experiments"][str(j)][f"past_{o}"]["psi"] for j in train])
        fut = np.array([ident["experiments"][str(j)][f"future_{o}"]["psi"] for j in train])
        m_past_phi, S_past_phi, m_past_psi, s_past_psi = psi_prior(past)
        m_fut_phi, S_fut_phi, m_fut_psi, s_fut_psi = psi_prior(fut)
        t1 = time.time()
        fit = fit_window(sim, win, sigma, m_past_phi, np.sqrt(np.diag(S_past_phi)),
                         bounds=bounds, weak=est["weak_prior_multiplier"],
                         starts=tuple(est["starts"]), tile=est["cluster_tile_pixels"],
                         seed=seed)
        # initial-state uncertainty: refits from draws of the twin's own analysis at s
        Om, dd = cov_at[s]
        rng = np.random.default_rng([seed, k, o, 3])
        L = np.linalg.cholesky(Om[:fold.clim.basis.shape[1], :fold.clim.basis.shape[1]]
                               + 1e-9 * np.eye(fold.clim.basis.shape[1]))
        samples = [np.maximum(u_s + fold.clim.basis @ (L @ rng.normal(size=L.shape[0]))
                              + np.sqrt(dd) * rng.normal(size=dd.size), 0.0).reshape(shape)
                   for _ in range(est["initial_state_samples"])]
        cov_ic, ic_ests = initial_state_covariance(
            sim, win, sigma, fit.phi, samples, m_past_phi, np.sqrt(np.diag(S_past_phi)),
            bounds=bounds, weak=est["weak_prior_multiplier"])
        info_tot = combined_information(fit.cov_robust_phi, cov_ic)
        cov_tot = fit.cov_robust_phi + cov_ic
        t_fit = time.time() - t1
        post = gated_update(fit.phi, info_tot, m_past_phi, S_past_phi,
                            est["informed_lambda_min"])
        cov_rob_psi = cov_phi_to_psi(cov_tot)
        var_psi = np.diag(cov_rob_psi)
        informed_psi = s_past_psi**2 / np.maximum(var_psi, 1e-300) >= est["informed_lambda_min"]
        pv = np.where(informed_psi, var_psi, np.inf)
        hier_psi, hier_var, hinfo = bivariate_predictive(
            past, fut, phi_to_psi(fit.phi), pv, p10["hierarchical"]["correlation_shrinkage"])
        ai = np.linalg.inv(A_PSI)
        params = {
            "kf_state": (fold.phi, np.zeros((3, 3))),
            "twin_pop_future": (m_fut_phi, S_fut_phi * (1 + 1 / len(train))),
            "twin_param_all": (fit.phi, cov_tot),
            "twin_param_window": (post.mean, post.cov),
            "twin_param_hier": (psi_to_phi(hier_psi), ai @ np.diag(hier_var) @ ai.T),
        }
        own = ident["experiments"][str(k)][f"future_{o}"]["psi"]   # scoring only
        rec["params"][int(o)] = {
            "window": [s, o], "fit": fit.summary(), "fit_seconds": t_fit,
            "initial_state_sd_phi": np.sqrt(np.diag(cov_ic)).tolist(),
            "initial_state_refits_phi": ic_ests.tolist(),
            "total_sd_psi": np.sqrt(np.diag(cov_phi_to_psi(cov_tot))).tolist(),
            "gated_rank": post.rank, "gated_lambda": post.lam.tolist(),
            "gated_informed": post.informed.tolist(),
            "informed_psi": informed_psi.tolist(), "hier": hinfo,
            "prior_past_psi": {"mean": m_past_psi.tolist(), "sd": s_past_psi.tolist()},
            "prior_future_psi": {"mean": m_fut_psi.tolist(), "sd": s_fut_psi.tolist()},
            "own_future_psi_for_scoring": own,
            "psi": {m: phi_to_psi(p[0]).tolist() for m, p in params.items()},
            "sd_psi": {m: np.sqrt(np.maximum(np.diag(cov_phi_to_psi(p[1])), 0)).tolist()
                       for m, p in params.items()},
        }
        for m, (phi_m, cov_m) in params.items():
            t2 = time.time()
            if m == "kf_state":
                mean, var = mean_kf, var_kf
            else:
                mean = forecast(sim, ua, phi_m, n, shape)
                var = var_kf + param_variance(sim, ua, phi_m, cov_m, n, shape, mean)
            sc = score(mean.reshape(truth.shape), truth, exps[k].dx_um,
                       cfg["evaluation"]["front_threshold"], var.reshape(truth.shape), obs_var)
            if m != "kf_state":
                sc["param_var_share"] = float(np.mean(var - var_kf) / np.mean(var))
            rec["methods"][m][int(o)] = sc
            runtime[m] += time.time() - t2 + (t_fit if m.startswith("twin_param") else 0.0)
    rec["runtime_s"] = runtime
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True, choices=["main"])
    p.add_argument("--config", type=Path,
                   default=ROOT / "configs/phase10_parameter_estimation.yaml")
    p.add_argument("--out-dir", type=Path, default=OUT)
    p.add_argument("--folds", type=int, nargs="*")
    p.add_argument("--settings", nargs="*")
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing cached fold records instead of validating them")
    args = p.parse_args()
    p10 = yaml.safe_load(args.config.read_text())
    p7 = yaml.safe_load((ROOT / p10["observation_config"]).read_text())
    cfg = dtc.load_config(ROOT / p10["model_config"])
    proto = yaml.safe_load((ROOT / p10["protocol_config"]).read_text())
    cfg_payload = json.dumps({"p10": p10, "p7": p7, "cfg": cfg, "proto": proto},
                             sort_keys=True, default=str)
    cfg_hash = hashlib.sha256(cfg_payload.encode()).hexdigest()
    cur_commit = commit()
    exps, sim = dtc.setup(cfg, ROOT)
    fits = {int(k): np.array(v) for k, v in json.loads(
        (ROOT / "reports/experiments/phase7/fits.json").read_text()).items()}
    ident = json.loads((ROOT / "reports/experiments/phase10/real/loo_window_fits.json")
                       .read_text())
    settings = {s.name: s for s in settings_from_config(p7["settings"])}
    ctx = (p10, p7, cfg, proto, exps, sim, fits, ident, settings, cfg_hash)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sname in args.settings or list(settings):
        seeds = [0] if settings[sname].pattern == "all" else (args.seeds or p7["seeds"])
        for seed in seeds:
            for k in args.folds or sorted(exps):
                path = args.out_dir / f"{sname}_s{seed}_fold_{k}.json.gz"
                if path.exists() and not args.overwrite:
                    with gzip.open(path, "rt") as f:
                        cached = json.load(f)
                    if cached.get("commit") != cur_commit or cached.get("config_hash") != cfg_hash:
                        raise RuntimeError(
                            f"Cached record {path} does not match current commit/config "
                            f"(use --overwrite or a fresh --out-dir)"
                        )
                    continue
                t0 = time.time()
                rec = run_record(k, sname, seed, ctx)
                with gzip.open(path, "wt") as f:
                    json.dump(rec, f)
                prim = {m: np.mean([np.mean(v["rmse"]) for v in r.values()])
                        for m, r in rec["methods"].items()}
                ranks = [rec["params"][o]["gated_rank"] for o in rec["params"]]
                print(f"fold {k} {sname} s{seed} ({time.time() - t0:.0f}s) ranks {ranks}: "
                      + ", ".join(f"{m} {v:.1f}" for m, v in prim.items()), flush=True)


if __name__ == "__main__":
    main()
