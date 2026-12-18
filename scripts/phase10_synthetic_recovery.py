"""Phase 10 synthetic parameter-recovery benchmark (configs/phase10_parameter_estimation.yaml).

Truth: Fisher–KPP trajectories with known (D, r, K), integrated with 4x finer time steps
than the estimator (no inverse crime), on the Track A grid with 12-cell open padding.
Observations: the Phase 7 measurement process (masks, cadence) with Gaussian noise.
The estimator gets the window-start state with a smooth error of the RMS the Phase 7
state twin achieves for that pattern, then fits the window (fit_window) and gates the
update against a broad prior (gated_update).

    PYTHONPATH=src python scripts/phase10_synthetic_recovery.py --part main [--shard i/n]
    PYTHONPATH=src python scripts/phase10_synthetic_recovery.py --part summary
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import subprocess
import time
from pathlib import Path

import jax
import numpy as np
import yaml
from scipy.ndimage import gaussian_filter

from digital_twin import config as dtc
from digital_twin.limited_obs import ObsSetting, settings_from_config
from digital_twin.param_estimation import (
    WindowObs,
    cov_phi_to_psi,
    fit_window,
    gated_update,
    phi_to_psi,
)
from digital_twin.physics import fisher_kpp as fk
from digital_twin.simulation import make_initial_condition

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/phase10/synthetic"
Z90 = 1.6448536269514722


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def smooth_error(shape, rms, seed):
    if rms <= 0:
        return np.zeros(shape)
    e = gaussian_filter(np.random.default_rng([seed, 77]).normal(size=shape), 2.0)
    return e * rms / e.std()


def cases(p10):
    sy = p10["synthetic"]
    out = []
    for pname, pattern, nname, win, seed in itertools.product(
            sy["parameters"], sy["patterns"], sy["noise_sd"], sy["windows"], sy["seeds"]):
        out.append(dict(kind="main", geometry=sy["geometry_main"], params=pname,
                        pattern=pattern, noise=nname, window=win, seed=seed, ic="pattern"))
    for geo, pattern, seed in itertools.product(sy["geometry_sweep"], ["full", "rand10"],
                                                sy["seeds"]):
        out.append(dict(kind="geometry", geometry=geo, params="typical", pattern=pattern,
                        noise="medium", window=[0, 36], seed=seed, ic="pattern"))
    sc = sy["special_cases"]
    for pattern, seed in itertools.product(sc["exact_initial_state"]["patterns"], sy["seeds"]):
        for win in sy["windows"]:
            out.append(dict(kind="exact_ic", geometry=sy["geometry_main"], params="typical",
                            pattern=pattern, noise="medium", window=win, seed=seed, ic="exact"))
    for pattern, seed in itertools.product(["full", "rand10"], sy["seeds"]):
        out.append(dict(kind="k_unidentifiable", geometry="low_density", params="typical",
                        pattern=pattern, noise="low", window=sc["k_unidentifiable"]["window"],
                        seed=seed, ic="pattern"))
        for win in sc["misspecified_time_varying_r"]["windows"]:
            out.append(dict(kind="misspecified", geometry=sy["geometry_main"],
                            params="typical", pattern=pattern, noise="medium", window=win,
                            seed=seed, ic="pattern"))
    return out


def setting_for(pattern, p7):
    named = {s.name: s for s in settings_from_config(p7["settings"])}
    return named[pattern] if pattern in named else ObsSetting(pattern, "all")


def initial_field(case, exps, p10, dx):
    sy = p10["synthetic"]
    if case["geometry"] == "real_experiment_1_frame0":
        return exps[1].density[0].copy()
    if case["geometry"] == "real_experiment_3_frame0":
        return exps[3].density[0].copy()
    if case["geometry"] == "synthetic_circular":
        return make_initial_condition((50, 50), dx_um=dx, geometry="circular",
                                      peak_density=2200.0, radius_um=1200.0)
    if case["geometry"] == "low_density":
        k = sy["parameters"][case["params"]][2]
        frac = sy["special_cases"]["k_unidentifiable"]["initial_peak_fraction_of_K"]
        return make_initial_condition((50, 50), dx_um=dx, geometry="circular",
                                      peak_density=frac * k, radius_um=1200.0)
    raise ValueError(case["geometry"])


def build_window(case, ctx):
    """Truth, observations and the (erroneous) window-start state for one case."""
    p10, p7, exps, sim, sim_truth, dx, dt, bounds = ctx
    sy = p10["synthetic"]
    D, r, K = sy["parameters"][case["params"]]
    phi_true = np.log([D, r, K])
    u0 = initial_field(case, exps, p10, dx)
    s, o = case["window"]
    n = o
    if case["kind"] == "misspecified":
        ms = sy["special_cases"]["misspecified_time_varying_r"]
        rs = np.linspace(ms["r_start"], ms["r_end"], 77)
        traj = [u0]
        for k in range(n):
            traj.append(np.asarray(sim_truth(traj[-1], np.log([D, rs[k], K]), 1))[0])
        traj = np.stack(traj)
        phi_true = np.log([D, rs[s:o].mean(), K])          # window-average effective r
    else:
        traj = np.concatenate([u0[None], np.asarray(sim_truth(u0, phi_true, n))])
    setting = setting_for(case["pattern"], p7)
    noise = sy["noise_sd"][case["noise"]]
    rng = np.random.default_rng([case["seed"], 11])
    steps, idx, ys = [], [], []
    for k in range(s + 1, o + 1):
        if not setting.observed(k):
            continue
        i = setting.pixels(u0.shape, case["seed"], 1, k)
        steps.append(k - s)
        idx.append(i)
        ys.append(traj[k].ravel()[i] + rng.normal(0, noise, i.size))
    rms = 0.0 if case["ic"] == "exact" else sy["initial_state_error_rms"][case["pattern"]]
    start = np.maximum(traj[s] + smooth_error(u0.shape, rms, case["seed"]), 0.0)
    win = WindowObs(start, steps, idx, ys)
    return win, phi_true, traj, noise, rms, K


def run_case(case, ctx):
    p10, p7, exps, sim, sim_truth, dx, dt, bounds = ctx
    sy, est = p10["synthetic"], p10["estimator"]
    win, phi_true, traj, noise, rms, K = build_window(case, ctx)
    s, o = case["window"]
    pm = np.log(sy["prior"]["mean"])
    psd = np.asarray(sy["prior"]["sd_log"])
    t0 = time.time()
    fit = fit_window(sim, win, noise, pm, psd, bounds=bounds, weak=est["weak_prior_multiplier"],
                     starts=tuple(est["starts"]), tile=est["cluster_tile_pixels"],
                     seed=case["seed"])
    secs = time.time() - t0
    post = gated_update(fit.phi, fit.info_robust_phi, pm, np.diag(psd**2),
                        est["informed_lambda_min"])
    post_naive = gated_update(fit.phi, fit.info_naive_phi, pm, np.diag(psd**2),
                              est["informed_lambda_min"])
    psi_true = phi_to_psi(phi_true)
    rec = {**case, "phi_true": phi_true.tolist(), "psi_true": psi_true.tolist(),
           "n_obs": fit.n_obs, "seconds": secs, "fit": fit.summary(),
           "max_density_frac_K": float(traj[s:o + 1].max() / K)}
    for name, p in (("robust", post), ("naive", post_naive)):
        cov_psi = cov_phi_to_psi(p.cov)
        rec[f"posterior_{name}"] = {
            "phi": p.mean.tolist(), "psi": phi_to_psi(p.mean).tolist(),
            "sd_phi": np.sqrt(np.diag(p.cov)).tolist(),
            "sd_psi": np.sqrt(np.diag(cov_psi)).tolist(),
            "rank": p.rank, "lambda": p.lam.tolist(), "informed": p.informed.tolist(),
            "directions": p.directions.tolist()}
    return rec


def ic_part(args, p10):
    """Amendment A1 check: robust + initial-state uncertainty on the medium-noise main cases.

    The initial-state draws come from the same error model as the realised error (smooth
    field of the pattern's RMS) with different seeds; the estimator never sees the truth.
    """
    from digital_twin.param_estimation import (  # noqa: PLC0415
        combined_information,
        initial_state_covariance,
    )
    ctx = make_ctx(p10)
    sy, est = p10["synthetic"], p10["estimator"]
    allc = [c for c in cases(p10) if c["kind"] == "main" and c["noise"] == "medium"]
    i, n = map(int, args.shard.split("/"))
    todo = allc[i::n]
    base = {}
    for f in sorted(args.out_dir.glob("records_shard*.jsonl.gz")):
        for rec in _read_jsonl(f):
            base[rec["key"]] = rec
    path = args.out_dir / f"ic_shard{i}of{n}.jsonl.gz"
    done = {r["key"] for r in _read_jsonl(path)} if path.exists() else set()
    pm, psd = np.log(sy["prior"]["mean"]), np.asarray(sy["prior"]["sd_log"])
    t0 = time.time()
    with gzip.open(path, "at") as f:
        for j, case in enumerate(todo):
            key = json.dumps(case, sort_keys=True)
            if key in done:
                continue
            win, phi_true, traj, noise, rms, K = build_window(case, ctx)
            phi_hat = np.asarray(base[key]["fit"]["phi"])
            s = case["window"][0]
            samples = [np.maximum(traj[s] + smooth_error(traj[s].shape, rms, 1000 + 97 * case[
                "seed"] + m), 0.0) for m in range(sy["initial_state_samples"])]
            cov_ic, ests = initial_state_covariance(
                ctx[3], win, noise, phi_hat, samples, pm, psd, bounds=ctx[7],
                weak=est["weak_prior_multiplier"])
            refit = fit_window(ctx[3], win, noise, pm, psd, bounds=ctx[7],
                               weak=est["weak_prior_multiplier"], starts=(0.0,),
                               tile=est["cluster_tile_pixels"], x0=phi_hat)
            cov_rob = refit.cov_robust_phi            # same optimum; full covariance
            info = combined_information(cov_rob, cov_ic)
            post = gated_update(phi_hat, info, pm, np.diag(psd**2), est["informed_lambda_min"])
            f.write(json.dumps({"key": key, **case, "phi_true": phi_true.tolist(),
                                "phi_hat": phi_hat.tolist(),
                                "sd_ic_phi": np.sqrt(np.diag(cov_ic)).tolist(),
                                "sd_total_phi": np.sqrt(np.diag(cov_rob + cov_ic)).tolist(),
                                "ic_refits": ests.tolist(), "rank_total": post.rank,
                                "posterior_phi": post.mean.tolist(),
                                "posterior_sd_phi": np.sqrt(np.diag(post.cov)).tolist(),
                                "commit": commit()}) + "\n")
            f.flush()
            if j % 20 == 0:
                print(f"ic shard {i}/{n}: {j + 1}/{len(todo)} ({time.time() - t0:.0f}s)",
                      flush=True)
    print(f"ic shard {i}/{n} done ({time.time() - t0:.0f}s)")


def _read_jsonl(path):
    out = []
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                out.append(json.loads(line))
    except EOFError:            # a shard that is still being written
        pass
    return out


def make_ctx(p10):
    p7 = yaml.safe_load((ROOT / p10["observation_config"]).read_text())
    cfg = dtc.load_config(ROOT / p10["model_config"])
    exps, _ = dtc.setup(cfg, ROOT)
    e = exps[1]
    dx, dt = e.dx_um, e.dt_h
    ph = cfg["physics"]
    n_sub = fk.stable_substeps(dt, dx, ph["d_max"], ph["r_max"])
    sim = fk.make_simulator(dx, dt, n_sub, ph["pad_cells"])
    sim_truth = fk.make_simulator(dx, dt, n_sub * p10["synthetic"]["truth_substep_multiplier"],
                                  ph["pad_cells"])
    bounds = (np.log(ph["fit_lower"]), np.log(ph["fit_upper"]))
    return (p10, p7, exps, sim, sim_truth, dx, dt, bounds)


def main_part(args, p10):
    ctx = make_ctx(p10)
    allc = cases(p10)
    i, n = map(int, args.shard.split("/"))
    todo = allc[i::n]
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"records_shard{i}of{n}.jsonl.gz"
    done = {r["key"] for r in _read_jsonl(path)} if path.exists() else set()
    c = commit()
    t0 = time.time()
    with gzip.open(path, "at") as f:
        for j, case in enumerate(todo):
            key = json.dumps(case, sort_keys=True)
            if key in done:
                continue
            rec = run_case(case, ctx)
            rec["key"], rec["commit"] = key, c
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if j % 25 == 0:
                print(f"shard {i}/{n}: {j + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"shard {i}/{n} done: {len(todo)} cases, {time.time() - t0:.0f}s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True, choices=["main", "ic", "count", "summary"])
    p.add_argument("--config", type=Path,
                   default=ROOT / "configs/phase10_parameter_estimation.yaml")
    p.add_argument("--out-dir", type=Path, default=OUT)
    p.add_argument("--shard", default="0/1")
    args = p.parse_args()
    p10 = yaml.safe_load(args.config.read_text())
    if args.part == "count":
        cs = cases(p10)
        print(len(cs), {k: sum(c["kind"] == k for c in cs) for k in {c["kind"] for c in cs}})
    elif args.part == "main":
        main_part(args, p10)
    elif args.part == "ic":
        ic_part(args, p10)
    else:
        import sys  # noqa: PLC0415
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from phase10_summary import synthetic_summary  # noqa: PLC0415
        synthetic_summary(args.out_dir)


if __name__ == "__main__":
    main()
