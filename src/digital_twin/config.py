"""Shared setup for Track A scripts: configuration, data, simulator, per-experiment fits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .data import mdck
from .estimation import fit_log_parameters
from .metrics import noise_sd_estimate
from .physics import fisher_kpp as fk
from .pod import POD, fit_pod


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def setup(cfg: dict, root: Path):
    """Load downsampled experiments and build the padded finite-difference simulator."""
    exps = mdck.load_all(root / cfg["data_dir"], downsample=cfg["downsample"])
    e = next(iter(exps.values()))
    ph = cfg["physics"]
    n_sub = fk.stable_substeps(e.dt_h, e.dx_um, ph["d_max"], ph["r_max"])
    sim = fk.make_simulator(e.dx_um, e.dt_h, n_sub, ph["pad_cells"])
    return exps, sim


@dataclass(frozen=True)
class FoldSetup:
    train_ids: tuple[int, ...]
    phis: np.ndarray  # (n_train, 3) log-parameter fits
    pod: POD
    obs_sd: float


def excluded_experiments(test_k: int, forecaster: str, operator_tests=()) -> set[int]:
    """Experiments that no training-side quantity of a fold may use.

    For the finite-difference model that is the held-out experiment. An operator
    was trained without all of its test experiments, so when it forecasts any of
    them, every one of them is withheld from the fold's prior, POD and noise level.
    """
    if forecaster == "fd":
        return {test_k}
    if forecaster == "operator":
        if test_k not in operator_tests:
            raise ValueError(f"experiment {test_k} is not an operator test experiment")
        return set(operator_tests)
    raise ValueError(f"unknown forecaster {forecaster!r}")


def fold_setup(exps: dict, sim, cfg: dict, exclude: set[int], fits: dict | None = None
               ) -> FoldSetup:
    """Parameter fits, POD and observation-noise level from experiments not in ``exclude``.

    ``fits`` may hold precomputed per-experiment log-parameter fits (each uses only its
    own experiment's frames); missing ones are fitted here.
    """
    train = {k: e for k, e in exps.items() if k not in exclude}
    if not train:
        raise ValueError("no training experiments left after exclusion")
    phis = np.stack([fits[k] if fits is not None and k in fits
                     else fit_experiment(sim, e, cfg).phi for k, e in train.items()])
    pod = fit_pod(np.concatenate([e.density for e in train.values()]),
                  rank=cfg["twin"]["pod_rank"])
    obs_sd = float(np.mean([noise_sd_estimate(e.density) for e in train.values()]))
    return FoldSetup(tuple(train), phis, pod, obs_sd)


def fit_experiment(sim, exp: mdck.MDCKExperiment, cfg: dict, last_frame: int | None = None):
    """Least-squares Fisher–KPP fit from frame 0 using frames 1..last_frame only."""
    ph = cfg["physics"]
    last = exp.density.shape[0] - 1 if last_frame is None else last_frame
    idx = np.arange(1, last + 1)
    bounds = (np.log(ph["fit_lower"]), np.log(ph["fit_upper"]))
    return fit_log_parameters(sim, exp.density[0], exp.density[idx], idx,
                              np.log(ph["fit_init"]), bounds)
