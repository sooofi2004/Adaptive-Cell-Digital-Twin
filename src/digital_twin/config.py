"""Shared setup for Track A scripts: configuration, data, simulator, per-experiment fits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .data import mdck
from .estimation import fit_log_parameters
from .physics import fisher_kpp as fk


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


def fit_experiment(sim, exp: mdck.MDCKExperiment, cfg: dict, last_frame: int | None = None):
    """Least-squares Fisher–KPP fit from frame 0 using frames 1..last_frame only."""
    ph = cfg["physics"]
    last = exp.density.shape[0] - 1 if last_frame is None else last_frame
    idx = np.arange(1, last + 1)
    bounds = (np.log(ph["fit_lower"]), np.log(ph["fit_upper"]))
    return fit_log_parameters(sim, exp.density[0], exp.density[idx], idx,
                              np.log(ph["fit_init"]), bounds)
