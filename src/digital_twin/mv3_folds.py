"""Outer held-out exclusion and inner spheroid cross-fitting for MV3."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .mv3_frames import OFFSETS, SETTINGS
from .mv3_online import PRIMARY, OnlineTwin, digest, replay, scale
from .mv3_search import build_index
from .spheroid_twin import fit_curve

ORIGINS = (4, 8, 12, 16)
SCHEDULE = {t: list(range(1, 26 - t)) for t in ORIGINS}
Cohort = dict[str, list[dict]]


def condition(uid: str) -> str:
    return uid.split("/", 1)[0]


def split(data: Cohort, target: str, transfer: bool = False) -> Cohort:
    return {
        k: v
        for k, v in data.items()
        if k != target and (not transfer or condition(k) != condition(target))
    }


def _fit(train: Cohort, target: str, transfer: bool) -> dict:
    keys = sorted(k for k in train if transfer or condition(k) == condition(target))
    if not keys or target in train:
        raise ValueError("empty or contaminated fold")
    profiles = defaultdict(list)
    phis = []
    for k in keys:
        series = train[k]
        if any(o["uid"] != k for o in series) or [o["t"] for o in series] != list(range(26)):
            raise ValueError("training requires distinct, complete hourly MV3 series")
        r0 = series[0]["values"]["radius"]
        for name in PRIMARY:
            profiles[name].append([o["values"][name] / scale(name, r0) for o in series])
        phis.append(
            fit_curve(
                np.array([o["values"]["radius"] for o in series]), np.arange(26), "decelerating"
            )
        )
    return dict(
        training=keys,
        target=target,
        calibration=[],
        widths={},
        end=25,
        settings={**SETTINGS, "offsets": list(OFFSETS), "quantile": 0.90},
        training_digest=digest({k: train[k] for k in keys}),
        phi=np.mean(phis, axis=0).tolist(),
        profiles={k: np.mean(x, axis=0).tolist() for k, x in profiles.items()},
    )


def _balanced_quantile(clusters: dict[str, list[float]]) -> float:
    # Each spheroid has mass one even if some origins were censored.
    pairs = sorted((v, 1 / len(group)) for group in clusters.values() for v in group)
    total = 0.0
    for value, weight in pairs:
        total += weight
        if total >= 0.9 * len(clusters) - 1e-10:
            return value
    raise ValueError("no residuals")


def fit_prior(train: Cohort, target: str, transfer: bool = False, *, search: bool = False) -> dict:
    """Pass only outer training data. No target arrays, residuals or scalers enter."""
    if target in train or (transfer and any(condition(k) == condition(target) for k in train)):
        raise ValueError("outer holdout in training data")
    prior = _fit(train, target, transfer)
    residuals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    inner = {}
    for k in sorted(train):
        fold = _fit(split(train, k, transfer), k, transfer)
        inner[k] = fold["training"]
        trial = replay(OnlineTwin(k, fold), iter(train[k]), SCHEDULE)
        r0 = trial.get_state()["r0"]
        truth = {(s["origin"], s["target"]): s["actual"] for s in trial.scores}
        for issue in trial.ledger:
            actual = truth[issue["origin"], issue["target"]]
            by_channel = residuals[str(issue["horizon"])]
            for name, v in {**issue["prediction"], "baseline": issue["baseline"]}.items():
                key = "radius" if name == "baseline" else name
                if v is not None and actual[key] is not None:
                    by_channel[name][k].append(abs(v - actual[key]) / scale(key, r0))
    prior.update(
        calibration=sorted(train),
        inner_training=inner,
        calibration_digest=digest(train),
        widths={
            h: {
                key: _balanced_quantile(groups)
                for key, groups in channels.items()
                if len(groups) >= 3
            }
            for h, channels in residuals.items()
        },
    )
    if search:
        prior["search"] = build_index(train, target, transfer)
    return prior
