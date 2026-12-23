"""Prefix retrieval and nested radius selection for the complete hourly MV3 release."""

from __future__ import annotations

from math import sqrt

import numpy as np

from .mv3_frames import censored
from .spheroid_twin import displacement, fit_curve

MODELS = ("decelerating", "persistence", "profile", "neighbors", "radial")
CHANNELS = ("radius", "extent", "occupied", "dispersed")
VERSION = "mv3-search-1"


def _pack(rows):
    r0 = rows[0]["values"]["radius"]
    x = np.array([[o["values"][k] for k in CHANNELS] for o in rows], dtype=float)
    x /= [r0, r0, r0**2, r0**2]
    return dict(
        r0=r0,
        x=x.tolist(),
        sd=[o["sd"]["radius"] / r0 for o in rows],
        edge=[censored(o) for o in rows],
    )


def _rate(q):
    """Estimate signed d(R/R0)^2/dt with a zero-centred prior."""
    prior = 0.08
    frozen = dict(rate=0.0, sd=prior, status="frozen")
    start = max(0, len(q["x"]) - 5)
    for i in range(len(q["x"]) - 1, start - 1, -1):
        if q["edge"][i]:
            start = i + 1
            break
    if len(q["x"]) - start < 3:
        return frozen
    r = np.array(q["x"][start:])[:, 0]
    w = np.maximum(0.02, 2 * r * q["sd"][start:]) ** -2
    t = np.arange(len(r))
    t = t - np.average(t, weights=w)
    info = float(w @ (t * t))
    if info < prior**-2:
        return frozen
    var = 1 / (info + prior**-2)
    raw = float((w * t) @ (r * r)) * var
    rate = float(np.clip(raw, -3 * prior, 3 * prior))
    return dict(rate=rate, sd=sqrt(var), status="bounded" if rate != raw else "updated")


def _rank(q, bank):
    """Rank using only simultaneous observations. Reference suffixes never set scales."""
    n = len(q["x"])
    query = np.log1p(q["x"])
    rows = []
    for uid, ref in bank.items():
        d = np.log1p(ref["x"][:n]) - query
        # Keep the benchmark radius on flagged frames. Downweight clipped texture.
        edge = np.logical_or(q["edge"], ref["edge"][:n])
        d[edge, 1:] *= 0.5
        rows.append(dict(uid=uid, distance=float(np.sqrt(np.mean(d * d))), flagged=int(edge.sum())))
    return sorted(rows, key=lambda a: (a["distance"], a["uid"]))


def _curves(q, bank):
    t = len(q["x"]) - 1
    r = q["x"][-1][0]
    h = np.arange(1, 26 - t)
    matches = _rank(q, bank)
    params = _rate(q)
    increments = np.array(
        [np.array(bank[m["uid"]]["x"][t + 1 :])[:, 0] - bank[m["uid"]]["x"][t][0] for m in matches]
    )
    phi = np.mean([b["phi"] for b in bank.values()], axis=0)
    curve = displacement(phi, np.arange(t, 26), "decelerating")[0]
    radial = r * r + params["rate"] * 4 * (1 - np.exp(-h / 4))
    values = np.column_stack(
        (
            r + (curve[1:] - curve[0]) / q["r0"],
            np.full(len(h), r),
            r + increments.mean(axis=0),
            r + increments[:2].mean(axis=0),
            np.sqrt(np.maximum(0, radial)),
        )
    )
    return np.maximum(0, values), matches, params


def _prefix(ref, t):
    return dict(r0=ref["r0"], **{k: ref[k][: t + 1] for k in ("x", "sd", "edge")})


def _errors(bank, t):
    errors = []
    for uid, ref in bank.items():
        others = {k: v for k, v in bank.items() if k != uid}
        forecasts, _, _ = _curves(_prefix(ref, t), others)
        errors.append(forecasts - np.array(ref["x"][t + 1 :])[:, :1])
    return np.array(errors)


def _policy(errors):
    """First index breaks exact ties in favour of earlier, simpler options."""
    result = []
    for lo, hi in ((0, 3), (3, 8), (8, 21)):
        e = errors[:, lo:hi, :]
        if e.shape[1]:
            risk = np.sqrt(np.mean(e**2, axis=1)).mean(axis=0)
            result += [
                dict(
                    model=MODELS[int(risk.argmin())],
                    risk=dict(zip(MODELS, risk.tolist(), strict=True)),
                )
            ] * e.shape[1]
    return result


def build_index(training, target, transfer=False):
    """Call after fold validation. All priors, decisions and residuals exclude target."""
    arm = target.split("/")[0]
    if target in training or (transfer and any(k.split("/")[0] == arm for k in training)):
        raise ValueError("contaminated search fold")
    bank = {}
    for uid, rows in sorted(training.items()):
        if not transfer and uid.split("/")[0] != arm:
            continue
        if [o["t"] for o in rows] != list(range(26)) or any(o["uid"] != uid for o in rows):
            raise ValueError("invalid reference series")
        ref = _pack(rows)
        ref["phi"] = fit_curve(
            np.array([o["values"]["radius"] for o in rows]), np.arange(26), "decelerating"
        ).tolist()
        bank[uid] = ref
    if len(bank) < 4:
        raise ValueError("nested search requires at least four reference spheroids")
    policy = {}
    for t in range(4, 25):
        errors = _errors(bank, t)
        choices = _policy(errors)
        residuals = []
        for i, uid in enumerate(bank):
            inner = {k: v for k, v in bank.items() if k != uid}
            selected = _policy(_errors(inner, t))
            residuals.append(
                [abs(errors[i, j, MODELS.index(s["model"])]) for j, s in enumerate(selected)]
            )
        widths = np.quantile(residuals, 0.9, axis=0, method="higher")
        policy[str(t)] = [dict(**c, width=float(w)) for c, w in zip(choices, widths, strict=True)]
    return dict(version=VERSION, target=target, transfer=transfer, bank=bank, policy=policy)


def predict(index, history):
    """One snapshot for all remaining integer leads. No target suffix is accepted."""
    uid = index["target"]
    t = len(history) - 1
    if (
        uid in index["bank"]
        or index["version"] != VERSION
        or not 4 <= t < 25
        or any(o["uid"] != uid or o["t"] != i for i, o in enumerate(history))
    ):
        raise ValueError("search requires a clean fold and hourly prefix from 0 to 4–24 h")
    q = _pack(history)
    curves, matches, params = _curves(q, index["bank"])
    forecasts = []
    for values, choice in zip(curves * q["r0"], index["policy"][str(t)], strict=True):
        candidates = dict(zip(MODELS, values.tolist(), strict=True))
        point = candidates[choice["model"]]
        width = choice["width"] * q["r0"]
        forecasts.append(
            dict(
                model=choice["model"],
                radius=point,
                risk=choice["risk"],
                candidates=candidates,
                band=[max(0.0, point - width), point + width],
            )
        )
    return dict(matches=matches, radial=params, forecasts=forecasts)
