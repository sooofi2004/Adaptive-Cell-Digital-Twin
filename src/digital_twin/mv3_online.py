"""Deterministic single-spheroid state, issue journal and delayed scoring."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from copy import deepcopy
from decimal import Decimal
from math import exp, hypot, isfinite, pi, sqrt
from pathlib import Path

import numpy as np

from .mv3_frames import SECTORS, UNITS, censored, direction
from .mv3_search import predict
from .spatial_phenotype import SPATIAL_FEATURE_VERSION
from .spheroid_twin import anchored_forecast

VERSION = "mv3-online-1"
PRIMARY = ("radius", "extent", "occupied", "dispersed")
RATES = {"speed": "extent", "growth": "occupied"}


def encode(record: dict) -> str:
    return json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(record: dict) -> str:
    return hashlib.sha256(encode(record).encode()).hexdigest()


def scale(key: str, r0: float) -> float:
    if key == "integrity":
        return 1.0
    return r0**2 if "²" in UNITS[key] else r0


def _target(origin: float, horizon: float) -> float:
    """Add decimal clock readings without widening timestamp matching tolerances."""
    if isinstance(origin, int) and isinstance(horizon, int):
        return origin + horizon
    return float(Decimal(str(origin)) + Decimal(str(horizon)))


def _score_values(actual: dict, issue: dict, last: dict) -> dict:
    """A rate is comparable only over the exact window used by the forecast."""
    start = issue["origin"] if issue["horizon"] <= 1 else _target(issue["target"], -1)
    if last["t"] == start:
        return actual
    return {**actual, **dict.fromkeys(RATES)}


def _validate(obs: dict, uid: str, last: dict | None) -> None:
    if obs["uid"] != uid or obs["version"] != SPATIAL_FEATURE_VERSION or not obs["source"]:
        raise ValueError("incompatible measurement")
    t = obs["t"]
    if (
        isinstance(t, bool)
        or not isinstance(t, (int, float))
        or not isfinite(t)
        or (t != 0 if last is None else t <= last["t"])
    ):
        raise ValueError("start at zero, then use strictly increasing hours")
    if "poor_focus" in obs["flags"] or (last and abs(obs["intensity"] - last["intensity"]) > 60):
        raise ValueError("unusable image focus or illumination")
    for key in (*PRIMARY, *SECTORS):
        v, sd = obs["values"][key], obs["sd"][key]
        if key in SECTORS and v is None:
            continue
        if v is None or not isfinite(v) or v < 0:
            raise ValueError("invalid image measurement")
        if key in ("radius", "extent") and v < 0.5:
            raise ValueError("unresolved radius")
        if sd is None and key in SECTORS:
            continue
        if sd is None or not isfinite(sd) or sd < 0:
            raise ValueError("invalid uncertainty")
    encode(obs)


def _derived(obs: dict, last: dict | None, r0: float) -> dict:
    v = dict(obs["values"])
    v["core"] = pi * v["radius"] ** 2
    v["integrity"] = (v["radius"] / r0) ** 2
    for rate, key in RATES.items():
        v[rate] = None
        if last and not censored(last) and not censored(obs):
            v[rate] = (v[key] - last["values"][key]) / (obs["t"] - last["t"])
    if censored(obs):
        for sector in SECTORS:
            v[sector] = None
    return v


def _line(history: list[dict], key: str, profile: list[float], unit: float) -> dict:
    """Residual local linear filter with a zero-centred Gaussian slope prior."""
    valid = []
    for o in reversed(history[-5:]):
        if censored(o):
            break
        valid.append(o)
    # Resolution floor and prior are fixed, dimensionless per hour after scaling.
    prior_sd = 0.05 if key in ("radius", "extent") else 0.25
    out = dict(
        slope=0.0,
        slope_sd=prior_sd * unit,
        information=0.0,
        status="frozen",
        prior_sd=prior_sd * unit,
        bound=3 * prior_sd * unit,
        level=history[-1]["values"][key],
        level_sd=history[-1]["sd"][key],
    )
    if len(valid) < 3 or valid[0]["t"] - valid[-1]["t"] < 2:
        return out
    t = np.array([o["t"] for o in valid])
    y = np.array([o["values"][key] for o in valid]) / unit
    base = np.interp(t, np.arange(len(profile)), profile)
    w = 1 / np.maximum([o["sd"][key] / unit for o in valid], prior_sd / 5) ** 2
    x = t - np.average(t, weights=w)
    info = float(np.dot(w, x * x))
    out["information"] = info
    if info * prior_sd**2 < 1:
        return out
    variance = 1 / (info + prior_sd**-2)
    beta = float(np.dot(w * x, y - base) * variance)
    slope = float(np.clip(beta, -3 * prior_sd, 3 * prior_sd))
    level = base[0] + np.average(y - base, weights=w) + slope * x[0]
    out.update(
        slope=slope * unit,
        slope_sd=sqrt(variance) * unit,
        level=max(0.0, float(level * unit)),
        level_sd=sqrt(1 / w.sum() + variance * x[0] ** 2) * unit,
        status="updated" if beta == slope else "bounded",
    )
    return out


class OnlineTwin:
    """Initialize from a fold-specific prior. Each observe call reveals one frame."""

    def __init__(self, uid: str, prior: dict):
        if not uid or uid != prior["target"] or uid in prior["training"] + prior["calibration"]:
            raise ValueError("target in training or calibration, or wrong fold")
        index = prior.get("search")
        if index and (index["target"] != uid or sorted(index["bank"]) != sorted(prior["training"])):
            raise ValueError("search index does not match training fold")
        self.uid = uid
        self._prior = deepcopy(prior)
        self._config = digest(prior)
        self._history: list[dict] = []
        self._state: dict = {}
        self._issued: dict[tuple[float, float], dict] = {}
        self._scores: list[dict] = []

    @property
    def ledger(self) -> list[dict]:
        return deepcopy(list(self._issued.values()))

    @property
    def scores(self) -> list[dict]:
        return deepcopy(self._scores)

    def get_state(self) -> dict:
        return deepcopy(self._state)

    def observe(self, observation: dict) -> list[dict]:
        """Validate, settle all exact matches, then assimilate. Gaps never shift targets."""
        o = deepcopy(observation)
        last = self._history[-1] if self._history else None
        if isinstance(o.get("t"), np.generic):
            o["t"] = o["t"].item()
        _validate(o, self.uid, last)
        hist = [*self._history, o]
        r0 = hist[0]["values"]["radius"]
        actual = _derived(o, last, r0)
        due = []
        for (_, target), issue in self._issued.items():
            if target != o["t"]:
                continue
            observed = _score_values(actual, issue, last)
            errors = {
                k: v - observed[k]
                for k, v in issue["prediction"].items()
                if v is not None and observed[k] is not None
            }
            if "search" in issue:
                errors["selected_radius"] = issue["search"]["radius"] - observed["radius"]
            due.append(
                dict(
                    origin=issue["origin"],
                    target=target,
                    actual=observed,
                    error=errors,
                    flags=o["flags"],
                    issue_hash=digest(issue),
                )
            )
        params = {k: _line(hist, k, self._prior["profiles"][k], scale(k, r0)) for k in PRIMARY}
        low = actual["integrity"] < 0.25
        sustained = (
            low
            and last is not None
            and o["t"] - last["t"] == 1
            and (self._state["observed"]["integrity"] < 0.25)
        )
        acceleration = acceleration_sd = None
        speed_sd = None
        if actual["speed"] is not None:
            dt = o["t"] - last["t"]
            speed_sd = hypot(o["sd"]["extent"], last["sd"]["extent"]) / dt
            previous = self._state["observed"]["speed"]
            if previous is not None:
                dt0 = last["t"] - hist[-3]["t"]
                # Shared middle measurement enters both differences with opposite signs.
                a = 2 / (dt + dt0)
                sigma = a * hypot(
                    o["sd"]["extent"] / dt,
                    hist[-3]["sd"]["extent"] / dt0,
                    last["sd"]["extent"] * (1 / dt + 1 / dt0),
                )
                gain = 25 / (25 + sigma**2)
                acceleration = gain * a * (actual["speed"] - previous)
                acceleration_sd = sqrt(gain) * sigma
        sensitivity = dict(o["sd"])
        sensitivity["speed"] = speed_sd
        sensitivity["growth"] = None
        if actual["growth"] is not None:
            sensitivity["growth"] = hypot(o["sd"]["occupied"], last["sd"]["occupied"]) / dt
        sensitivity["core"] = 2 * pi * actual["radius"] * o["sd"]["radius"]
        sensitivity["integrity"] = (
            0.0
            if last is None
            else 2
            * actual["integrity"]
            * hypot(o["sd"]["radius"] / actual["radius"], hist[0]["sd"]["radius"] / r0)
        )
        state = dict(
            uid=self.uid,
            time=o["t"],
            observed=actual,
            sd=sensitivity,
            flags=o["flags"],
            filtered=params,
            speed_sd=speed_sd,
            acceleration=acceleration,
            acceleration_sd=acceleration_sd,
            direction=direction(last, o) if last else None,
            core_status="loss" if sustained else ("low" if low else "retained"),
            r0=r0,
            config=self._config,
            version=VERSION,
        )
        self._scores.extend(due)
        self._history = hist
        self._state = state
        return deepcopy(due)

    def _prediction(self, h: float, adaptive: bool) -> dict:
        s = self._state
        t, r0, v = s["time"], s["r0"], s["observed"]
        pred = {}
        for k in PRIMARY:
            profile = self._prior["profiles"][k]
            grid = np.arange(len(profile))
            unit = scale(k, r0)
            p = s["filtered"][k]

            def point(dt, profile=profile, grid=grid, unit=unit, p=p, k=k):
                delta = np.interp(t + dt, grid, profile) - np.interp(t, grid, profile)
                correction = p["slope"] * 2 * (1 - exp(-dt / 2)) if adaptive else 0
                return max(0.0, float(v[k] + unit * delta + correction))

            pred[k] = point(h)
            for name, channel in RATES.items():
                if channel == k:
                    pred[name] = (
                        (pred[k] - point(max(0, h - 1))) / min(h, 1)
                        if v[name] is not None
                        else None
                    )
        # A persistent deficit can continue to shrink independently of the outer extent.
        if adaptive and s["core_status"] == "loss":
            pred["radius"] = min(v["radius"], pred["radius"])
        pred["core"] = pi * pred["radius"] ** 2
        pred["integrity"] = (pred["radius"] / r0) ** 2
        for k in SECTORS:
            pred[k] = (
                None
                if v[k] is None or censored(self._history[-1])
                else max(0.0, v[k] + pred["extent"] - v["extent"])
            )
        return pred

    def forecast(self, horizons: Iterable[float]) -> list[dict]:
        if not self._history:
            raise ValueError("observe a frame before forecasting")
        t = self._state["time"]
        hours = [h.item() if isinstance(h, np.generic) else h for h in horizons]
        if not hours or any(
            isinstance(h, bool)
            or not isinstance(h, (int, float))
            or not isfinite(h)
            or h <= 0
            or not t < _target(t, h) <= self._prior["end"]
            for h in hours
        ):
            raise ValueError("positive horizons within the training window required")
        snapshot = None
        if (
            "search" in self._prior
            and 4 <= t < 25
            and all(o["t"] == i for i, o in enumerate(self._history))
            and any(float(h).is_integer() for h in hours)
        ):
            snapshot = predict(self._prior["search"], self._history)
        records = []
        for h in hours:
            target = _target(t, h)
            key = t, target
            if key not in self._issued:
                pred = self._prediction(h, True)
                fixed = self._prediction(h, False)
                base = float(
                    anchored_forecast(
                        self._state["observed"]["radius"],
                        t,
                        self._prior["phi"],
                        [target],
                        "decelerating",
                    )[0, 0]
                )
                bands = {}
                widths = self._prior["widths"].get(str(int(np.ceil(h))), {})
                for k, v in {**pred, "baseline": base}.items():
                    if v is None or k not in widths:
                        continue
                    d = widths[k] * scale("radius" if k == "baseline" else k, self._state["r0"])
                    bands[k] = [v - d if k in RATES else max(0.0, v - d), v + d]
                record = dict(
                    uid=self.uid,
                    origin=t,
                    target=target,
                    horizon=h,
                    prediction=pred,
                    frozen=fixed,
                    baseline=base,
                    interval90=bands,
                    version=VERSION,
                    config=self._config,
                    state_hash=digest(self._state),
                    flags=self._state["flags"],
                    sources=[[o["t"], o["source"]] for o in self._history],
                )
                if snapshot and float(h).is_integer():
                    record["search"] = dict(
                        **snapshot["forecasts"][int(h) - 1],
                        matches=snapshot["matches"],
                        radial=snapshot["radial"],
                    )
                self._issued[key] = record
            records.append(self._issued[key])
        return deepcopy(records)

    def checkpoint(self) -> str:
        data = dict(
            schema=1,
            engine=VERSION,
            uid=self.uid,
            prior=self._prior,
            history=self._history,
            state=self._state,
            ledger=list(self._issued.values()),
            scores=self._scores,
        )
        return encode(dict(payload=data, checksum=digest(data)))

    def save_checkpoint(self, path: Path) -> None:
        path.write_text(self.checkpoint(), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, source: str | Path, *, through: float) -> OnlineTwin:
        """Rebuild from the visible prefix and verify every issue, score and state."""
        obj = json.loads(source.read_text() if isinstance(source, Path) else source)
        data = obj["payload"]
        if (
            not isfinite(through)
            or data["schema"] != 1
            or data["engine"] != VERSION
            or digest(data) != obj["checksum"]
        ):
            raise ValueError("incompatible or damaged checkpoint")
        twin = cls(data["uid"], data["prior"])
        for o in data["history"]:
            if o["t"] > through:
                raise ValueError("checkpoint exceeds the visible prefix")
            twin.observe(o)
            hours = [f["horizon"] for f in data["ledger"] if f["origin"] == o["t"]]
            if hours:
                twin.forecast(hours)
        if twin.checkpoint() != encode(obj):
            raise ValueError("inconsistent checkpoint")
        return twin


def replay(
    twin: OnlineTwin, stream: Iterable[dict], origins: dict[float, list[float]]
) -> OnlineTwin:
    for observation in stream:
        twin.observe(observation)
        if observation["t"] in origins:
            twin.forecast(origins[observation["t"]])
    return twin
