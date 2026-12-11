"""Split-conformal calibration with experiments, not pixels, as the exchangeable units.

Pixels of one density field are spatially correlated, so they are not
exchangeable calibration units; experiments are. Each calibration experiment
contributes one score built from its normalised pixel errors
s = |y − μ| / σ:

  fraction  the β-quantile of s over the experiment's pixels; an interval
            μ ± q σ with q ≥ this score covers at least a fraction β of them
  max       the largest s; q ≥ this score covers every scored pixel

With n calibration scores, the ⌈(n + 1)(1 − α)⌉-th smallest is the conformal
quantile. If the experiments are exchangeable, a new experiment's score falls
below it with probability at least 1 − α. The rank must not exceed n, so the
largest attainable level is n / (n + 1): 0.875 with seven calibration
experiments, which cannot support a 90 % experiment-level statement.
"""

from __future__ import annotations

import math

import numpy as np


def conformal_rank(n: int, level: float) -> int | None:
    """1-based rank of the conformal quantile, or None if ``level`` needs more than n scores."""
    r = math.ceil((n + 1) * level - 1e-12)
    return r if r <= n else None


def max_level(n: int) -> float:
    return n / (n + 1)


def experiment_score(y, mu, sd, kind: str = "fraction", beta: float = 0.9) -> float:
    s = np.abs(np.asarray(y) - np.asarray(mu)) / np.asarray(sd)
    if kind == "fraction":
        return float(np.quantile(s, beta, method="higher"))
    if kind == "max":
        return float(s.max())
    raise ValueError(f"unknown score kind {kind!r}")


def conformal_quantile(scores, level: float) -> float | None:
    """Conformal quantile of experiment-level scores; None if the level is unattainable."""
    s = np.sort(np.asarray(scores, dtype=float))
    r = conformal_rank(s.size, level)
    return None if r is None else float(s[r - 1])
