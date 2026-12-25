"""Known-truth check of velocity recovery. Simulated trajectories only."""

from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_growth import write

from digital_twin.growth import Archive

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    grid = np.array([0, 3, 5, 7, 10, 12, 14, 17])

    # Independent random slopes, saturating net growth and 2 px measurement noise.
    def generate(n):
        start = rng.normal(110, 4, (n, 1))
        v = rng.normal(13, 1.3, (n, 1))
        truth = start + v * (-np.expm1(-0.06 * grid)) / 0.06
        return truth, truth + rng.normal(0, 2, truth.shape)

    rows = []
    for _rep in range(50):
        _, ref = generate(24)
        bank = Archive.fit(grid, {str(i): row for i, row in enumerate(ref)})
        truth, observed = generate(20)
        for x, y in zip(truth, observed, strict=True):
            twin = bank.start("new")
            for j, t in enumerate(grid):
                twin.observe(t, y[j])
                if j == 0:
                    continue
                dt = grid[j] - grid[j - 1]
                target = (x[j] - x[j - 1]) / dt
                state = twin.state()
                err = state["velocity"] - target
                rows.append(
                    dict(
                        day=t,
                        raw=(y[j] - y[j - 1]) / dt - target,
                        error=err,
                        covered=abs(err) <= 1.645 * state["velocity_sd"],
                    )
                )
    results = []
    for t, d in pd.DataFrame(rows).groupby("day"):
        results.append(
            dict(
                day=t,
                simulations=len(d),
                bias=d.error.mean(),
                rmse=np.sqrt((d.error**2).mean()),
                raw_rmse=np.sqrt((d.raw**2).mean()),
                model_90_coverage=d.covered.mean(),
            )
        )
    (Path(__file__).resolve().parents[1] / "reports/experiments/growth").mkdir(exist_ok=True)
    write(pd.DataFrame(results), "simulated_velocity")
