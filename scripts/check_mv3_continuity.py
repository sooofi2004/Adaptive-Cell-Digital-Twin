"""Recompute mask overlap and compare the registered core-loss endpoint across thresholds."""

from __future__ import annotations

import json

import pandas as pd
from prepare_mv3 import CACHE, ROOT

from digital_twin.mv3_continuity import NOMINAL, continuity_rows


def first_loss(rows: pd.DataFrame) -> int | None:
    """First of two adjacent low observations strictly after hour eight."""
    fraction = rows.set_index("hour")["area_fraction"].reindex(range(9, 26))
    low = fraction.lt(0.25)
    hits = low & low.shift(-1, fill_value=False)
    return int(hits.idxmax()) if hits.any() else None


def main():
    raw = ROOT / "data/raw/a549_mv3/MV3_collagen_2.4"
    out = ROOT / "reports/experiments/mv3_online"
    run = ROOT / "runs/mv3_online"
    run.mkdir(parents=True, exist_ok=True)
    data = json.loads(CACHE.read_text())["series"]
    rows = pd.DataFrame(
        row for uid, series in sorted(data.items()) for row in continuity_rows(raw, uid, series)
    )
    rows.to_csv(run / "mask_transitions.csv", index=False, float_format="%.8g")
    summary = []
    for (uid, k), g in rows.groupby(["uid", "k"]):
        valid = g[g.iou.notna()]
        if len(valid) != 25 or g.area_fraction.isna().any():
            raise ValueError(f"{uid} at k={k} has incomplete masks")
        smallest = valid.loc[valid.iou.idxmin()]
        loss = first_loss(g)
        summary.append(
            dict(
                uid=uid,
                k=k,
                loss_hour=loss,
                disjoint_pairs=int(valid.iou.eq(0).sum()),
                min_iou=smallest.iou,
                min_iou_hour=int(smallest.hour),
                median_iou=valid.iou.median(),
                max_shift_px=valid.shift_px.max(),
                onset_iou=None if loss is None else g.loc[g.hour == loss, "iou"].item(),
            )
        )
    table = pd.DataFrame(summary)
    registered = pd.read_csv(out / "loso/events.csv")
    expected = registered[registered.model == "online"].set_index("uid").observed_h.sort_index()
    actual = table[table.k == NOMINAL].set_index("uid").loss_hour.sort_index()
    pd.testing.assert_series_equal(expected, actual, check_names=False, check_dtype=False)
    table.to_csv(out / "mask_continuity.csv", index=False, float_format="%.8g")
    print(table.pivot(index="uid", columns="k", values="loss_hour").to_string())


if __name__ == "__main__":
    main()
