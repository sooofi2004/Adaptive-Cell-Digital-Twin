"""Sensitivity check on the H1 test masks of S-BIAD1637, separate from plate 21."""

from __future__ import annotations

import argparse

import pandas as pd
from evaluate_external_masks import RAW, manifest, metrics, read_png
from evaluate_growth import write

from digital_twin.data.plate21 import masks


def main(download):
    results = []
    for row in manifest():
        gray = read_png(RAW, row, "images", download)
        ref = read_png(RAW, row, "labels", download) > 0
        original, pred = next(masks(gray))
        results.append(
            dict(
                file=row["name"], original_dice=metrics(original, ref)["dice"], **metrics(pred, ref)
            )
        )
    df = pd.DataFrame(results)
    write(df, "mask_audit")
    print(df.describe().round(3))
    print("IoU below 0.5:", (df.iou < 0.5).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true")
    main(p.parse_args().download)
