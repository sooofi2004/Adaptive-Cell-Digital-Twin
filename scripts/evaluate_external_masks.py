"""Measure frozen Track B masks on the independent FaDu H1 test split, S-BIAD1637."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

from digital_twin.data.fadu import FRACTIONS, dark_core, dark_cores, largest_filled
from digital_twin.data.spheroids import occupied_mask
from digital_twin.mv3_frames import OFFSETS, SETTINGS

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/S-BIAD1637-test.csv"
RAW = ROOT / "data/raw/S-BIAD1637/data/test"
REPORT = ROOT / "reports/experiments/external_masks"
BASE = "https://www.ebi.ac.uk/biostudies/files/S-BIAD1637/data/"
TRANSFER = ROOT / "data/manifests/S-BIAD1637-transfer.csv"
FIELDS = ("dice", "iou", "error_px", "absolute_px", "absolute_pct")


def manifest(path=MANIFEST):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["name"] for r in rows] != [f"{i}_t.png" for i in range(1, 105)]:
        raise ValueError("Expected the complete ordered H1 test split")
    return rows


def read_png(folder, row, kind, download=False):
    name = row["name"]
    path = folder / kind / name
    size = int(row[kind + "_bytes"])
    division = "traing_validation" if "split" in row else "test"
    missing = not path.exists()
    if missing and download:
        for attempt in range(4):
            try:
                with urlopen(f"{BASE}{division}/{kind}/{name}", timeout=60) as response:
                    data = response.read(size + 1)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    else:
        data = path.read_bytes()
    if len(data) != size or hashlib.sha256(data).hexdigest() != row[kind + "_sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {path}")
    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        if im.mode != "L":
            raise ValueError(f"Expected grayscale PNG at {path}")
        pixels = np.array(im)
    if missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return pixels


def otsu(gray):
    """Fixed dark-object baseline, first maximum between-class variance."""
    counts = np.bincount(gray.ravel(), minlength=256).astype(float)
    n = counts.cumsum()
    valid = (n > 0) & (n < gray.size)
    if not valid.any():
        return np.zeros_like(gray, dtype=bool)
    total = (np.arange(256) * counts).cumsum()
    score = np.zeros(256)
    score[valid] = (total[-1] * n[valid] - gray.size * total[valid]) ** 2 / (
        n[valid] * (gray.size - n[valid])
    )
    return largest_filled(gray <= score.argmax())


def metrics(pred, ref):
    if pred.shape != ref.shape or pred.ndim != 2 or pred.dtype != bool:
        raise ValueError("Expected aligned 2D prediction and reference")
    if not np.all((ref == 0) | (ref == 1)) or not ref.any():
        raise ValueError("Expected nonempty binary H1 mask")
    a, b = int(pred.sum()), int(ref.sum())
    overlap = int(np.count_nonzero(pred & ref))
    radius, target = np.sqrt(a / np.pi), np.sqrt(b / np.pi)
    error = radius - target
    return dict(
        predicted_px=radius,
        reference_px=target,
        dice=2 * overlap / (a + b),
        iou=overlap / (a + b - overlap),
        error_px=error,
        absolute_px=abs(error),
        absolute_pct=100 * abs(error) / target,
    )


def evaluate(folder=RAW, download=False):
    if SETTINGS["window"] != 7 or SETTINGS["k"] != 3 or OFFSETS != (-0.5, 0.0, 0.5):
        raise ValueError("The measurement protocol has changed")
    scores = []
    for row in manifest():
        gray = read_png(folder, row, "images", download)
        ref = read_png(folder, row, "labels", download)
        for offset in OFFSETS:
            k = SETTINGS["k"] + offset
            pred = occupied_mask(gray, SETTINGS["window"], k)
            scores.append(dict(name=row["name"], method=f"k={k}", **metrics(pred, ref)))
        scores.append(dict(name=row["name"], method="otsu", **metrics(otsu(gray), ref)))
    return scores


def transfer_manifest(path=TRANSFER):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["split"] for r in rows] != ["training"] * 32 + ["validation"] * 108:
        raise ValueError("Expected 32 training and 108 validation pairs")
    for row in rows:
        suffix = ".png" if row["split"] == "training" else "_t.png"
        if not row["name"].endswith(suffix) or not row["name"].removesuffix(suffix).isdigit():
            raise ValueError("Invalid archive filename")
    if len({r["images_sha256"] for r in manifest() + rows}) != 244:
        raise ValueError("Repeated image across audit splits")
    return rows[:32], rows[32:]


def fit_cutoff(training, folder, download):
    curves = []
    for row in training:
        if row["split"] != "training":
            raise ValueError("Only training images may enter calibration")
        gray = read_png(folder, row, "images", download)
        ref = read_png(folder, row, "labels", download)
        curves.append([metrics(m, ref)["dice"] for m in dark_cores(gray, FRACTIONS)])
    average = np.mean(curves, axis=0)
    return dict(
        fraction=FRACTIONS[np.argmax(average)],
        training_dice=dict(zip(FRACTIONS, average, strict=True)),
    )


def transfer(folder, download):
    train, validation = transfer_manifest()
    fit = fit_cutoff(train, folder, download)
    scores = []
    for row in validation:
        gray = read_png(folder, row, "images", download)
        ref = read_png(folder, row, "labels", download)
        for method, pred in (
            ("k=3.0", occupied_mask(gray, window=7, k=3)),
            ("otsu", otsu(gray)),
            ("dark core", dark_core(gray, fit["fraction"])),
        ):
            scores.append(dict(name=row["name"], method=method, **metrics(pred, ref)))
    return scores, fit


def summarize(scores):
    summary = {}
    for method in sorted({s["method"] for s in scores}):
        rows = [s for s in scores if s["method"] == method]
        result = dict(
            images=len(rows),
            empty=sum(int(r["predicted_px"] == 0) for r in rows),
            iou_below_half=sum(r["iou"] < 0.5 for r in rows),
        )
        for field in FIELDS:
            values = [r[field] for r in rows]
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            result[field] = dict(mean=np.mean(values), q1=q1, median=median, q3=q3)
        summary[method] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing PNGs from EBI")
    parser.add_argument("--root", type=Path, help="Directory with images/ and labels/")
    parser.add_argument("--transfer", action="store_true", help="Run the separate FaDu calibration")
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.transfer:
        scores, fit = transfer(args.root or RAW.parent / "traing_validation", args.download)
        args.out = args.out / "transfer"
        result = dict(fit=fit, validation=summarize(scores))
    else:
        scores = evaluate(args.root or RAW, args.download)
        result = summarize(scores)
    summary = json.dumps(result, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]), lineterminator="\n")
        writer.writeheader()
        for row in scores:
            writer.writerow(
                {
                    k: round(v, 8) if k.endswith(("_px", "_pct")) or k in FIELDS else v
                    for k, v in row.items()
                }
            )
    (args.out / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
