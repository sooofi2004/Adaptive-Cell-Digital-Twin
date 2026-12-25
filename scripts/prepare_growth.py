"""Rebuild compact growth traces from S-BIAD2312 and verified MV3 measurements."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from digital_twin.data.plate21 import masks as segment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/external/growth"
RAW = ROOT / "data/raw/plate21"
DAYS = (0, 3, 5, 7, 10, 12, 14, 17)
BASES = (
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/312/S-BIAD2312/Files/",
    "https://www.ebi.ac.uk/biostudies/files/S-BIAD2312/",
)
CSV_HASH = "25df29dbb91a9a0705ca57634f28d37e63901ed7b0107a7a392ed81d278ed48d"


def obtain(name, expected, download):
    path = RAW / name
    if path.exists():
        data = path.read_bytes()
    elif download:
        for i in range(6):
            try:
                with urlopen(BASES[i % 2] + name, timeout=90) as r:
                    data = r.read()
                if not expected or hashlib.sha256(data).hexdigest() == expected:
                    break
            except OSError:
                if i == 5:
                    raise
            time.sleep(2**i)
    else:
        raise FileNotFoundError(path)
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"archive file changed: {name}")
    if not path.exists():
        path.write_bytes(data)
    return data


def outline(gray):
    pairs = list(segment(gray, (0.35, 0.40, 0.45)))
    masks = [p[1] for p in pairs]
    m = masks[1]
    if not m.any():
        raise ValueError("no resolved object")
    y, x = ndi.center_of_mass(m)
    yy, xx = np.nonzero(m)
    height, width = np.ptp(yy) + 1, np.ptp(xx) + 1
    return dict(
        radius_px=np.sqrt(m.sum() / np.pi),
        area_px2=m.sum(),
        original_px=np.sqrt(pairs[1][0].sum() / np.pi),
        original_low_px=np.sqrt(pairs[0][0].sum() / np.pi),
        original_high_px=np.sqrt(pairs[2][0].sum() / np.pi),
        border_replaced=not np.array_equal(pairs[1][0], m),
        low_px=np.sqrt(masks[0].sum() / np.pi),
        high_px=np.sqrt(masks[2].sum() / np.pi),
        border=bool(m[[0, -1]].any() or m[:, [0, -1]].any()),
        x_px=x,
        y_px=y,
        fill=m.sum() / (height * width),
        aspect=width / height,
    )


def plate(download):
    RAW.mkdir(parents=True, exist_ok=True)
    metadata = obtain("Long_Range.csv", CSV_HASH, download)
    d = pd.read_csv(
        io.BytesIO(metadata),
        usecols=[
            "plate",
            "well",
            "time",
            "dose (Gy)",
            "CEM43",
            *[f"original_firstorder_Energy_day{t}" for t in DAYS],
        ],
    )
    d = d.loc[(d.plate == 21) & (d.time == 0) & (d["dose (Gy)"] == 0) & (d.CEM43 == 0)]
    if not d.well.is_unique or len(d) != 60:
        raise ValueError("unexpected control cohort")
    energy = d.set_index("well")
    output = OUT / "plate21.csv"
    pinned = pd.read_csv(output).set_index("file").sha256.to_dict() if output.exists() else {}
    names = [(w, t) for w in sorted(d.well) for t in DAYS]

    def measure(pair):
        w, t = pair
        match = re.fullmatch(r"ID_20190617_SM_ID_20190617_(FaDu|SAS)_plate21_(\d\d)([B-G])", w)
        if match is None:
            raise ValueError(f"unrecognised well: {w}")
        line, col, row = match.groups()
        name = f"{w}_{t}.png"
        data = obtain(name, pinned.get(name), download)
        with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
            if im.mode != "L" or im.size != (1300, 1030):
                raise ValueError(name)
            image = np.asarray(im)
        # Match the raw image to the published well and time. Never a feature.
        if (image.astype(np.int64) ** 2).sum() != energy.loc[
            w, f"original_firstorder_Energy_day{t}"
        ]:
            raise ValueError(f"whole-frame energy mismatch: {name}")
        return dict(
            uid=f"{line}/{col}{row}",
            group=line,
            block=int(col),
            time=t,
            **outline(image),
            file=name,
            sha256=hashlib.sha256(data).hexdigest(),
            pixels_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
        )

    with ThreadPoolExecutor(4 if download else 1) as pool:
        frame = pd.DataFrame(pool.map(measure, names))
    if not frame.pixels_sha256.is_unique:
        raise ValueError("duplicated decoded frames, audit identifiers")
    frame.to_csv(output, index=False, float_format="%.10f")


def mv3():
    from digital_twin.mv3_frames import eligibility
    from digital_twin.mv3_online import digest

    cache = json.loads((ROOT / "data/processed/mv3_online.json").read_text())
    registered = json.loads(
        (ROOT / "reports/experiments/mv3_online/loso/manifest.json").read_text()
    )
    if digest(cache["sha256"]) != registered["frames_sha256"]:
        raise ValueError("unexpected MV3 images")
    rows = []
    for uid, series in sorted(cache["series"].items()):
        if not eligibility(series[:5]).usable_for_twin:
            raise ValueError("ineligible MV3 series")
        for o in series:
            rows.append(
                dict(
                    uid=uid,
                    group=uid.split("/")[0],
                    block=uid,
                    time=int(o["t"]),
                    radius_px=o["values"]["radius"],
                    flags="|".join(o["flags"]),
                    pixels_sha256=o["source"],
                )
            )
    d = pd.DataFrame(rows)
    if len(d) != 390 or not d.pixels_sha256.is_unique:
        raise ValueError("incomplete or duplicated MV3 images")
    d.to_csv(OUT / "mv3.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("plate21", "mv3"))
    parser.add_argument("--download", action="store_true", help="Fetch missing plate files")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.study == "plate21":
        plate(args.download)
    else:
        mv3()
