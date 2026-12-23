"""Validate a timestamped image manifest before comparing with the fixed 4TU bank."""

from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .data.spheroids import CONDITIONS
from .mv3_frames import read_image, reveal


def thumbnail(path):
    """Mean-center and normalize for Pearson correlation across thumbnail pixels."""
    a = np.asarray(
        Image.fromarray(read_image(path)).resize((64, 64), Image.Resampling.BICUBIC), dtype=float
    ).ravel()
    a -= a.mean()
    length = np.linalg.norm(a)
    if not length:
        raise ValueError("constant thumbnail")
    return a / length


def image_paths(manifest: Path):
    """Use supplied elapsed hours, never infer them from directory order."""
    base = manifest.resolve().parent
    samples = defaultdict(dict)
    studies = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["study", "uid", "hour", "image"]:
            raise ValueError("expected study,uid,hour,image columns")
        for row in reader:
            if None in row or not all(row.values()):
                raise ValueError("incomplete or malformed manifest row")
            study, uid, hour, image = (v.strip() for v in row.values())
            if not study or "3af75b5a-db30-419c-97ab-a5f632812a6c" in study.lower():
                raise ValueError("supply a distinct study reference")
            studies.add(study)
            if (
                not re.fullmatch(r"[a-z_]+/[A-Za-z0-9_-]+", uid)
                or uid.split("/")[0] not in CONDITIONS
            ):
                raise ValueError("unknown sample or condition")
            t = int(hour)
            path = (base / image).resolve()
            if Path(image).is_absolute() or not path.is_relative_to(base) or not path.is_file():
                raise ValueError("image must be inside the manifest folder")
            if t in samples[uid]:
                raise ValueError("duplicate hour")
            samples[uid][t] = path
    if len(studies) != 1 or any(sorted(s) != list(range(26)) for s in samples.values()):
        raise ValueError("expected one study and complete hours 0 through 25")
    return studies.pop(), {uid: [s[t] for t in range(26)] for uid, s in sorted(samples.items())}


def prepare_external(manifest: Path, raw: Path, cache: dict):
    study, samples = image_paths(manifest)
    if set(samples).intersection(cache["audit"]):
        raise ValueError("overlapping IDs")
    # Include excluded specimens and the short TIFF series in the overlap screen.
    known = []
    for rel, expected in sorted(cache["sha256"].items()):
        path = raw / rel
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("4TU reference image changed")
        known.append(thumbnail(path))
    short = sorted((raw / "MV3_TGFbeta").glob("S*/*.tif"))
    if "archive" in cache and len(short) != 40:
        raise ValueError("the 4TU short-field reference is incomplete")
    known.extend(thumbnail(path) for path in short)
    references = [np.stack(known)]
    correlations = {}
    for uid, paths in samples.items():
        images = np.stack([thumbnail(path) for path in paths])
        best = max(float(np.max(images @ ref.T)) for ref in references)
        if best >= 0.99:
            raise ValueError(f"{uid} has a possible duplicate across specimens (r={best:.5f})")
        correlations[uid] = best
        references.append(images)
    return dict(
        study=study,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        maximum_reference_correlation=correlations,
        series={uid: list(reveal(uid, paths)) for uid, paths in samples.items()},
    )
