"""Audit 4TU's short TIFF fields for overlap and score eligible distinct records."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from download_datasets import A549_MEMBER_PREFIX

from digital_twin.data.spheroids import CONDITIONS
from digital_twin.mv3_external import thumbnail
from digital_twin.mv3_folds import fit_prior
from digital_twin.mv3_frames import eligibility, read_image, reveal
from digital_twin.mv3_online import OnlineTwin, digest, replay

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/mv3_online/search"
RAW = ROOT / "data/raw/a549_mv3/MV3_collagen_2.4"
SHORT = {4: [1, 2, 3, 4, 5], 8: [1]}


def field_and_time(path):
    match = re.search(r"_s(\d+)t(\d+)$", path.stem)
    if not match:
        raise ValueError(f"unrecognized field name: {path.name}")
    return match[1], int(match[2])


def screen(paths, ids, reference, fields):
    keys = [field_and_time(p) for p in paths]
    if len(set(f for f, t in keys)) != 1 or [t for f, t in keys] != list(range(1, 11)):
        raise ValueError("expected one field with time indices 01 to 10")
    field = keys[0][0]
    corr = np.stack([thumbnail(p) for p in paths]) @ reference.T
    i, j = np.unravel_index(corr.argmax(), corr.shape)
    return dict(
        field=field,
        matching_field=field in fields,
        max_correlation=float(corr[i, j]),
        closest_reference=ids[j],
        near_duplicate_frames=int((corr.max(axis=1) >= 0.99).sum()),
        distinct=field not in fields and corr.max() < 0.99,
    )


def score(data, uid, paths):
    stream = reveal(uid, paths)
    prefix = list(islice(stream, 5))
    qc = eligibility(prefix)
    if not qc.usable_for_twin:
        return qc.category, []
    prior = fit_prior(data, uid, search=True)
    twin = replay(OnlineTwin(uid, prior), prefix, SHORT)
    replay(twin, stream, SHORT)
    bank = {digest(f): f for f in twin.ledger}
    if len(bank) != 6 or len(twin.scores) != 6:
        raise ValueError("incomplete short replay")
    rows = []
    for s in twin.scores:
        f = bank[s["issue_hash"]]
        issue = f["search"]
        rows.append(
            dict(
                uid=uid,
                origin=f["origin"],
                target=f["target"],
                lead=f["horizon"],
                r0=twin.get_state()["r0"],
                actual=s["actual"]["radius"],
                selected=issue["radius"],
                winner=issue["model"],
                profile=issue["candidates"]["profile"],
                decelerating=f["baseline"],
                persistence=issue["candidates"]["persistence"],
                low=issue["band"][0],
                high=issue["band"][1],
                origin_flags="|".join(f["flags"]),
                target_flags="|".join(s["flags"]),
            )
        )
    folder = ROOT / "runs/mv3_search/short"
    folder.mkdir(parents=True, exist_ok=True)
    twin.save_checkpoint(folder / (uid.split("/")[1] + ".json"))
    return qc.category, rows


def main():
    cache = json.loads((ROOT / "data/processed/mv3_online.json").read_text())
    data = cache["series"]
    manifest = json.loads((OUT / "loso_manifest.json").read_text())
    if digest(data) != manifest["targets"]:
        raise ValueError("unexpected training release")
    ids, images, fields = [], [], set()
    for uid, obs in sorted(data.items()):
        arm, sample = uid.split("/")
        folder = RAW / CONDITIONS[arm] / sample
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".tif", ".jpg"))
        for path, row in zip(paths, obs, strict=True):
            if hashlib.sha256(read_image(path).tobytes()).hexdigest() != row["source"]:
                raise ValueError("mismatched training frame")
            ids.append(uid)
            images.append(thumbnail(path))
            if arm == "tgf_beta":
                fields.add(field_and_time(path)[0])
    reference = np.stack(images)
    audit, records = [], []
    folders = sorted((RAW / "MV3_TGFbeta").glob("S*"))
    if len(folders) != 4:
        raise ValueError("expected four short fields")
    with zipfile.ZipFile(RAW.parent / next(iter(cache["archive"]))) as archive:
        for folder in folders:
            paths = sorted(folder.glob("*.tif"))
            for p in paths:
                if p.read_bytes() != archive.read(
                    A549_MEMBER_PREFIX + p.relative_to(RAW).as_posix()
                ):
                    raise ValueError("short TIFF differs from archive")
            entry = screen(paths, ids, reference, fields)
            qc = "overlap"
            if entry["distinct"]:
                qc, rows = score(data, "tgf_beta/short_s" + entry["field"], paths)
                records.extend(rows)
            audit.append(dict(folder=folder.name, **entry, qc=qc))
    pd.DataFrame(audit).to_csv(OUT / "short_fields.csv", index=False, float_format="%.9g")
    df = pd.DataFrame(records)
    df.to_csv(OUT / "short_scores.csv", index=False, float_format="%.9g")
    print(pd.DataFrame(audit).to_string(index=False))
    if not df.empty:
        print(df.to_string(index=False))
        for name in ("selected", "profile", "decelerating", "persistence"):
            print(name, np.sqrt(np.mean(((df[name] - df.actual) / df.r0) ** 2)))


if __name__ == "__main__":
    main()
