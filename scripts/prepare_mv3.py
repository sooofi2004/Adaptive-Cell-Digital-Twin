"""Verify MV3 archive and extracted bytes, then cache frame-local measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from download_datasets import A549_MEMBER_PREFIX, md5

from digital_twin.data import spheroids as sp
from digital_twin.mv3_frames import extract_series
from digital_twin.mv3_online import encode

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/processed/mv3_online.json"


def prepare(workers: int = 4) -> None:
    meta = json.loads((ROOT / "data/manifests/checksums.json").read_text())["a549_mv3"]
    archive = ROOT / "data/raw/a549_mv3" / next(iter(meta))
    raw = archive.parent / "MV3_collagen_2.4"
    if md5(archive) != meta[archive.name]["md5"]:
        raise ValueError("archive checksum mismatch")
    folders = [
        raw / name / sid
        for condition, name in sp.CONDITIONS.items()
        for sid in sp.list_spheroids(raw, condition)
    ]
    if len(folders) != 17:
        raise ValueError("incomplete MV3 cohort")
    hashes = {}
    with zipfile.ZipFile(archive) as z:
        for folder in folders:
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in (".tif", ".jpg"):
                    continue
                rel = path.relative_to(raw).as_posix()
                data = path.read_bytes()
                if data != z.read(A549_MEMBER_PREFIX + rel):
                    raise ValueError(f"extracted frame differs from archive: {rel}")
                hashes[rel] = hashlib.sha256(data).hexdigest()
    series, audit = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for uid, qc, rows in pool.map(extract_series, folders):
            print(uid, qc["category"], len(rows), flush=True)
            audit[uid] = qc
            if rows:
                series[uid] = rows
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(encode(dict(archive=meta, sha256=hashes, audit=audit, series=series)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    prepare(p.parse_args().workers)
