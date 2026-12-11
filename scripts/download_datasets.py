"""Fetch public datasets into data/raw/ and record checksums.

Only the MDCK files are fetched automatically. They are taken from a fixed
commit of the original PI-DeepONet repository; nothing is redistributed by this
repository. The other tracks' sources are listed in
data/manifests/dataset_catalog.yaml and need manual review of their terms.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import urllib.request
from pathlib import Path

MDCK_COMMIT = "d89460f5b01c3e5fb100fa35b7b8418e79deedb8"
MDCK_URL = (
    "https://raw.githubusercontent.com/parsa-rahbari-82/PI-DeepONet/"
    f"{MDCK_COMMIT}/Data/U_total_{{k}}.mat"
)

log = logging.getLogger("download")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_mdck(root: Path, manifests: Path) -> None:
    out_dir = root / "mdck"
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = json.loads((manifests / "checksums.json").read_text())["mdck"]
    entries = []
    for k in range(1, 9):
        name = f"U_total_{k}.mat"
        dest = out_dir / name
        url = MDCK_URL.format(k=k)
        if not dest.exists():
            log.info("downloading %s", url)
            urllib.request.urlretrieve(url, dest)
        digest = sha256(dest)
        if digest != expected[name]:
            raise RuntimeError(f"{dest}: checksum {digest} does not match manifest")
        entries.append({"file": str(dest), "url": url, "sha256": digest,
                        "bytes": dest.stat().st_size})
    log_path = manifests / "download_log.json"
    record = json.loads(log_path.read_text()) if log_path.exists() else []
    record.append({"dataset": "mdck", "date": dt.date.today().isoformat(), "files": entries})
    log_path.write_text(json.dumps(record, indent=2) + "\n")
    log.info("MDCK: %d files verified in %s", len(entries), out_dir)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/raw"))
    p.add_argument("--manifests", type=Path, default=Path("data/manifests"))
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fetch_mdck(args.root, args.manifests)


if __name__ == "__main__":
    main()
