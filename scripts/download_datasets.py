"""Fetch public datasets into data/raw/ and record checksums.

  mdck              processed density files (original PI-DeepONet repo, fixed commit)
  a549_mv3          4TU spheroid archive (0.85 GB, MD5-checked); the MV3 2.4 mg/mL
                    collagen time-lapse is extracted, the archive is kept in
                    data/raw/a549_mv3/
  interstitial_flow one condition read from the 14.5 GB 4TU archive with HTTP range
                    requests (the full archive is mostly COMSOL files)
  predict_gbm       the first patients of the 19.5 GB PREDICT-GBM archive, read as a
                    stream and stopped early (MIT licence, Hugging Face)

Large third-party raw archives are fetched on demand. Small processed reference
tables are vendored only with provenance notes; see data/manifests/ for source
and licensing information.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import logging
import os
import urllib.request
import zipfile
from pathlib import Path

MDCK_COMMIT = "d89460f5b01c3e5fb100fa35b7b8418e79deedb8"
MDCK_URL = (
    "https://raw.githubusercontent.com/parsa-rahbari-82/PI-DeepONet/"
    f"{MDCK_COMMIT}/Data/U_total_{{k}}.mat"
)

A549_URL = ("https://data.4tu.nl/file/3af75b5a-db30-419c-97ab-a5f632812a6c/"
            "1e6c8a9a-f121-429d-b58e-d8cc893610c8")
A549_MEMBER_PREFIX = ("Rahman_Anouk_ECM_spheroids_2024/Spheroid_data/"
                      "MV3 spheroids_data_analysis/2.4 mgmL collagen/")
FLOW_URL = ("https://data.4tu.nl/file/971b58bd-3da6-42fc-bc6f-6b5cc978db31/"
            "e67b8dbf-ba90-4039-9aab-8ad159d83036")
FLOW_PREFIX = "Files for LOC - with data/Figure 2_CAGA_GFP/30 mbar TGF-b 10 ngmL/Experiment 1/"
GBM_URL = "https://huggingface.co/datasets/LZimmer/PREDICT-GBM/resolve/main/predict_gbm.tar.gz"

log = logging.getLogger("download")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(z: zipfile.ZipFile, prefix: str, dest: Path, suffixes: tuple[str, ...]) -> int:
    """Extract members under prefix with the given suffixes, refusing unsafe paths."""
    n = 0
    for info in z.infolist():
        if info.is_dir() or not info.filename.startswith(prefix):
            continue
        if not info.filename.lower().endswith(suffixes):
            continue
        rel = os.path.normpath(info.filename[len(prefix):])
        if rel.startswith("..") or os.path.isabs(rel):
            raise ValueError(f"unsafe member name {info.filename!r}")
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as src, out.open("wb") as f:
            f.write(src.read())
        n += 1
    return n


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        rng = f"bytes={self.pos}-{self.pos + n - 1}"
        req = urllib.request.Request(self.url, headers={"Range": rng})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_a549_mv3(root: Path, manifests: Path) -> None:
    out_dir = root / "a549_mv3"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "Rahman_Anouk_ECM_spheroids_2024.zip"
    expected = json.loads((manifests / "checksums.json").read_text())["a549_mv3"][name]
    archive = out_dir / name
    if not archive.exists():
        log.info("downloading %s (%.2f GB)", A549_URL, expected["bytes"] / 1e9)
        urllib.request.urlretrieve(A549_URL, archive)
    if md5(archive) != expected["md5"]:
        raise RuntimeError(f"{archive}: MD5 does not match manifest")
    n = safe_extract(zipfile.ZipFile(archive), A549_MEMBER_PREFIX, out_dir / "MV3_collagen_2.4",
                     (".tif", ".jpg", ".mat"))
    log.info("a549_mv3: archive verified, %d MV3 files extracted", n)
    _log(manifests, "a549_mv3", [{"file": str(archive), "url": A549_URL, "md5": expected["md5"],
                                  "bytes": expected["bytes"], "extracted": n}])


def fetch_flow_subset(root: Path, manifests: Path) -> None:
    out_dir = root / "interstitial_flow"
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(FLOW_URL), buffer_size=1 << 20))
    n = safe_extract(z, FLOW_PREFIX, out_dir / "30mbar_TGFb10_exp1", (".tif", ".xlsx"))
    log.info("interstitial_flow: %d files of one condition extracted by range requests", n)
    _log(manifests, "interstitial_flow", [{"url": FLOW_URL, "member_prefix": FLOW_PREFIX,
                                           "extracted": n}])


def fetch_gbm_subset(root: Path, manifests: Path, n_patients: int = 2) -> None:
    """Stream the archive and extract the first n patient folders, then stop."""
    import tarfile

    out_dir = root / "predict_gbm"
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: list[str] = []
    names = []
    with urllib.request.urlopen(GBM_URL, timeout=300) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tar:
            for member in tar:
                parts = Path(member.name).parts
                if len(parts) < 2:
                    continue
                patient = "/".join(parts[:2]) if parts[0] != "." else "/".join(parts[1:3])
                if patient not in seen:
                    if len(seen) == n_patients:
                        break
                    seen.append(patient)
                tar.extract(member, out_dir, filter="data")
                names.append(member.name)
    log.info("predict_gbm: %d members of %d patient folders extracted", len(names), len(seen))
    _log(manifests, "predict_gbm", [{"url": GBM_URL, "patients": seen, "members": len(names)}])


def _log(manifests: Path, dataset: str, files: list[dict]) -> None:
    log_path = manifests / "download_log.json"
    record = json.loads(log_path.read_text()) if log_path.exists() else []
    record.append({"dataset": dataset, "date": dt.date.today().isoformat(), "files": files})
    log_path.write_text(json.dumps(record, indent=2) + "\n")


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
    _log(manifests, "mdck", entries)
    log.info("MDCK: %d files verified in %s", len(entries), out_dir)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/raw"))
    p.add_argument("--manifests", type=Path, default=Path("data/manifests"))
    p.add_argument("datasets", nargs="*", default=["mdck"],
                   choices=["mdck", "a549_mv3", "interstitial_flow", "predict_gbm"])
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fetchers = {"mdck": fetch_mdck, "a549_mv3": fetch_a549_mv3,
                "interstitial_flow": fetch_flow_subset, "predict_gbm": fetch_gbm_subset}
    for name in args.datasets:
        fetchers[name](args.root, args.manifests)


if __name__ == "__main__":
    main()
