# Data provenance

## MDCK (Track A)

- Obtained with `python scripts/download_datasets.py` from
  `raw.githubusercontent.com/parsa-rahbari-82/PI-DeepONet/d89460f5.../Data/`.
- SHA-256 checksums: `checksums.json`; each download appends to `download_log.json`.
- Raw files are stored under `data/raw/mdck/`, never modified, and not committed.
- Preprocessing is done in code at load time (`digital_twin.data.mdck`): C-order
  reshape to (time, y, x), optional block averaging by an integer factor. No
  intensity calibration is applied; the files already contain density values.
- Licence and the upstream Zenodo metadata could not be checked from the
  development environment. Users must check the Zenodo record terms before reuse.

## Other tracks

No files were obtained. `dataset_catalog.yaml` records the reason for each
dataset. Adapters for these tracks will only be written against real files.
