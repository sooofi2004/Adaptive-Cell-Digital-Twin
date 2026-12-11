# Data provenance

## MDCK (Track A)

- Obtained with `python scripts/download_datasets.py` from
  `raw.githubusercontent.com/parsa-rahbari-82/PI-DeepONet/d89460f5.../Data/`.
- SHA-256 checksums: `checksums.json`; each download appends to `download_log.json`.
- Raw files are stored under `data/raw/mdck/`, never modified, and not committed.
- Preprocessing is done in code at load time (`digital_twin.data.mdck`): C-order
  reshape to (time, y, x), optional block averaging by an integer factor. No
  intensity calibration is applied; the files already contain density values.
- Licence CC BY 4.0 (Zenodo record). Frames verified identical to the
  official `csv_data.zip` (transposed), units confirmed from the dataset paper.

## MV3/A549 spheroids (Track B)

- `python scripts/download_datasets.py a549_mv3`: 4TU archive, MD5-checked,
  kept in `data/raw/a549_mv3/`; the MV3 2.4 mg/mL collagen folder (TIFF, JPEG
  and `onset_time.mat`) is extracted to `data/raw/a549_mv3/MV3_collagen_2.4/`.
- Processing in code (`digital_twin.data.spheroids`): grey conversion,
  texture segmentation, effective radius; results in
  `reports/experiments/spheroid_radius_px.csv` with QC flags.

## Interstitial flow (Track B)

- `python scripts/download_datasets.py interstitial_flow`: one condition
  (30 mbar, TGF-β 10 ng/mL, experiment 1) read from the 14.5 GB archive by
  HTTP range requests into `data/raw/interstitial_flow/`. Not modelled.

## Tumour–stroma and PREDICT-GBM

Metadata only; see `dataset_catalog.yaml`.
