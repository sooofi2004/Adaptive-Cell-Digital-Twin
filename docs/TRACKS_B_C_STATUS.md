# Tracks B and C: status and entry conditions

Neither track has been implemented. No adapter, observation model or PDE
module exists for them in this repository, and no result is claimed. This
file records why, and what has to be true before work starts, so that the
specification's rules are not bent to fill the gap.

## Why nothing was built

All four data hosts (data.4tu.nl, nature.com, huggingface.co, zenodo.org)
were refused by the network policy of the development environment on
2026-12-11. The specification forbids building density fields or observation
models from assumed formats ("do not fabricate density from intensity without
a defensible calibration/observation model"), and the shared engine already
accepts any track that supplies the pieces below. Writing adapters against
guessed file layouts would produce untested code presented as a track.

## What a new track must supply

The engine (`digital_twin.twin.DigitalTwin`) needs, per track:

1. A loader returning fields on a fixed grid with physical coordinates and
   time stamps, plus the experiment's conditions (cell line, matrix, treatment).
2. An observation operator: which measured quantity (projected area, radius,
   front position, reporter intensity, MRI label) relates to the latent state,
   and its noise model. The current `_observe` maps state to pixel densities and
   is only valid for Track A.
3. A propagator `(fields, log_params, n_frames) -> fields` for the track's own
   PDE (e.g. condition-dependent reaction–diffusion for A549/MV3).
4. Priors for that track's parameters, never copied from MDCK.

## Checks to run first on each dataset

- **A549/MV3 (B1):** whether the microscopy supports a density field or only
  projected area/radius/invasion-front measurements; acquisition interval
  and duration per cell line; replicates per condition.
- **Interstitial flow (B2):** whether velocity fields are measured or come from
  COMSOL simulation; reporter channel calibration. Reporter intensity needs its
  own observation model and is not cell density.
- **Tumour–stroma (B3):** whether spheroid IDs are matched across 24/48/96 h.
  If not, the data are cross-sectional and must not be used for sequential
  forecasting.
- **PREDICT-GBM (C):** cohort counts with ≥ 2 pre-treatment scans, modalities,
  official split. Segmentations are not cell density; surgery and therapy
  must be modelled or excluded.

## To unblock

Allow the hosts above in the environment's network settings, then run
`scripts/download_datasets.py` extended with the new sources, and record
licence, size and checksums in `data/manifests/`.
