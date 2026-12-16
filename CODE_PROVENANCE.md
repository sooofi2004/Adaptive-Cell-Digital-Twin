# Code provenance

Status: 2026-12-13 (Phase 7). Earlier statements of provenance keep their dates in the
historical reports (`reports/audit/AUDIT.md`, `README.md` history).

## Original PI-DeepONet repository

| Item | Value |
|---|---|
| Repository | https://github.com/parsa-rahbari-82/PI-DeepONet |
| Commit inspected in Phase 7 | `d89460f5b01c3e5fb100fa35b7b8418e79deedb8` (2024-12-15; the same commit the Phase 0 audit used, and still the tip on 2026-12-13) |
| Contents | `PI_DeepONet_DR.ipynb` (13 cells), `Data/U_total_1..8.mat`, `MeshData/`, `README.md`, `requirements.txt` |
| Licence file | none. The repository declares no licence. No licence is assigned or implied here |
| Reuse permission | the repository owner has granted the owner of this project permission to copy, reuse, modify and adapt code from it for this research project (communicated privately; the message is not reproduced) |

The permission concerns reuse rights. It does not make the code mathematically valid, and
it does not cover third-party code that the notebook may itself contain.

### What was taken from it, by phase

| Phase | Reuse |
|---|---|
| 0–6 (before the permission) | none. The notebook was run read-only for the audit (`reports/audit/AUDIT.md`, `original_reproduction_log.txt`). Every component of this repository was implemented independently, from equations and the audit's findings |
| 7 | none. See below |

### Phase 7 review of reusable components

| Notebook component (cell) | Decision | Reason |
|---|---|---|
| `MLP` init/apply (1) | not reused | Generic Glorot-initialised MLP. `models/deeponet.py` already has an equivalent with the activations and layer layout the operator uses. Copying it would duplicate code |
| `PI_DeepONet` class: `operator_net`, `residual_net`, losses, training step (2) | not reused | The branch receives the target value. The PDE residual is regressed onto the density, log-parameters enter without exponentiation, and dimensional coefficients are mixed with min–max-normalised coordinates (audit findings 2–6). Reusing it would reintroduce those errors |
| `get_dataset` (5) | not reused | Ignores its argument (audit finding 1); `digital_twin.data.mdck` replaces it |
| `preprocess_data`, `split_and_preprocess_dataset`, sampling helpers (6–7) | not reused | They build the target-as-input training pairs (finding 2) and a pixel-level random split, which the protocol forbids |
| `DataGenerator` (9) | not reused | A plain mini-batch iterator; the current training loop samples batches itself |
| `Data/U_total_1..8.mat` | not used from there | Byte-identical (SHA-256) to the Zenodo release listed in `data/manifests/checksums.json`; the project downloads them from Zenodo |

Phase 7 changes no operator code (`reports/PHASE7_ADAPTIVE_TWIN.md`, Stage D).

## Developed in this repository

Everything under `src/digital_twin/`, `scripts/`, `tests/`, `app/` and `configs/`. Phase 7
added:

- `src/digital_twin/limited_obs.py`;
- `scripts/phase7_limited_obs.py` and `scripts/phase7_summary.py`;
- `tests/test_limited_obs.py`;
- `configs/phase7_limited_obs.yaml`.

Phase 10 added `src/digital_twin/param_estimation.py`, `scripts/phase10_*.py`,
`tests/test_numerics_fkpp.py`, `tests/test_param_estimation.py` and
`configs/phase10_parameter_estimation.yaml`, and changed `stable_substeps` in
`src/digital_twin/physics/fisher_kpp.py` and the index guards in `limited_obs.py` and
`twin.py`.

No file in the repository contains code copied from the original repository.

## Third-party dependencies

Licences as declared in the installed package metadata (versions used in Phases 1–7).

| Package | Version | Licence | Role |
|---|---|---|---|
| jax, jaxlib | 0.12.1 | Apache-2.0 | simulation, operator training |
| optax | 0.2.9 | Apache-2.0 | optimiser |
| numpy | 2.5.3 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | arrays |
| scipy | 1.18.1 | BSD-3-Clause | least squares, I/O |
| pandas | 3.0.5 | BSD-3-Clause | tables |
| matplotlib | 3.11.2 | Matplotlib licence (PSF-based) | figures |
| pillow | 13.0.0 | MIT-CMU | images |
| PyYAML | 6.0.3 | MIT | configuration |
| openpyxl | 3.1.5 | MIT | spreadsheet input (Track B) |
| streamlit (optional `app`) | 1.68.0 | Apache-2.0 | replay monitor |
| nibabel (optional `gbm`) | 5.5.0 | MIT | NIfTI input (Track C) |
| pytest, ruff (optional `dev`) | 9.1.1, 0.17.7 | MIT | tests, lint |

No third-party source code is vendored in the repository. Dataset licences are listed in
`README.md` and `data/manifests/`.
