# Reproducibility record (Track A, protocol v2 and later)

One row per experiment that produced a reported result since protocol v2 (Phase 1 of the
second specification). Historical (pre-v2) runs are listed in section 7 of
`reports/RESEARCH_REPORT.md`; Tracks B and C in the same section.

## Common to every row

| Item | Value |
|---|---|
| Data | MDCK `U_total_1.mat` … `U_total_8.mat` (Zenodo 10.5281/zenodo.8377953), SHA-256 in `data/manifests/checksums.json`, provenance in `data/manifests/data_provenance.md`. Downloaded by `python scripts/download_datasets.py mdck`; never committed |
| Preprocessing | `digital_twin.data.mdck`: 3 × 3 block averages to 50 × 50, cell-centred grid, dx = 87.6 µm, Δt = 20 min, 77 frames per experiment |
| Model configuration | `configs/mdck.yaml` |
| Evaluation protocol | `configs/track_a_protocol.yaml`: leave one experiment out, origins 6, 12, 24, 36, 48, primary metric = mean over origins of mean RMSE over horizons, experiments weighted equally |
| Hardware | 2-core Intel Xeon at 2.1 GHz, 7 GB RAM, no GPU |
| Software | Python 3.13.18; JAX 0.12.1, optax 0.2.9, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5 |
| Environment | `PYTHONPATH=src` (or `pip install -e .`); forecasts and residual blocks are cached under `--cache-dir` (here `~/.cache/adt_phase2`), which changes run time, not results |

Run times are wall-clock on that machine, often with another job sharing the two cores.

## Experiments

| Phase | Experiment | Code commit | Configuration | Seeds | Command | Run time | Output |
|---|---|---|---|---|---|---:|---|
| 1 | nested discrepancy selection | `83bee7b` | protocol v2 | sampling 0 | `python scripts/evaluate_discrepancy.py` | 297 s | `reports/experiments/v2/discrepancy_nested.json` |
| 1 | twin, 8 folds | `32acb5b` | `mdck.yaml` | ensemble 0 | `python scripts/run_digital_twin.py --out reports/experiments/v2/twin_fd_loo.json` | 207 s | `v2/twin_fd_loo.json` |
| 1 | experiment-level conformal calibration | `32acb5b` | protocol v2 | — | `python scripts/conformal_calibration.py` | 122 s | `v2/conformal_twin.json` |
| 1 | PI-DeepONet, test experiments 2 and 7 | `32acb5b` | `mdck.yaml` | 0 | `python scripts/train_operator.py --tag fold_2_7_v2` | 722 s | training record, checkpoint (untracked) |
| 2 | all Track A baselines, 8 folds | `6e03165` | protocol v2 | ensemble 0–2 | `python scripts/evaluate_track_a.py --part loo --cache-dir $C` | 663 s | `reports/experiments/phase2/loo/` |
| 2 | data-only DeepONet | `6e03165` | `mdck.yaml`, `--w-pde 0` | 0 | `python scripts/train_operator.py --w-pde 0 --tag fold_2_7_nopde_v2` | 683 s | training record |
| 2 | operator block | `6e03165` | protocol v2 | 0 | `python scripts/evaluate_track_a.py --part operator --cache-dir $C` | 166 s | `phase2/operator/` |
| 2 | twin + nested correction | `6e03165` | protocol v2 | ensemble 0, sampling 0 | `python scripts/evaluate_track_a.py --part loo --twin-corrected --cache-dir $C` | 2 219 s | `phase2/loo/` |
| 3 | filter diagnostics, real and synthetic | run commit not recorded; output committed in `bafcacc` (script from `dc916d3`) | `mdck.yaml` | 0 | `python scripts/twin_diagnostics.py` | ~4 s per experiment | `phase3/twin_diagnostics.json` |
| 3 | identifiability | run commit not recorded; script from `bafcacc`, output committed in `ede5bb7` | `mdck.yaml` | 3 synthetic replicates | `python scripts/identifiability_analysis.py` | ~52 s per experiment | `phase3/identifiability.json` |
| 3 | nested twin-settings search | `bce51d3` (folds 1–2), `1ab5f54` (3–8) | `configs/phase3_twin_search.yaml` | inner 0; outer 0–2 | `python scripts/twin_nested_search.py` | 2 976 s + 11 347 s | `phase3/twin_search/` |
| 3 | improved twin + nested correction | `0aec1ff` | protocol v2 + selected settings | ensemble 0; sampling 0–4 cached | `python scripts/phase3_twin_corrected.py --cache-dir $C` | 1 107 s | `phase3/twin_corrected/` |
| 3 | comparison tables, figures | `3e6975a` | — | — | `python scripts/phase3_compare.py && python scripts/phase3_figures.py` | < 10 s | `phase3/comparison.md`, `reports/figures/phase3_*.png` |
| 4 | offline correction, 5 seeds | `0bbdac7` (= `616af4e` after rebase) | `configs/phase4_discrepancy.yaml` | sampling 0–4 | `python scripts/discrepancy_robustness.py --part seeds --forecaster offline --cache-dir $C` | 1 488 s | `phase4/offline_seeds/` |
| 4 | feature subsets | `0bbdac7` | same | sampling 0 | `… --part features --cache-dir $C` | 600 s | `phase4/offline_features/` |
| 4 | horizon extrapolation | `0bbdac7` | same | sampling 0 | `… --part extrapolation --cache-dir $C` | 28 s | `phase4/offline_extrapolation.csv` |
| 4 | twin-forecaster correction, 5 seeds | `3ec3430` (= `0fde9c7` after rebase) | same | ensemble 0; sampling 0–4 | `… --part seeds --forecaster twin --cache-dir $C` | 740 s | `phase4/twin_seeds/` |
| 4 | residual structure, conditioning | `a9972a1` | same | sampling 0 | `… --part structure --cache-dir $C` | 214 s | `phase4/residual_structure.csv`, `design_conditioning.json` |
| 5 | 10 operator trainings | `ec4ff9d` (= `0d21020`, then `fc2e3cd` after rebases) | `configs/phase5_operator.yaml` | 0–2 per variant | listed in `reports/PHASE5_OPERATOR_VALIDATION.md` §7 | 1 015–1 187 s each | training records `reports/experiments/operator_training_fold_2_7_*.json` |
| 5 | operator validation | `fc2e3cd` (byte-identical to the run at `ec4ff9d`) | same | noise rng = training seed | `python scripts/operator_validation.py` | 37–52 s | `phase5/operator_validation.json` |
| 7 | baseline reproduction (offline, offline + correction) | `3671360` | protocol v2 | sampling 0 | `python scripts/evaluate_discrepancy.py --out …` | 237 s | `reports/experiments/phase7/baseline_reproduction.json` |
| 7 | parameter gate | `3faec82` | `configs/phase7_limited_obs.yaml` | — | `python scripts/phase7_limited_obs.py --part gate` | 13 s | `phase7/gate.json` |
| 7 | limited-observation benchmark, all twin variants | `3faec82` | same | masks/noise 0–2 | `python scripts/phase7_limited_obs.py --part main` | 489 s | `phase7/main/`, `phase7/fits.json` |
| 7 | offline + nested correction from sparse observations | `3faec82` | same + protocol v2 | masks/noise 0–2; sampling 0 | `python scripts/phase7_limited_obs.py --part corrected --cache-dir ~/.cache/adt_phase7` | 3 552 s | `phase7/corrected/` |
| 7 | tables, figure | later commits (no computation changed) | — | — | `… --part summary`; `python scripts/phase7_figures.py` | < 10 s | `phase7/tables.md`, `reports/figures/phase7_limited_obs.png` |

| 10 | synthetic recovery (620 fits) | `bc050de` (shard 0), `e50219f` (shard 1) | `configs/phase10_parameter_estimation.yaml` | 0–3 | `PYTHONPATH=src python scripts/phase10_synthetic_recovery.py --part main --shard i/2` | 820 s, 864 s | `phase10/synthetic/` |
| 10 | amendment A1 check | `7d109b4` | same | 0–3 | `… --part ic --shard 0/1` | 2 915 s | `phase10/synthetic/ic_shard0of1.jsonl.gz` |
| 10 | real identifiability | `e50219f` | same | bootstrap 0 | `PYTHONPATH=src python scripts/phase10_identifiability.py --part {windows,loo_fits,bootstrap,profiles}` | 245–650 s each | `phase10/real/` |
| 10 | leave-one-out, 152 records | `7d109b4` | same + `phase7_limited_obs.yaml` | masks/noise 0–2 | `PYTHONPATH=src python scripts/phase10_loo.py --part main --settings …` | 5 562 s + 5 043 s (2 processes) | `phase10/loo/` |
| 10 | tables, figures | later commits (no computation changed) | — | — | `phase10_summary.py all`; `phase10_figures.py` | < 1 min | `phase10/*/tables.md`, `reports/figures/phase10/` |
| 16 | identifiability with Fisher matrices (read by the app's Scenario Lab) | script unchanged since `0082f95` | `mdck.yaml` | 3 synthetic replicates | `python scripts/identifiability_analysis.py --out reports/experiments/identifiability_fisher/identifiability.json` | ~4 min | `identifiability_fisher/identifiability.json` |
| 16 | research figures 1–3, 6, 7 | commit that adds the figures | registered Phase 2, 5 and 12 tables | bootstrap 0 | `python scripts/generate_research_figures.py` | < 1 min | `reports/figures/research/` |

`$C` is the cache directory. Checkpoints (`checkpoints/*.pkl`) are not committed; the
training records hold the configuration, seed, losses, gradient norms and validation curve
needed to retrain them.

## Checks of reproducibility that were run

- **Phase 7 vs Phase 2.** The offline and offline + correction baselines were recomputed
  from scratch at the Phase 6 tip: 325.7 and 310.1, identical per experiment.

- **Phase 2 vs Phase 1.** Re-running the Phase 1 discrepancy evaluation gave a maximum
  difference of 0 (`reports/PHASE2_EVALUATION.md` §7).
- **Phase 3 vs Phase 2.**
  - The Phase 3 reference twin, state EnKF and state + parameter EnKF reproduce the Phase 2
    results exactly, for every fold and seed.
  - Four inner scores recomputed after the simulator-caching change were bit-for-bit
    identical.
- **Phase 4 seed equivalence.** Residual blocks generated for several seeds in one pass
  equal those generated one seed at a time
  (`tests/test_nested.py::test_extra_seed_blocks_match_single_seed_generation`).
- **Phase 5 rebase.** Operator validation re-run on the rebased branch: byte-identical
  output.
- **Seeded twin.** The same seed gives identical twin runs
  (`tests/test_reproducibility.py`).
- **Identifiability re-run.** The Phase 3 record lacks the Fisher matrices that the
  current code needs. The re-run agrees with it within 0.9 % for all within-window
  quantities and 3 % for the synthetic errors and between-experiment correlations; profile
  cost increases close to zero differ more in relative terms. The Phase 3 file is kept.
  `configs/hybrid_identifiability.yaml` (registered Phase 8 protocol) still names the
  Phase 3 file, so repeating that run needs the new record as its source.
- **MV3 default forecasts.** Recomputed from `spheroid_radius_px.csv`, they match the
  registered Phase 12 errors within 1.4e-4 R0 (checked each time Figure 1 is drawn).
- **Continuous integration.** `.github/workflows/ci.yml` runs `ruff check .` and
  `pytest -q -rs` on Python 3.12 and 3.13 without downloading data: 91 tests run and 11
  dataset tests skip. Locally, with the data present, 102 pass.
