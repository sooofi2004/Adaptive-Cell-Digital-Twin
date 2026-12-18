# Progress log

Branches are stacked: each phase branch starts from the previous one, so the
pull requests should be reviewed and merged in order.

## Phase 1 — audit and MDCK data (`research/phase-1-audit`)

Added: `reports/audit/AUDIT.md` with evidence files, `src/digital_twin/data/mdck.py`,
`scripts/download_datasets.py`, `scripts/inspect_mdck.py`, `tests/test_mdck_loader.py`,
`data/manifests/` (catalog, checksums, download log, provenance).

Commands and results (2026-12-11):

| Command | Result |
|---|---|
| `python scripts/download_datasets.py` | exit 0; 8 files, checksums match |
| `python scripts/inspect_mdck.py` | exit 0; layout and geometry confirmed |
| original notebook cells 0–10, verbatim | exit 0; log in `reports/audit/original_reproduction_log.txt` |
| `pytest -q` | 12 passed |
| `ruff check .` | clean |

Open issues: grid extent, frame interval and density unit unverified (Zenodo
unreachable); Tracks B and C data hosts blocked by the environment's network policy.

## Phase 3 — physics core and function-to-function PI-DeepONet (`research/phase-3-physics-deeponet`)

Added: `physics/fisher_kpp.py` (residual with exponentiated log-parameters,
nondimensionalisation, padded-domain explicit solver), `estimation.py`
(least-squares fits, Fisher-information identifiability), `pod.py`,
`models/deeponet.py` (branch = POD coefficients + standardised log-parameters,
trunk = (x, y, Δt)), `models/training.py` (separately logged data, initial-condition
and zero-target PDE losses), `config.py`, `scripts/train_operator.py`, `configs/mdck.yaml`.

Tests (`pytest -q` on loader, physics, operator and POD tests: 23 passed):
exact Ablowitz–Zeppetella travelling wave gives zero residual; residual signs and
exponentiation; nondimensional residual × U/T equals dimensional residual;
five-point Laplacian exact on quadratics; mass conservation without growth;
uniform field follows the logistic ODE; front radius agrees between grid
spacings dx and dx/2 within 5 %; parameter recovery within 3 % from noisy
synthetic data; autodiff u_t and Δu of the operator match finite differences;
branch output depends on the input field and on θ; POD round-trip.

Smoke test: `python scripts/train_operator.py --steps 20 --tag smoke` exit 0,
non-empty checkpoint and history written (removed afterwards).

Least-squares Fisher–KPP fits on full records (50 × 50 grid; exploratory, used
only to set parameter ranges): D 1146–1950 µm² h⁻¹, r 0.221–0.315 h⁻¹,
K 2292–2789 density units; between-experiment spread far exceeds the
Gauss–Newton standard errors (≈0.5 % in log D), which ignore residual correlation.

## Phase 4 — MDCK digital twin (`research/phase-4-mdck-twin`)

Added: `assimilation.py` (stochastic EnKF, Woodbury/observation-space gain,
expected log-det reductions), `twin.py` (replay stream with future-access guard,
FD and operator propagators, full-field members with POD-space observations,
static update of unresolved component, frame-insertion variant, reduced POD-EnKF
option), `experiments.py` (replay with nested origins, equal-budget schedules),
`metrics.py`, scripts `run_digital_twin.py`, `evaluate_operator.py`,
`benchmark_active_sensing.py`, `summarize_results.py`; results in
`reports/experiments/`, figures in `reports/figures/`, write-up in
`reports/RESEARCH_REPORT.md`; `docs/TRACKS_B_C_STATUS.md`.

| Command | Result |
|---|---|
| `python scripts/train_operator.py` | exit 0, 10 000 steps, 1013 s |
| `python scripts/evaluate_operator.py` | exit 0 |
| `python scripts/run_digital_twin.py` | exit 0, 8 folds, 329 s |
| `python scripts/run_digital_twin.py --forecaster operator` | exit 0, 2 folds |
| `python scripts/benchmark_active_sensing.py` | exit 0, 144 runs, 209 s |
| `python scripts/summarize_results.py` | exit 0, 3 CSV/PNG outputs non-empty |
| `pytest -q` | 38 passed |
| `ruff check .` | clean |

Development runs that changed the design (not in the tables): pixel-space
observations diverged with parameter collapse; reduced POD state was limited by
a held-out reconstruction floor of ≈ 280; the first scheduling protocol let
adaptive strategies stop observing early and was replaced by one in which every
schedule includes the forecast-origin frame.

Headline: no assimilation variant reliably beats Fisher–KPP restarted from the
latest frame (twin better in 9 of 40 fold × origin cases); adaptive schedules
do not beat uniform; the PI-DeepONet is worse than persistence and does not
reproduce the solver's parameter sensitivity. Model-discrepancy correction,
conformal calibration, Streamlit app, multi-seed runs and Tracks B/C remain open.

## Phase 5 — data acquisition and Track B (`research/phase-5-cancer-twin`)

Network access to zenodo.org, data.4tu.nl, huggingface.co and nature.com was
granted on 2026-12-11 (figshare also reachable).

- MDCK: units, grid and frame interval verified from the dataset paper and
  Zenodo record (CC BY 4.0); all 616 frames match the official CSV export.
- A549/MV3: archive downloaded (MD5 verified). Raw time-lapse exists only for
  MV3 in 2.4 mg/mL collagen. Added `data/spheroids.py` (texture segmentation,
  effective radius, QC) and `spheroid_twin.py` (front model, sequential EnKF),
  `scripts/run_spheroid_twin.py`; 10 accepted series evaluated, 6 excluded with reasons.
- Interstitial flow: listing read by range requests, one condition extracted;
  reporter data, simulated flow; not modelled.
- Tumour–stroma: cross-sectional design confirmed (90 distinct spheroids);
  PREDICT-GBM: one pre-op state and one recurrence per patient; both metadata only.
- `scripts/download_datasets.py` now fetches `mdck`, `a549_mv3`, `interstitial_flow`.

| Command | Result |
|---|---|
| `python scripts/download_datasets.py a549_mv3 interstitial_flow` | exit 0 (485 + 31 files) |
| `python scripts/run_spheroid_twin.py` | exit 0 |
| `python scripts/summarize_results.py` | exit 0 |
| `pytest -q` | 43 passed |
| `ruff check .` | clean |

Result: the constant-speed Fisher–KPP front is contradicted by decelerating
radii; sequential updating makes forecasts worse than the pooled prior.

## Merge of phases 1–5

PRs #1–#4 were merged into `main` in order (merge commits, base retargeted to
`main` before each merge) at the collaborator's request.

## Phase 6 — validation (`research/phase-6-validation`)

- Spheroids: `spheroid_twin.py` now has constant and decelerating front
  models; `data/spheroids.py` adds the dispersal-robust extent radius;
  `run_spheroid_twin.py` evaluates 2 observables × 2 models. Decelerating fit
  RMSE 3.2 / 2.2 px vs 12.5 / 6.0 px (control / MMP); its pooled prior is the
  best forecaster; TGF-β evaluable with the extent radius (n = 3).
- Track A: `scripts/conformal_calibration.py` (cross-experiment split
  conformal): coverage 0.45–0.62 → 0.90 (per experiment 0.82–0.96), width ×2–3.
- Track A: LOO repeated with seeds 1 and 2 (`--seed`); twin wins
  8.3 ± 1.2 of 40 cases against offline Fisher–KPP; conclusions unchanged.

| Command | Result |
|---|---|
| `python scripts/run_spheroid_twin.py` | exit 0 |
| `PYTHONPATH=scripts python scripts/conformal_calibration.py` | exit 0, 240 s |
| `python scripts/run_digital_twin.py --seed {1,2}` | exit 0, 504 s total |
| `python scripts/summarize_results.py` | exit 0 |
| `pytest -q` | 45 passed |
| `ruff check .` | clean |

## Phase 7 — remaining open items (`research/phase-7-open-items`, stacked on phase 6)

PR #5 could not be merged from this session (the merge was refused by the
session's safety check); phase 7 therefore builds on the phase-6 branch.

- Spheroid pixel size: not determinable from the released methods (closed).
- Spheroid slowdown: diffusive-spreading (r → 0 Fisher–KPP) model added; explains most
  of the deceleration; motility about halved under MMP inhibition.
- Track A discrepancy correction (`discrepancy.py`, `evaluate_discrepancy.py`):
  geometry-conditioned ridge correction improves all 8 folds (325.7 → 310.3).
- Interstitial flow (`data/reporter.py`, `run_reporter_analysis.py`): reporter
  model validated against authors (r = 0.995); initial rate rises with pressure.
- Streamlit replay app (`app/streamlit_app.py`) with headless AppTest.
- PREDICT-GBM: streaming fetch of first patients, adapter, coverage metric
  (`data/gbm.py`, `inspect_gbm.py`); growth model not implemented.

| Command | Result |
|---|---|
| `python scripts/run_spheroid_twin.py` | exit 0 |
| `python scripts/evaluate_discrepancy.py [--by-geometry]` | exit 0 (89 s, 46 s) |
| `python scripts/run_reporter_analysis.py` | exit 0 |
| `python scripts/download_datasets.py predict_gbm` | exit 0 (2 patients, 46 files) |
| `python scripts/inspect_gbm.py` | exit 0 |
| `pytest -q` | 53 passed |
| `ruff check .` | clean |

## Merge of phases 6–7

PRs #5 and #6 merged into `main` at the collaborator's explicit request (#6
retargeted to `main` first).

## Phase 8 — PREDICT-GBM growth model (`research/phase-8-gbm`)

- `physics/glioma.py`: 3-D heterogeneous Fisher–KPP (zero flux at brain boundary),
  growth to matched core volume, iso-volumetric plans; tests for conservation,
  white-matter-preferential spread and plan volume.
- `scripts/run_gbm_benchmark.py`: streams patients one at a time, fits λ to the
  pre-op scan, scores recurrence coverage against the shipped plans.
- Bug fix: label maps are stored with float scale factors; the loader now rounds
  them. The phase-7 `gbm_pipeline_check.json` had recorded zero tumour voxels
  (coverage values were unaffected); regenerated.
- Result (114 of the first 120 patients): Fisher–KPP 0.812 vs standard 0.808 mean
  coverage, Wilcoxon p = 0.91.

| Command | Result |
|---|---|
| `python scripts/run_gbm_benchmark.py --max-patients 120` | exit 0, 3026 s |
| `python scripts/inspect_gbm.py` | exit 0 |
| `python scripts/summarize_results.py` | exit 0 |
| `pytest -q` | 57 passed |
| `ruff check .` | clean |

## Phase 9 — completion (`research/phase-9-completion`)

- `run_gbm_benchmark.py --resume`: skips patients already scored; the benchmark
  was extended from 120 to all 243 archive patients (234 scorable): Fisher–KPP
  0.792 vs standard 0.786 mean coverage (p = 0.36); U-Net and GliODIL better
  than standard after Bonferroni correction.
- `evaluate_twin_discrepancy.py`: twin + geometry-conditioned correction, with
  training twins whose priors exclude the held-out experiment. Correction helps
  the twin (355.6 → 348.6) but offline + correction stays best (310.4).

| Command | Result |
|---|---|
| `python scripts/evaluate_twin_discrepancy.py` | exit 0, 531 s |
| `python scripts/run_gbm_benchmark.py --max-patients 400 --resume` | exit 0, 3151 s; 243 patients total |
| `pytest -q` | 57 passed |
| `ruff check .` | clean |
| `python scripts/summarize_results.py` | exit 0 |

## Phase 10 — final shape (`research/final-shape`)

- Data-only DeepONet ablation (`train_operator.py --w-pde 0`): no more accurate
  than the physics-informed operator (better on experiment 7), both worse than
  persistence; the physics loss changes parameter sensitivity, not accuracy
  (report §4.14).
- Front-position error and per-frame latency summarised from existing Track A
  results (report §4.13).
- Short literature context (report §1A) with verified references; README rewritten
  with headline results; `docs/SPEC_COMPLIANCE.md` maps every specification
  section to its status.

| Command | Result |
|---|---|
| `python scripts/train_operator.py --w-pde 0 --tag fold_2_7_nopde` | exit 0, 757 s |
| `python scripts/evaluate_operator.py --tag fold_2_7_nopde` | exit 0 |
| `pytest -q` | 57 passed |
| `ruff check .` | clean |

## Phase 1 (second specification) — protocol v2 (`research/phase-1-protocol-corrections`)

Phase 0 audit and Phase 1 corrections only; full account in
`reports/PHASE1_PROTOCOL_V2.md`.

- MDCK grid: cell centres at the 29.2 µm box stride (was `linspace`, 29.396 µm), verified
  against the dataset paper and the authors' code. Forecast RMSE unchanged; fitted D
  1.35 % lower; lengths 0.67 % lower.
- Operator-backed twin withholds both operator test experiments from POD and noise level.
  Parameter-updating operator-twin methods proved unstable to this change and to retraining.
- Discrepancy correction: nested, cross-fitted selection. The geometry-conditioned correction
  is selected in 8/8 outer folds: 310.1 vs 325.7 uncorrected, 8/8 folds improved.
- Calibration with experiments as units. Supported level 0.875; 90 % unsupported with 8
  experiments. Held-out pixel coverage 0.91–0.95.

| Command | Result |
|---|---|
| `python scripts/evaluate_discrepancy.py` | exit 0, 297 s |
| `python scripts/run_digital_twin.py --out reports/experiments/v2/twin_fd_loo.json` | exit 0, 207 s |
| `python scripts/conformal_calibration.py` | exit 0, 122 s |
| `python scripts/train_operator.py --tag fold_2_7_v2` | exit 0, 722 s |
| `python scripts/evaluate_operator.py --tag fold_2_7_v2` | exit 0, 6 s |
| `python scripts/run_digital_twin.py --forecaster operator …` (v2 and v1 checkpoints) | exit 0, 49 s / 52 s |
| `python scripts/summarize_protocol_v2.py` | exit 0 |
| `pytest -q` | 72 passed |
| `ruff check .` | clean |

## Phase 2 (second specification) — evaluation framework (`research/phase-2-evaluation-framework`)

- Pre-specified protocol (`configs/track_a_protocol.yaml`, committed before the runs), a
  single entry point (`scripts/evaluate_track_a.py`), shared scoring, and a nested
  cross-fitted correction library (`digital_twin.nested`) for offline and twin forecasters.
- LOO, 8 folds: offline + correction 310.1 (8/8 better than offline 325.7); twin 355.3
  (better than offline in 1/8); twin + correction 347.5 (0/8 better than offline +
  correction).
- Operator block (experiments 2 and 7): data-only DeepONet 556.5 and physics-informed 821.1,
  vs solver 311.9 and persistence 638.1.

| Command | Result |
|---|---|
| `python scripts/evaluate_track_a.py --part loo` | exit 0, 663 s |
| `python scripts/train_operator.py --w-pde 0 --tag fold_2_7_nopde_v2` | exit 0, 683 s |
| `python scripts/evaluate_track_a.py --part operator` | exit 0, 166 s |
| `python scripts/evaluate_track_a.py --part loo --twin-corrected` | exit 0, 2219 s |
| `python scripts/evaluate_track_a.py --part operator --twin-corrected` | exit 0, 342 s |
| `pytest -q` | 76 passed |
| `ruff check .` | clean |

## Continuation phases 3–6 (third specification)

Stacked branches, each with an open pull request against the previous phase; none merged.
Started from `research/phase-2-evaluation-framework` at `69e1df2`, verified identical
locally and on `origin`.

### Phase 3 — twin and EnKF robustness (`research/phase-3-twin-robustness`, PR #12)

- Filter diagnostics (NIS, spreads, covariance eigenvalues, effective rank), parameter
  bounds and update masks; identifiability (profiles, windows, synthetic recovery); a
  pre-specified nested search of twin settings.
- The search turned parameter updates off in all 8 folds. Improved twin 335.2 ± 8.8 (seed
  SD), against 355.3 for the reference twin and 325.7 offline. Improved twin + correction:
  311.6, against offline + correction 310.1. The state + parameter EnKF is inconsistent
  even on synthetic data (NIS 18).

| Command | Result |
|---|---|
| `python scripts/twin_nested_search.py` | exit 0; 2 976 s (folds 1–2) + 11 347 s (folds 3–8) |
| `python scripts/phase3_twin_corrected.py --cache-dir $C` | exit 0, 1 107 s |
| `python scripts/phase3_compare.py`; `python scripts/phase3_figures.py` | exit 0 |
| `pytest -q` | 79 passed |
| `ruff check .` | clean |

### Phase 4 — discrepancy robustness (`research/phase-4-discrepancy-robustness`, PR #13)

- Five residual-sampling seeds, a widened penalty grid, feature subsets, horizon
  extrapolation, residual structure and design conditioning, with offline and
  improved-twin forecasters.
- The gain is unchanged across seeds (SD 0.07); 40/40 fold–seed cases improve. The
  correction does not extrapolate beyond its training horizons, and the residuals stay
  correlated in space (0.42) and time (0.86).

| Command | Result |
|---|---|
| `discrepancy_robustness.py --part seeds --forecaster offline` | exit 0, 1 488 s |
| `… --part features` / `--part extrapolation` | exit 0, 600 s / 28 s |
| `… --part seeds --forecaster twin` | exit 0, 740 s |
| `… --part structure` | first run failed (loop over prediction sets; no output written); fixed, then exit 0, 214 s |
| `pytest -q` | 80 passed |
| `ruff check .` | clean |

### Phase 5 — operator validation (`research/phase-5-operator-validation`, PR #14)

- Audit: horizon-0 error of about 500, of which the POD floor is 268. Residual
  (exact-initial-condition) operator; three training seeds per main variant; gradient-norm
  diagnostics; checkpoint selection on experiment 6.
- Residual PI 588 ± 11 against PI 784 ± 39 (persistence 638, solver 312). Sensitivity: right
  for K, wrong sign for r, absent for D.

| Command | Result |
|---|---|
| 10 × `python scripts/train_operator.py …` | exit 0, 1 015–1 187 s each |
| `python scripts/operator_validation.py` | exit 0, 52 s; re-run after rebasing: byte-identical |
| `pytest -q` | 81 passed |
| `ruff check .` | clean |

### Phase 6 — tests, CI and documentation (`research/phase-6-reproducibility`)

- `.github/workflows/ci.yml`: ruff and pytest on Python 3.12 and 3.13, no dataset
  downloads.
- `tests/test_reproducibility.py`: seeded twin reproducibility, analysis spread and
  positive-definiteness, NIS ≈ 1 for a consistent filter, recorded diagnostics,
  equal-weight aggregation over experiments.
- `docs/REPRODUCIBILITY.md`: commit, configuration, seeds, command, run time and output for
  every protocol-v2 experiment. README, research report and specification compliance
  updated.

| Command | Result |
|---|---|
| `pytest -q` (data present) | 86 passed |
| `pytest -q -rs` with `data/raw/mdck` and `checkpoints` hidden (as in CI) | 75 passed, 11 skipped |
| `ruff check .` | clean |

## Phase 7 — adaptive twin under limited observations (`research/phase-7-adaptive-twin`)

Based on `research/phase-6-reproducibility` at `3671360` (verified on `origin`; PRs #10–#15
open and unmerged). Report: `reports/PHASE7_ADAPTIVE_TWIN.md`.

- **Stage A.** Baseline re-run from scratch at `3671360`: offline 325.7 and offline +
  correction 310.1, identical per experiment.
- **Stage B.** A simulated measurement process: seeded random masks, fixed rows, extra
  noise, cadence. A chronological `ObservationStream`, and static Bayesian reconstruction.
  Pre-registration `configs/phase7_limited_obs.yaml`, committed at `3faec82` before the runs.
- **Stage C.** A reduced-rank Kalman twin (Fisher–KPP dynamics, training-estimated process
  noise, optional AR(1) discrepancy state, identifiability gate for parameters), with five
  ablations.
  - The gate stayed closed everywhere.
  - The primary candidate was not promoted in any of 7 settings.
  - The state-only twin reconstructs the origin field 18–31 % better than the static
    reconstruction from random pixels, but forecasts worse than offline + correction on the
    primary metric (e.g. 410.1 vs 399.4 at 10 % random pixels).
- **Stage D.** The original PI-DeepONet repository was reviewed (still `d89460f5`, no
  licence file). Nothing was reused; operator unchanged. `CODE_PROVENANCE.md` added.
- **Stage E.** Documentation updated; Streamlit app unchanged (no validated new
  capability).

| Command | Result |
|---|---|
| `python scripts/evaluate_discrepancy.py` (baseline reproduction, at `3671360`) | exit 0, 237 s |
| `python scripts/phase7_limited_obs.py --part gate` | exit 0, 13 s |
| `… --part main` (pilot: `--folds 1 --settings rand10 --seeds 0`) | exit 0, 5 s |
| `… --part main` | exit 0, 489 s |
| `… --part corrected --cache-dir ~/.cache/adt_phase7` | exit 0, 3 552 s |
| `… --part summary` | first attempt failed (module path inside the sandboxed interpreter); fixed, exit 0 |
| `pytest -q` | 102 passed (data present); 91 passed, 11 skipped without data |
| `ruff check .` | clean |


## Phase 10 — parameter estimation (`research/phase-10-parameter-estimation`)

Based on `research/hybrid-identifiability-twin` at `0959575`. Report:
`reports/PHASE10_PARAMETER_ESTIMATION.md`.

- Step-rule bug fixed (maximum principle), 15 numerical tests; ≤ 0.3 % change in forecasts.
- Windowed estimator with cluster-robust + initial-state uncertainty and prior/data
  gating; 13 tests.
- Synthetic benchmark (620 fits + A1 check): exact-state recovery works; initial-state
  error biases D and r in opposite directions; c is robust; intervals under-cover.
- Real identifiability: locally determined, globally drifting parameters.
- Leave-one-out (152 records): adaptive twin promoted in 0 of 7 settings.
- Phase 8 and Phase 9 artifacts preserved unchanged.

| Command | Result |
|---|---|
| `phase10_synthetic_recovery.py --part main` (2 shards) | exit 0, 820 s and 864 s |
| `… --part ic --shard 0/1` | exit 0, 2 915 s |
| `phase10_identifiability.py` windows / loo_fits / bootstrap / profiles | exit 0, 245 / 413 / 209 / 650 s |
| `phase10_loo.py --part main` (2 processes) | exit 0, 5 562 s and 5 043 s |
| `pytest -q` | 155 passed, 1 skipped (data present); 142 passed, 14 skipped without data |
| `ruff check .` | clean |
