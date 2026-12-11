# Phase 0 audit and Phase 1 protocol corrections (Track A, protocol v2)

Branch `research/phase-1-protocol-corrections`, from `main` at
`17f1b6e` (Merge PR #9). Scope: Phase 0 (audit) and Phase 1 (high-confidence
corrections) only. No tuning, no change of PDE family or architecture, no new
biological claims. Historical results are kept unchanged; v2 results are in
`reports/experiments/v2/`.

## 1. Repository state at the start (Phase 0)

| Item | Finding |
|---|---|
| Branch / commit | `main` at `17f1b6e8`, clean working tree, identical to `origin/main` |
| Pull requests | #1–#9, all merged; none open |
| CI | no `.github/` workflow; the repository has zero Actions runs. Earlier "tests pass" statements are local runs only |
| Python / packages | Python 3.13.18; jax/jaxlib 0.12.1, optax 0.2.9, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, pytest 9.1.1, ruff 0.17.7 |
| Raw data (local, untracked) | MDCK `U_total_1..8.mat`; MV3 archive and extracted series; interstitial-flow subset; two PREDICT-GBM patients |
| Checksums | all 10 files listed in `data/manifests/checksums.json` match (8 MDCK SHA-256, MV3 archive and Zenodo CSV MD5). Interstitial-flow and PREDICT-GBM files have no checksum entry (gap) |
| Checkpoints (untracked) | `operator_fold_2_7.pkl`, `operator_fold_2_7_nopde.pkl`; regenerable with `train_operator.py` |
| Reproducibility gaps | the front-error/latency table (report §4.13) and the ablation table (§4.14) were computed in ad-hoc analysis cells from tracked JSON, not by a tracked script; the historical discrepancy and calibration scripts are replaced here and remain reproducible from commit `17f1b6e` |

## 2. Audit

| Category | Issue | Evidence | Phase 1 action |
|---|---|---|---|
| Implementation bug | MDCK coordinates used `linspace(0, 4380, 150)` (29.396 µm) while the data are on a 29.2 µm stride | §3.1 | fixed |
| Implementation bug | Operator-backed twin withheld only the forecast experiment from POD and noise level, although the operator was trained without both test experiments | `run_digital_twin.py::fold_setup` at `17f1b6e`; prior was unaffected (operator fits contain training experiments only) | fixed |
| Protocol flaw | Discrepancy residuals for training experiment j used a prior that included j (in-sample), unlike the out-of-sample test forecast | `evaluate_discrepancy.py` at `17f1b6e`: `phi = mean(fits[j] for j in train)` used for every block | fixed (cross-fitting) |
| Protocol flaw | Inner penalty selection used residual blocks whose prior contained the inner validation experiment | `select_lambda` over the same blocks | fixed (nested) |
| Protocol flaw | Pooled vs geometry-conditioned correction was chosen after seeing outer-fold results | report §4.9 history | fixed (strategy chosen by inner validation) |
| Protocol flaw | Conformal calibration pooled pixel scores across experiments; pixels are correlated, so the finite-sample statement did not hold, yet "90 % coverage" was reported | `conformal_calibration.py` at `17f1b6e`; report §4.7, README | fixed (experiment-level) and claims revised |
| Protocol flaw | `evaluate_twin_discrepancy.py`: offline residual blocks use the in-sample prior, and inner penalty selection uses twins whose priors contain the inner validation experiment | script at `17f1b6e` | **not fixed**; results labelled historical (cost of a nested twin version ≈ 90 min; Phase 2) |
| Protocol flaw | Twin design choices (frame insertion, static unresolved update, inflation 1.05, jitter 0.01, prior SDs, POD rank 20) were made during development while viewing outer LOO results; no inner validation | `reports/PROGRESS.md` phases 4–6 | not fixed; twin vs offline comparisons are optimistic for the twin if anything (Phase 4) |
| Protocol flaw | Front-error and ablation summary tables not produced by a tracked script | report §4.13–4.14 | v2 tables come from `summarize_protocol_v2.py`; historical tables left as they are |
| Modelling weakness (needs experiment) | Fisher–KPP misfit depends on initial geometry | discrepancy results | none (Phase 3) |
| Modelling weakness | Noise level from second temporal differences is an upper bound (smooth part not removed) and sets the EnKF observation SD | `metrics.noise_sd_estimate` docstring | none (Phase 4) |
| Modelling weakness | Pooled ridge penalty sits at the lower grid edge (1e-4) in 6 of 8 folds | §4.3 | none (Phase 3) |
| Modelling weakness | PI-DeepONet worse than persistence; one fold, one seed, no early stopping | report §4.5, §4.14 | none (Phase 5) |
| Data limitation | Eight experiments: seven calibration experiments allow an experiment-level level of at most 7/8 | §3.4 | stated |
| Data limitation | Calibration experiments are not exchangeable in practice (experiment 3 has the largest score in 8 of 12 strata) | §4.4 | stated |
| Data limitation | No A549 time-lapse; spheroid pixel size unknown; tumour–stroma data cross-sectional; GBM official pipeline not run | `docs/TRACKS_B_C_STATUS.md` | unchanged |

## 3. Corrections

### 3.1 MDCK grid convention

Evidence:

- Liu et al. (J. R. Soc. Interface 2024, arXiv:2309.01476) state a 4380 µm × 4380 µm field and
  58.4 µm counting boxes with 50 % overlap, so the box stride is 29.2 µm.
- The authors' code (github.com/liuyue002/woundhealing, commit `9ec85a9`; no licence file,
  read only) converts grid index to µm with 29.2 (`process_experimental_data.m`) and plots the
  field over [0, N·29.2] = [0, 4380]. Its solver `woundhealing_2d.m` uses `dx = Lx/nx` (29.2 µm)
  in the stencil, while its `x = linspace(0, Lx, nx)` is used only for plotting and the
  initial disc.
- The original PI-DeepONet notebook used `linspace(0, 4380, 150)`, which this repository's
  loader had copied.
- The Zenodo record and CSV export contain no coordinates.

The spacing is therefore 29.2 µm. The offset is an inference. 150 boxes of 58.4 µm at a 29.2 µm
stride span 4409 µm, more than the field, so the samples tile [0, 4380] as cells. We use
x_i = (i + ½)·4380/150 (14.6 … 4365.4 µm). After 3× block averaging the spacing is 87.6 µm,
with centres 43.8 … 4336.2 µm.

Consequences:

- **Lengths.** Lengths were overstated by 0.67 %, and fitted D in µm² h⁻¹ by 1.35 %, because
  the explicit scheme depends on D/dx².
- **Forecasts.** Forecasts are unchanged, because D absorbs the scale. Every v2 twin RMSE
  equals its v1 value to 0.1 cells mm⁻²; front errors in µm fall by about 0.7 %.
- **Operator.** The operator's length scale is now the explicit field width (4380 µm), not a
  sum of endpoint coordinates.
- **Discrepancy curvature feature.** This feature is nondimensional (Δu·dx²), so it is
  invariant.

Changed: `src/digital_twin/data/mdck.py` (`cell_centres_um`), `models/training.py`
(`Scales(length=DOMAIN_UM)`), comments in `configs/mdck.yaml` and `physics/fisher_kpp.py`.

Tests (no raw data): `tests/test_mdck_loader.py`
- `test_grid_is_cell_centred_at_box_stride`
- `test_downsampled_grid_keeps_extent`
- `test_solver_spacing_matches_data_coordinates`
- `test_front_distance_in_micrometres`

### 3.2 Operator-backed twin exclusions

Fold preprocessing moved to `digital_twin.config.fold_setup(exps, sim, cfg, exclude)`.
`excluded_experiments(k, forecaster, operator_tests)` returns {k} for the finite-difference
model and the whole operator test set for the operator. `run_digital_twin.py` refuses an
operator bundle whose recorded fits include a withheld experiment, and records each fold's
training experiments. The finite-difference LOO protocol is unchanged.

Tests: `tests/test_protocol.py` (synthetic experiments; fits patched to reveal which
experiments contributed) check the prior, POD mean and noise level, and include a regression
test for the pre-v2 operator path.

### 3.3 Nested, cross-fitted discrepancy selection

For outer test experiment k with training set T:

- **Inner loop.** For each v in T, residual blocks are built for every j in T∖{v}. Each block
  comes from forecasts with the mean log-parameters over all experiments except {k, v, j}
  (`crossfit_plan`). The validation forecasts of v use the mean over T∖{v}.
- **Candidates.** No correction; pooled ridge; geometry-conditioned ridge (trained on blocks of
  v's geometry only). The ridge candidates use λ ∈ {1e-4 … 1e3}. Selection minimises the mean
  validation primary metric over the seven v.
- **Outer refit.** Blocks for j ∈ T use the mean over T∖{j}; k is forecast with the mean over
  T. The selected candidate, and each strategy with its own inner-selected λ, are fitted once
  and scored on k.
- **Fits.** Per-experiment fits use only that experiment's frames.
- **Scaling.** Feature standardisation is fitted on training rows inside each ridge fit. The
  density scale no longer depends on data: predictions are invariant to it, which is tested.

Tests: `tests/test_discrepancy.py`
- `test_crossfit_plan_excludes_block_experiment_and_all_held_out`
- `test_mean_prior_reveals_no_excluded_fit` (one-hot fits)
- `test_ridge_predictions_do_not_depend_on_density_scale`

### 3.4 Experiment-level calibration

Each calibration experiment contributes one score from its normalised pixel errors
s = |y − μ|/σ:

- **fraction:** the 90th percentile of s, i.e. covering at least 90 % of that field's pixels;
- **max:** covering all of its scored pixels.

The conformal quantile is the ⌈(n+1)(1−α)⌉-th smallest of the n = 7 calibration scores,
taken across experiments.

- **Attainable levels.** The rank exceeds n for 1 − α > n/(n+1), so 90 % is unattainable and
  is recorded as unsupported. The highest supported level is 0.875 (q = the largest of the
  seven); 0.75 is also reported.
- **Statement at 0.875.** If experiments are exchangeable, a new experiment has at least 90 %
  of its scored pixels inside μ ± qσ with probability ≥ 0.875.
- **Leave-one-out caveat.** Over eight leave-one-out folds this event fails, by construction,
  for exactly the experiment with the largest score. The "7/8" count is therefore not
  evidence; coverage and width are the informative quantities.
- **Pixels.** All scored pixels are used rather than a random 1500.

Changed: new `src/digital_twin/calibration.py`; `scripts/conformal_calibration.py`.

Tests: `tests/test_calibration.py`
- finite-sample ranks, including the unattainable 90 % level with seven experiments;
- the score definitions;
- a simulation with correlated pixels within groups, giving experiment-level coverage of
  0.875 ± 0.02.

## 4. Results (descriptive; eight independent experiments)

### 4.1 Configuration side by side

| Setting | Historical (pre-v2) | v2 |
|---|---|---|
| Grid spacing (full / 3×) | 29.396 / 88.19 µm | 29.2 / 87.6 µm |
| Operator-twin fold exclusion | forecast experiment only | all operator test experiments |
| Discrepancy residual prior | mean over T (includes block's experiment) | cross-fitted, excludes block's experiment and every held-out one |
| Discrepancy model selection | λ by block CV with leaked prior; strategy chosen post hoc | strategy and λ by nested inner validation on the primary metric |
| Calibration unit | pixel (1500 sampled per experiment) | experiment (all scored pixels) |
| Calibration claim | "90 % coverage" | experiment-level level ≤ 0.875; 90 % unsupported |

### 4.2 Twin, finite-difference LOO (`v2/twin_summary.csv`)

Fold-mean primary RMSE (cells mm⁻²) is identical in v1 and v2 for every method:

| Method | RMSE |
|---|---|
| persistence | 659.6 |
| offline Fisher–KPP | 325.7 |
| EnKF state | 570.1 |
| EnKF state + parameters | 491.8 |
| POD-EnKF reduced | 491.1 |
| frame-insertion twin | 355.6 |

Front error (µm), v1 → v2: offline 58.0 → 57.6; twin 74.4 → 73.9. The ranking of methods is
unchanged.

### 4.3 Discrepancy correction (`v2/discrepancy_nested_summary.csv`)

| Model | Protocol | Mean RMSE | Median fold RMSE | Folds | Seeds | Notes |
|---|---|---:|---:|---:|---:|---|
| Fisher–KPP, uncorrected | v1 | 325.7 | 319.7 | 8 | 1 | |
| pooled correction | v1 | 323.3 | 318.5 | 8 | 1 | in-sample residual prior |
| geometry-conditioned | v1 | 310.3 | 311.8 | 8 | 1 | in-sample prior; strategy chosen post hoc |
| Fisher–KPP, uncorrected | v2 | 325.7 | 319.7 | 8 | — | |
| pooled correction, inner λ | v2 | 321.7 | 317.4 | 8 | 1 | λ = 1e-4 (grid edge) in 6 folds |
| geometry-conditioned, inner λ | v2 | 310.1 | 312.1 | 8 | 1 | λ = 0.01 in 7 folds, 0.001 in 1 |
| **nested selection** | v2 | **310.1** | **312.1** | 8 | 1 | selected geometry-conditioned in 8/8 outer folds |

Paired fold differences (v2):

| Comparison | Mean change | Relative | Median | Improved / worsened | Range |
|---|---:|---:|---:|---|---|
| nested selection − uncorrected | −15.6 | −4.8 % | −10.0 | 8 / 0 | −55.0 to −4.1 |
| pooled − uncorrected | −4.0 | −1.2 % | — | 4 / 4 | — |
| geometry − pooled | −11.6 | — | — | 6 / 2 | — |

Selection stability: within the outer folds, the geometry-conditioned candidate won 5 to 7 of
the 7 inner validation folds; pooled won the remaining 1–2 inner folds in 6 of the 8 outer folds.

The improvement was selected by inner validation only, and survives nesting and cross-fitting
with essentially unchanged size (historical 310.3 vs v2 310.1). It is descriptive: one
residual-sampling seed and eight experiments, so no significance claim is made. The
geometry-specific models in circular folds are trained on only two or three experiments.

### 4.4 Calibration (`v2/conformal_summary.csv`; 12 origin × horizon strata, 8 folds each)

| Interval | Held-out pixel coverage (mean over folds) | Mean width (cells mm⁻²) | Guarantee |
|---|---|---|---|
| raw ensemble (±1.645σ) | 0.45–0.62 | — | none; under-dispersed |
| pixel-pooled quantile (pre-v2) | 0.896–0.902 | 936–1483 | none (pixels not exchangeable) |
| experiment-level `fraction`, level 0.875 | 0.909–0.946 | 967–1680 | P(≥ 90 % of pixels covered) ≥ 0.875 if experiments are exchangeable |
| experiment-level `fraction`, level 0.75 | 0.899–0.926 | 945–1618 | same statement at 0.75 |
| experiment-level `max`, level 0.875 | 1.000 | 2447–4357 | all scored pixels, same probability |
| 90 % experiment-level | — | — | not supported with 7 calibration experiments |

The experiment-level intervals are 3–20 % wider than the pixel-pooled ones at level 0.875. The
held-out experiment that falls outside is experiment 3 in 8 of the 12 strata, so the
experiments are not exchangeable in practice. Initial geometry, cell seeding and imaging differ
between them, and the stated probability is nominal.

### 4.5 Operator and operator-backed twin

**Direct operator evaluation** (`operator_eval_fold_2_7_v2.json`): the operator was retrained on
the corrected grid with the same seed and configuration. Its fitted D values are exactly
1/1.0135 of the historical ones, and r and K are unchanged.

RMSE at 4 h from origins 4, 8 and 12 h is unchanged to ±1:

| Held-out | Operator | Solver | Persistence |
|---|---|---|---|
| 2 | 470–543 | 263–300 | 409–474 |
| 7 | 471–559 | 215–266 | 337–372 |

Parameter sensitivity is also unchanged; for r the correlation with the solver is −0.28 and
−0.40, and the norm ratio is ≈ 5.3. The direct evaluation had no preprocessing leak: its prior
uses training fits only.

**Operator-backed twin** (2 held-out experiments; fold-mean primary RMSE):

| Method | v1 operator, pre-v2 exclusion | v1 operator, v2 exclusion | v2 operator, v2 exclusion |
|---|---:|---:|---:|
| persistence | 638.1 | 638.1 | 638.1 |
| offline (operator) | 822.0 | 822.0 | 821.1 |
| EnKF state | 848.9 | 850.3 | 849.3 |
| EnKF state + parameters | 906.1 | 871.1 | 991.7 |
| POD-EnKF reduced | 739.9 | 854.2 | 952.2 |
| frame-insertion twin | 673.2 | 901.4 | 1046.1 |

The middle column isolates the exclusion fix: the v1 bundle carries its own coordinates, so
the grid change does not affect it. Forecast-only methods are unchanged. Every
parameter-updating method moves by 4–34 % when one experiment is removed from the POD basis
(noise level 141.3/140.9 → 141.0), and by a further 12–16 % after retraining to an operator
whose direct forecasts are the same to ±1.

The historical operator-twin numbers were partly a product of the leak. More importantly,
parameter assimilation through this operator is unstable, consistent with its wrong parameter
sensitivity. With or without the fix, every operator-backed method is worse than persistence
(638.1) and far worse than the finite-difference offline model (325.7 over all 8 folds).

## 5. Previous results that are no longer directly comparable

- **Calibration.** "Conformal calibration brings coverage to 90 %" (README, report §4.7) used
  pixel-pooled scores. It is an empirical pixel coverage, not a distribution-free 90 %
  guarantee, and is superseded by §4.4.
- **Lengths and diffusivities.** Fitted diffusivities and every length in µm from before v2
  (front errors, report §4.13) are 1.35 % and 0.67 % high respectively. RMSE values are
  unaffected.
- **Discrepancy correction.** The historical geometry-conditioned result (310.3) was chosen
  post hoc. Its v2 counterpart (310.1) was selected by nested validation.
- **Operator-backed twin.** Historical operator-twin results (`twin_operator_loo.json`) used a
  POD basis and noise level that included the other test experiment.
- **Twin + correction.** Historical twin + correction results (`twin_discrepancy.json`, report
  §4.12) still carry the in-sample prior and inner-selection leakage, and are not re-evaluated
  here.

## 6. Validation

All commands were run on branch `research/phase-1-protocol-corrections`. Experiments ran on
code commit `32acb5b` (`83bee7b` for the discrepancy run; the discrepancy code is identical in
both). Hardware: 2 CPU cores, no GPU.

| Command | Exit | Time | Output |
|---|---|---|---|
| `python scripts/evaluate_discrepancy.py` | 0 | 297 s | `v2/discrepancy_nested.json` |
| `python scripts/run_digital_twin.py --out reports/experiments/v2/twin_fd_loo.json` | 0 | 207 s | 8 folds |
| `python scripts/conformal_calibration.py` | 0 | 122 s | `v2/conformal_twin.json` |
| `python scripts/train_operator.py --tag fold_2_7_v2` | 0 | 722 s | `checkpoints/operator_fold_2_7_v2.pkl` (untracked), training record |
| `python scripts/evaluate_operator.py --tag fold_2_7_v2` | 0 | 6 s | `operator_eval_fold_2_7_v2.json` |
| `python scripts/run_digital_twin.py --forecaster operator --checkpoint checkpoints/operator_fold_2_7_v2.pkl --out reports/experiments/v2/twin_operator_loo.json` | 0 | 49 s | 2 folds |
| `python scripts/run_digital_twin.py --forecaster operator --checkpoint checkpoints/operator_fold_2_7.pkl --out reports/experiments/v2/twin_operator_loo_v1checkpoint.json` | 0 | 52 s | attribution run |
| `python scripts/summarize_protocol_v2.py` | 0 | <5 s | `v2/*summary*.csv`, `v2/twin_per_fold.csv` |
| `pytest -q` | 0 | 41 s | 72 passed, 0 skipped (raw data present) |
| `pytest -q tests/test_protocol.py tests/test_calibration.py tests/test_discrepancy.py tests/test_mdck_loader.py` with `data/raw/mdck` hidden | 0 | 3 s | 19 passed, 10 skipped: the pre-existing loader tests that need the `.mat` files; all 15 new tests ran |
| `ruff check .` | 0 | — | clean |

New tests (15):

- `test_mdck_loader.py`: 4 grid tests
- `test_protocol.py`: 5 fold-exclusion tests
- `test_discrepancy.py`: 3 cross-fitting and scale tests
- `test_calibration.py`: 3 calibration tests

Synthetic tests (protocol, calibration, grid) are separate from the full-data experiments
above. No experiment was skipped for lack of data, and no CI ran.

## 7. Reproduction

```bash
git checkout research/phase-1-protocol-corrections
pip install -e ".[dev]"
python scripts/download_datasets.py mdck
pytest -q && ruff check .
export PYTHONPATH=src:scripts
python scripts/evaluate_discrepancy.py                    # ~5 min
python scripts/run_digital_twin.py --out reports/experiments/v2/twin_fd_loo.json
python scripts/conformal_calibration.py
python scripts/train_operator.py --tag fold_2_7_v2         # ~13 min
python scripts/evaluate_operator.py --tag fold_2_7_v2
python scripts/run_digital_twin.py --forecaster operator \
    --checkpoint checkpoints/operator_fold_2_7_v2.pkl \
    --out reports/experiments/v2/twin_operator_loo.json
python scripts/summarize_protocol_v2.py
```

## 8. Proposed CI (not added in this phase)

A single GitHub Actions job on `ubuntu-latest`, Python 3.13:

1. `pip install -e ".[dev]"`, then `ruff check .` and `pytest -q`.
2. Tests that need raw data skip when the files are absent. The new protocol, grid and
   calibration tests need no data.
3. Optionally cache the 9 MB MDCK files with `actions/cache`, keyed on
   `data/manifests/checksums.json`, so the data-dependent tests also run.

## 9. Unresolved issues

- Twin + discrepancy (`evaluate_twin_discrepancy.py`) needs the same nesting (Phase 2/3).
- Twin hyperparameters lack inner validation (Phase 4).
- Residual-sampling seed sensitivity of the correction is untested; there was one seed
  (Phase 3).
- The pooled ridge penalty sits at the grid edge (Phase 3).
- Calibration exchangeability is doubtful (experiment 3); a level above 0.875 needs more
  experiments.
- The interstitial-flow and PREDICT-GBM files lack checksum entries.
- No CI.
