# Phase 2: trustworthy Track A baseline and nested evaluation framework

Branch `research/phase-2-evaluation-framework`, stacked on
`research/phase-1-protocol-corrections` (PR #10, not yet merged). Scope:

- one reproducible evaluation entry point;
- a pre-specified protocol;
- nested experiment-level selection;
- all nine specified baselines.

No hyperparameter tuning of the physics, twin or operator models, and no change of PDE
or architecture: those are Phases 3–5.

## 1. What was built

| Component | Purpose |
|---|---|
| `configs/track_a_protocol.yaml` | Fixes origins, horizons, primary and secondary metrics, aggregation, folds, ensemble seeds, the correction's candidate space, and the operator block. Committed (`484aef5`) before any Phase 2 result existed |
| `scripts/evaluate_track_a.py` | Single entry point: `--part loo`, `--part operator`, `--part summary`. One JSON file per fold, written as soon as the fold finishes; runs resume; residual blocks are cached on disk |
| `src/digital_twin/nested.py` | Nested, cross-fitted correction for any forecaster (`OfflineForecaster`, `TwinForecaster`). Generalises Phase 1 to held-out sets, so the operator block withholds both of its test experiments from the inner loop too |
| `experiments.score_point` | One scoring function (RMSE, MAE, relative L2, front distance) used by every method |
| `config.fold_setup(..., fits=)` | Reuses per-experiment fits; each fit uses only its own experiment's frames |
| `scripts/evaluate_discrepancy.py` | Now a thin wrapper over `nested.py`. It reproduces the Phase 1 results exactly: maximum difference 0, identical selections |
| `tests/test_nested.py` | Data-flow tests with a recording forecaster: every forecast excludes its own experiment and every held-out one; validation and block exclusion sets; systematic bias is corrected; "none" equals the raw forecast |

One fix after the protocol commit: YAML 1.1 read the largest penalty, written `1.0e3`, as a
string. It is now written `1000.0` (`6e03165`). The failed launch wrote no results. The
intended grid is unchanged.

## 2. Protocol (pre-specified)

- **Outer loop.** Leave one experiment out, over all eight experiments. A withheld experiment
  never enters the parameter prior, POD, noise level, residual generation, ridge fitting,
  feature standardisation, model selection or calibration.
- **Forecasts.** Origins at frames 6, 12, 24, 36 and 48 (2, 4, 8, 12, 16 h). Every origin is
  forecast to the last frame, and all 50 × 50 pixels are scored.
- **Primary metric.** Per held-out experiment: the mean over origins of the mean RMSE
  (cells mm⁻²) over the remaining horizons. Experiments are weighted equally; we report the
  mean, the median and every fold.
- **Secondary metrics.** MAE, relative L2 and front distance (µm at 1000 cells mm⁻²), with
  the same aggregation.
- **Seeds.** Ensemble methods are run with seeds 0, 1, 2. Their fold value is the mean over
  seeds, and "seed SD" is the SD across seeds of the fold-mean primary metric. Twin +
  correction uses seed 0 only, for cost.
- **Correction candidates.** No correction; pooled ridge; geometry-conditioned ridge, each
  ridge with λ ∈ {1e-4, …, 1e3}. 150 sampled pixels per residual frame, sampling seed 0,
  residual origins every 6 frames. The candidate is chosen by nested inner validation on the
  primary metric.
- **Fixed settings.** Twin and operator settings are fixed from `configs/mdck.yaml`. They
  were set during development and have no inner validation (Phase 4/5).
- **Operator block.** The DeepONets were trained without experiments 2 and 7, so a separate
  block withholds both from every method it compares. Its claims are limited to those two
  experiments and one training seed.

## 3. Results, leave-one-experiment-out (8 folds)

All comparisons are descriptive. With eight experiments, no significance test is made.

| Model | Protocol | Mean RMSE | Median fold RMSE | Folds | Seeds | Seed SD | MAE | rel. L2 | Front error (µm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| persistence | P2 | 659.6 | 664.5 | 8 | — | — | 409.4 | 0.419 | 200.9 |
| offline Fisher–KPP | P2 | 325.7 | 319.7 | 8 | — | — | 205.6 | 0.211 | 57.6 |
| **offline + nested correction** | P2 | **310.1** | 312.1 | 8 | — | — | **197.2** | **0.203** | **56.3** |
| state-only EnKF | P2 | 610.9 | 615.0 | 8 | 3 | 47.6 | 518.1 | 0.399 | 232.9 |
| state + parameter EnKF | P2 | 486.0 | 489.8 | 8 | 3 | 9.7 | 362.1 | 0.313 | 140.4 |
| frame-insertion twin | P2 | 355.3 | 348.6 | 8 | 3 | 2.1 | 228.7 | 0.230 | 73.9 |
| twin + nested correction | P2 | 347.5 | 344.2 | 8 | 1 | — | 225.4 | 0.225 | 71.5 |
| POD-EnKF reduced (reference) | P2 | 492.2 | 484.1 | 8 | 3 | 2.6 | 338.0 | 0.320 | 135.8 |

Per-fold primary RMSE (`phase2/loo/per_fold_rmse.csv`):

| Exp. | Geometry | Persistence | Offline | Offline + corr. | Twin | Twin + corr. |
|---|---|---:|---:|---:|---:|---:|
| 1 | circular | 720.2 | 353.1 | 330.5 | 390.8 | 376.7 |
| 2 | circular | 707.2 | 336.4 | 326.1 | 354.0 | 346.8 |
| 3 | triangular | 621.8 | 303.0 | 298.2 | 342.4 | 331.5 |
| 4 | triangular | 621.7 | 302.1 | 295.9 | 343.3 | 341.6 |
| 5 | circular | 725.8 | 350.1 | 338.2 | 411.6 | 402.2 |
| 6 | circular | 741.5 | 388.4 | 333.4 | 368.0 | 364.0 |
| 7 | triangular | 569.0 | 290.3 | 286.2 | 304.7 | 302.1 |
| 8 | triangular | 569.3 | 282.0 | 272.4 | 327.4 | 315.1 |

Paired fold-level differences in primary RMSE:

| Comparison | Mean change | Relative | Median change | Improved / worsened |
|---|---:|---:|---:|---|
| offline + correction vs offline | −15.6 | −4.8 % | −10.0 | 8 / 0 |
| twin vs offline | +29.6 | +9.1 % | +38.6 | 1 / 7 |
| twin + correction vs offline | +21.8 | +6.7 % | +26.1 | 1 / 7 |
| twin + correction vs offline + correction | +37.4 | +12.1 % | +38.0 | 0 / 8 |
| twin + correction vs twin (same seed and machinery) | −8.1 | −2.3 % | — | 7 / 1 |
| state + parameter EnKF vs offline | +160.3 | +49.2 % | +157.2 | 0 / 8 |
| state-only EnKF vs offline | +285.2 | +87.6 % | +284.4 | 0 / 8 |

The only fold where the twin beats offline Fisher–KPP is experiment 6, the fold where the
pooled prior fits worst (offline 388.4). There, the correction alone does better still
(333.4).

By horizon (secondary view; mean over the origins that reach each horizon):

| Model | 1 h | 4 h | 8 h | 16 h |
|---|---:|---:|---:|---:|
| persistence | 232.0 | 412.0 | 628.3 | 1028.5 |
| offline Fisher–KPP | 196.2 | 275.8 | 329.8 | 391.3 |
| offline + correction | 199.4 | 271.0 | 316.3 | 362.9 |
| twin | 197.4 | 274.9 | 338.9 | 492.2 |
| twin + correction | 198.9 | 272.5 | 334.4 | 474.4 |

The twin matches the offline model up to 4 h and falls behind with horizon: 492 vs 391 at
16 h, consistent with parameters that drift as frames are assimilated. The correction costs
about 3 at 1 h and gains with horizon: −5 at 4 h, −13.5 at 8 h, −28 at 16 h.

**Nested selection.**
- **Offline correction.** Selected geometry-conditioned in 8/8 folds, with λ = 0.01 in 7 and
  0.001 in 1. It won 5–7 of 7 inner folds; pooled won the rest. The pooled λ sits at the grid
  edge (1e-4) in 6 folds.
- **Twin correction.** Also geometry-conditioned in 8/8 folds, but its λ ranges from 1e-4 to
  1 across folds. "No correction" won one inner fold in 5 of 8 outer folds. The twin
  correction's selection is therefore less stable.

## 4. Operator block (experiments 2 and 7 withheld from every method)

| Model | Mean RMSE (2 folds) | Exp. 2 | Exp. 7 | Seeds | Front error (µm) |
|---|---:|---:|---:|---:|---:|
| persistence | 638.1 | 707.2 | 569.0 | — | 195.1 |
| offline Fisher–KPP | 311.9 | 334.0 | 289.8 | — | 58.1 |
| offline + nested correction | 306.2 | 326.5 | 285.8 | — | 57.4 |
| state-only EnKF | 627.6 | 591.5 | 663.8 | 3 | 251.6 |
| state + parameter EnKF | 430.0 | 449.7 | 410.4 | 3 | 112.9 |
| frame-insertion twin | 334.3 | 359.0 | 309.6 | 3 | 67.3 |
| twin + nested correction | 327.4 | 351.6 | 303.2 | 1 | 65.4 |
| data-only DeepONet | 556.5 | 609.7 | 503.4 | 1 | 137.3 |
| physics-informed DeepONet | 821.1 | 787.6 | 854.6 | 1 | 353.8 |

By horizon:

| Model | 1 h | 4 h | 8 h | 16 h |
|---|---:|---:|---:|---:|
| persistence | 227.9 | 397.9 | 604.5 | 995.2 |
| offline Fisher–KPP | 192.4 | 264.4 | 313.8 | 373.4 |
| data-only DeepONet | 468.2 | 480.2 | 526.8 | 642.1 |
| physics-informed DeepONet | 493.2 | 519.9 | 742.0 | 1429.4 |

- **Both operators are far worse than the solver at every horizon, and worse than
  persistence at 1–4 h.** The data-only operator beats persistence on the full-horizon
  primary metric only because persistence error grows faster with horizon. Its chained
  4 h blocks degrade more slowly than the physics-informed operator's.
- **The physics term does not help.** The physics-informed operator is worse than the
  data-only one at every horizon. The 2-fold block cannot support more than that.
- **The retrained data-only operator** (`operator_training_fold_2_7_nopde_v2.json`) is the
  protocol-v2 counterpart of the earlier ablation.

## 5. What the results say about the central objective

| Question | Answer on these data | Strength |
|---|---|---|
| Does online assimilation add value beyond offline Fisher–KPP? | No. The best assimilating method (frame-insertion twin) is worse in 7/8 folds and degrades with horizon; the other EnKF variants are worse in every fold | Consistent across folds and seeds; descriptive |
| Does a learned operator add value? | No. Both DeepONets are worse than the solver at every horizon on the two experiments where they can be tested | Two experiments, one seed |
| Does a discrepancy correction add value? | Yes, modestly: −15.6 (−4.8 %) on the offline model, 8/8 folds improved, selected by inner validation only; larger at longer horizons. It also improves the twin (7/8) but does not close the gap to offline + correction | One residual-sampling seed; 8 experiments; descriptive |

The strongest defensible Track A forecaster is offline Fisher–KPP with the nested
geometry-conditioned correction (310.1). Its margin over uncorrected Fisher–KPP is
consistent but small, and comes mainly from the circular experiments (−25.0 on circular vs
−6.1 on triangular folds).

## 6. Commands and exit codes

The protocol commit is `484aef5`. All results come from code at `6e03165`. The summary tables
were regenerated after the summary-only changes in the final commit of this branch. Hardware:
2 CPU cores.

| Command | Exit | Time |
|---|---|---|
| `python scripts/evaluate_discrepancy.py --out /tmp/disc_regress.json` (regression vs Phase 1) | 0 | 288 s; max difference 0 |
| `python scripts/evaluate_track_a.py --part loo --cache-dir ~/.cache/adt_phase2` | 0 | 663 s |
| `python scripts/train_operator.py --w-pde 0 --tag fold_2_7_nopde_v2` | 0 | 683 s |
| `python scripts/evaluate_track_a.py --part operator --cache-dir ~/.cache/adt_phase2` | 0 | 166 s |
| `python scripts/evaluate_track_a.py --part loo --twin-corrected --cache-dir ~/.cache/adt_phase2` | 0 | 2219 s |
| `python scripts/evaluate_track_a.py --part operator --twin-corrected --cache-dir ~/.cache/adt_phase2` | 0 | 342 s |
| `python scripts/evaluate_track_a.py --part summary` | 0 | 2 s |
| `pytest -q` | 0 | 76 passed, 0 skipped (raw data present) |
| `ruff check .` | 0 | clean |

The first launch (at `484aef5`) stopped on the YAML penalty parse. It exited 1 after 75 s
and wrote no fold files.

Outputs, all in `reports/experiments/phase2/`:
- `loo/fold_*.json`, `operator/fold_*.json`: every metric per origin and horizon, the nested
  selection diagnostics, the commit, and the training experiments of each fold;
- `*/per_fold*.csv`, `*/paired.csv`;
- `tables.md`.

## 7. Limitations and risks

- **Twin settings.** Inflation, jitter, prior SDs and POD rank were set during development
  while viewing outer results, with no inner validation. The twin is, if anything, favoured.
- **One seed for the corrections.** Each correction used one residual-sampling seed, and the
  twin correction one ensemble seed. Seed sensitivity is Phase 3.
- **Small geometry groups.** The geometry-conditioned models in circular folds are fitted on
  2–3 experiments.
- **Operator block.** Two experiments and one seed. The operators had no early stopping or
  validation-based checkpointing (Phase 5).
- **Not scored.** Uncertainty calibration of the twin is not part of this table (Phase 1
  §4.4). SSIM is not computed.
- **No CI.**

## 8. Reproduction

```bash
git checkout research/phase-2-evaluation-framework
export PYTHONPATH=src
python scripts/train_operator.py --tag fold_2_7_v2               # if checkpoints are absent
python scripts/train_operator.py --w-pde 0 --tag fold_2_7_nopde_v2
python scripts/evaluate_track_a.py --part loo --cache-dir ~/.cache/adt_phase2
python scripts/evaluate_track_a.py --part operator --cache-dir ~/.cache/adt_phase2
python scripts/evaluate_track_a.py --part loo --twin-corrected --cache-dir ~/.cache/adt_phase2
python scripts/evaluate_track_a.py --part operator --twin-corrected --cache-dir ~/.cache/adt_phase2
python scripts/evaluate_track_a.py --part summary
```
