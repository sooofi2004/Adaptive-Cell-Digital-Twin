# Phase 4: robustness of the discrepancy correction (Track A, MDCK)

Branch `research/phase-4-discrepancy-robustness`, stacked on
`research/phase-3-twin-robustness` (PR #12). The question is whether the nested correction is
stable and genuinely useful, or an artefact of one residual sample, one penalty grid or
one favourable split. The plan was fixed in `configs/phase4_discrepancy.yaml` before the
runs; the evaluation protocol is `configs/track_a_protocol.yaml`. All tables come from
`scripts/discrepancy_robustness.py --part summary`; the full set is in
`reports/experiments/phase4/tables.md`.

The correction is a ridge regression on local features of the forecast field:
u, u², the nondimensional Laplacian, the horizon h, and h·u, h·u², h·Laplacian. Its
candidate (none / pooled / geometry-conditioned) and penalty are chosen by nested
leave-one-experiment-out validation with cross-fitted residuals
(`digital_twin.nested`, Phases 1–2).

## 1. Multi-seed analysis, offline Fisher–KPP (5 residual-sampling seeds × 8 folds)

With the offline forecaster the only random element is which 150 pixels per residual
frame enter the training blocks. The five seeds' blocks are drawn from the same
forecasts, each with its own random stream (`nested.residual_block(extra_seeds=…)`).

| Seed | Uncorrected | Corrected (nested) | Change |
|---|---:|---:|---:|
| 0 | 325.7 | 310.1 | −15.6 |
| 1 | 325.7 | 310.0 | −15.7 |
| 2 | 325.7 | 310.1 | −15.6 |
| 3 | 325.7 | 310.2 | −15.5 |
| 4 | 325.7 | 310.2 | −15.5 |

Where the variability lies (change = corrected − uncorrected primary RMSE, cells mm⁻²):

| Source | SD |
|---|---:|
| seeds (fold-mean change) | 0.07 |
| seeds (within a fold, mean over folds) | 0.16 |
| forecast origins (mean change per origin) | 3.5 |
| experiments (seed-mean change per fold) | 17.0 |

- **Improvement across units.** The correction improves every fold in every seed (40 of 40
  fold–seed pairs).
- **Per-fold size.** The per-fold change ranges from −4.2 (experiment 7) to −55.0
  (experiment 6), so between-experiment variability dominates. Circular experiments gain
  more (−25 on average) than triangular ones (−6).
- **Selection stability.** The geometry-conditioned candidate is selected in all 40 cases.

Change by forecast horizon (all folds, seeds and origins):

| Horizon | ≤ 2 h | 2–4 h | 4–8 h | 8–12 h | 12–16 h | 16–24 h |
|---|---:|---:|---:|---:|---:|---:|
| mean change | +2.8 | −3.1 | −9.5 | −16.0 | −23.5 | −34.7 |
| SD | 6.6 | 12.8 | 23.3 | 32.6 | 36.1 | 49.4 |

The correction slightly hurts the first two hours and helps increasingly after that.

## 2. Regularisation and numerical conditioning

- **Grid widened.** In Phases 1–2 the pooled penalty sat at the old lower edge (10⁻⁴) in 6 of
  8 folds. The grid now runs from 0 (ordinary least squares) to 10³.
  - Pooled: λ = 0 in 24 of 40 fold–seed cases, 10⁻³ in 10, other small values in the rest.
    The pooled model, fitted on all seven training experiments (~540 000 rows), prefers no
    shrinkage. The lower edge is now a meaningful end of the range, not an unexplored region.
  - Geometry-conditioned (the model actually selected): λ = 0.01 in 38 of 40, 0.001 in 2.
    Interior, and stable across seeds and folds.
- **Coefficients of the selected model** (standardised features; mean over folds and seeds;
  target in units of 10⁴ cells mm⁻²):

| Feature | Mean | SD within fold, over seeds | SD across folds | Sign over 8 folds |
|---|---:|---:|---:|---|
| u | 0.0046 | 0.0006 | 0.0019 | 8+ / 0− |
| u² | −0.0058 | 0.0007 | 0.0062 | 2+ / 6− |
| Laplacian | −0.0002 | 0.0001 | 0.0003 | 4+ / 4− |
| h | −0.0010 | <0.0001 | 0.0001 | 0+ / 8− |
| h·u | 0.0052 | 0.0004 | 0.0016 | 8+ / 0− |
| h·u² | 0.0001 | 0.0005 | 0.0052 | 4+ / 4− |
| h·Laplacian | 0.0018 | 0.0001 | 0.0011 | 8+ / 0− |

  Seeds barely move the coefficients. Four of the seven keep their sign in every fold: u,
  h, h·u and h·Laplacian. Those carry the systematic part:
  - a density-dependent growth bias that increases with horizon;
  - a negative offset with horizon in near-empty regions (h·(1, u, …));
  - a horizon-dependent front correction.

  The others flip sign between folds, so they are not identified separately from their
  neighbours.

- **Conditioning of the training design** (standardised features, the rows the correction
  is fitted on; `design_conditioning.json`).
  - The condition number is 37–38 in every fold (36–37 with twin forecasts). That is
    moderate, not ill-conditioned.
  - It comes from two nearly collinear pairs: u with u² (correlation 0.98), and h·u with
    h·u² (0.99).
  - Exactly the second member of each pair, u² and h·u², is the coefficient that changes
    sign between folds. The fit can trade one against the other.
  - A small ridge penalty (λ = 0.01) is enough to stabilise the prediction. It is not
    enough to give those two coefficients a meaning of their own.

## 3. Feature subsets (offline, seed 0, each with its own nested selection)

| Feature set | Corrected | Change | Improved / worsened |
|---|---:|---:|---|
| full (7) | 310.1 | −15.6 | 8 / 0 |
| no curvature (u, u², h, h·u, h·u²) | 310.8 | −14.8 | 8 / 0 |
| no horizon (u, u², Laplacian) | 314.0 | −11.6 | 8 / 0 |
| density only (u, u²) | 314.4 | −11.3 | 8 / 0 |
| horizon only (h) | 317.4 | −8.3 | 7 / 1 |

- **Feature contributions.** Curvature terms add little (0.7). A correction depending only on
  the forecast density gets three quarters of the gain. A pure horizon-dependent offset gets
  half.
- **Nature of the misfit.** The systematic Fisher–KPP misfit is mostly a density-dependent
  growth error that accumulates with time, not a front-shape error.
- **Model size.** Seven coefficients against seven training experiments: the model has fewer
  parameters than independent experiments. Its pixel rows are numerous but strongly
  correlated, so the effective sample size is far smaller than the row count suggests.

## 4. Behaviour outside the training time window (offline)

The seed-0 selected correction was refitted on residual rows with horizon ≤ 8 h only, and
scored on the held-out experiments' horizons beyond 8 h (`offline_extrapolation.csv`):

| Test horizons | Uncorrected | Full-window correction | Correction trained on ≤ 8 h |
|---|---:|---:|---:|
| ≤ 8 h | 269 | 264 | 263 |
| > 8 h | 376 | 352 | 366 |

Beyond 8 h, the short-window correction is better than no correction in only 3 of 8 folds,
and 14 cells mm⁻² worse than the full-window correction on average. The correction does
not extrapolate reliably in time. Its long-horizon benefit comes from having seen
long-horizon residuals of other experiments, which the protocol allows because they are
training experiments. It should not be used beyond the horizons it was trained on.

## 5. Structure of the residuals (outer test forecasts, seed 0; `residual_structure.csv`)

Means over folds and origins. "Lag-1" is the correlation between neighbouring pixels
(spatial) or consecutive frames (temporal) of the forecast error.

| Forecaster | Correction | Spatial lag-1 | Temporal lag-1 | Mean bias | RMS error | RMS of the correction | Spatial lag-1 of the correction |
|---|---|---:|---:|---:|---:|---:|---:|
| offline | none | 0.44 | 0.87 | +42.8 | 334 | — | — |
| offline | nested | 0.42 | 0.86 | −0.05 | 316 | 110 | 0.97 |
| improved twin | none | 0.44 | 0.87 | +14.1 | 334 | — | — |
| improved twin | nested | 0.42 | 0.86 | −1.85 | 317 | 108 | 0.96 |

- **What the correction removes.** It removes the mean bias almost entirely, and lowers the
  RMS error by about 5 %. It is a smooth field (lag-1 0.96–0.97), as a function of local
  density and horizon should be.
- **What it leaves.** The remaining errors are still strongly correlated in space (0.42) and
  even more in time (0.86).
  - Most of the error is structured, not noise. The density-and-horizon features do not
    describe it; front position and shape errors would need other features or a better
    model.
  - Consecutive frames from one origin and neighbouring pixels are far from independent.
    The ~540 000 training rows carry much less information than their number suggests.
  - Ridge penalties chosen by cross-validation over experiments, as here, remain valid. Any
    pixel-level standard error or interval from the regression would not. None is
    reported.
  - This is also why calibration (Phase 1–2) is done per experiment, not per pixel.

## 6. The correction with the improved twin as forecaster (5 seeds × 8 folds)

The forecasts are the improved twin of Phase 3 (seed 0 ensemble; the settings were selected
per fold on the inner experiments). The five residual-sampling seeds were drawn from the
same forecasts (`phase4/twin_seeds/`).

| Seed | Uncorrected | Corrected (nested) | Change |
|---|---:|---:|---:|
| 0 | 325.5 | 311.6 | −14.0 |
| 1–4 | 325.5 | 311.5–311.9 | −14.0 to −13.7 |

- **Stability.** As stable as with the offline forecaster:
  - SD over seeds of the fold-mean change: 0.14;
  - SD over folds: 14.2;
  - improvement in all 40 fold–seed pairs;
  - the geometry-conditioned model selected in all 40, with interior penalties (λ =
    0.001–0.1; pooled λ = 0 in only 5 of 40 cases).
- **Same horizon profile.** +3.5 in the first 2 h, −34.7 at 16–24 h.
- **The correction depends on the forecaster.** With twin forecasts, the Laplacian and
  h·Laplacian coefficients have the opposite sign to the offline case, consistently over
  folds:
  - Laplacian: 8+/0− against 4+/4−;
  - h·Laplacian: 0+/8− against 8+/0−.

  The twin's ensemble mean is smoother than a single solver run, so the curvature
  correction compensates for something different. The coefficients describe the misfit
  of a particular forecaster. They are not a physical law, and must not be transferred
  between forecasters.
- **No gain over offline.** The corrected twin (311.6) is no better than the corrected
  offline model (310.1). That is the same conclusion as Phase 3, now shown to be insensitive
  to the residual sample.

## 7. Conclusions

1. **The correction is robust where it matters.** Across five residual samples:
   - the gain changes by less than 0.2 cells mm⁻²;
   - the selected candidate never changes;
   - the selected penalty is interior;
   - every held-out experiment improves, with both forecasters.

   The Phase 2 headline (310.1 vs 325.7) is not an artefact of one residual sample or of
   the old penalty grid.
2. **The size of the gain depends on the experiment, not on chance.** It ranges from −4 to
   −55 per experiment (SD 17). The circular experiments, and experiment 6 especially,
   account for most of it.
3. **What the correction is.** It is mostly a density-dependent growth correction that
   grows with horizon. It costs a little accuracy in the first 2 h.
4. **What it cannot do.**
   - It does not extrapolate beyond the horizons it was trained on (§4).
   - It removes bias, not the spatially and temporally correlated error (§5).
5. **Interpretation.** Only the signs of u, h, h·u and h·Laplacian (offline) are stable
   across folds, and those signs depend on the forecaster (§6). The coefficients should be
   read as a description of model misfit, not as a missing physical term.

## 8. Limitations

- **Number of experiments.** Eight experiments (four per geometry), so the
  between-experiment results are descriptive.
- **What the seeds vary.** They vary only the residual pixel sample. Forecasts, folds and
  origins are fixed. With the twin, the ensemble seed is fixed at 0 (its effect is in
  Phase 3: SD 8.8 for the uncorrected twin).
- **Single seed for some parts.** Feature subsets, extrapolation and residual structure use
  seed 0 only, justified by the seed SD of 0.07–0.14.
- **The extrapolation test.** It is a single split of the horizon range (8 h).
- **Not tested.** Correction features beyond the seven pre-specified ones, and other model
  classes (e.g. tree ensembles), were not tried. With eight experiments, a more flexible
  correction would be hard to select without overfitting.

## 9. Reproduce

```bash
export PYTHONPATH=src
C=~/.cache/adt_phase2
python scripts/discrepancy_robustness.py --part seeds --forecaster offline --cache-dir $C  # 1 488 s
python scripts/discrepancy_robustness.py --part features --cache-dir $C                     #   600 s
python scripts/discrepancy_robustness.py --part extrapolation --cache-dir $C                #    28 s
python scripts/discrepancy_robustness.py --part seeds --forecaster twin --cache-dir $C     #   740 s
python scripts/discrepancy_robustness.py --part structure --cache-dir $C                    #   214 s
python scripts/discrepancy_robustness.py --part summary                                     # tables.md
```

- **Forecaster dependency.** The twin parts need the Phase 3 search results
  (`reports/experiments/phase3/twin_search`). They reuse the forecasts and residual blocks
  cached by `scripts/phase3_twin_corrected.py`; without the cache, they recompute them.
- **Commits.** The offline parts ran at `0bbdac7` and the twin seeds at `3ec3430`. Both
  are pre-rebase SHAs of this branch, with the same content as `616af4e` and `0fde9c7`.
  The structure part ran at `a9972a1`. The code paths are the same throughout: rebasing
  onto the final Phase 3 branch added only Phase 3's reports and results, and the one fix
  was to the structure loop, which had failed before producing any output.
- **Configuration:** `configs/phase4_discrepancy.yaml` (fixed before the runs),
  `configs/track_a_protocol.yaml`.
- **Hardware:** 2-core Intel Xeon at 2.1 GHz, no GPU.
