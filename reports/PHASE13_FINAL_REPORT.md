# Phase 13 — Final Data-Adaptive Track B Digital Twin Report

**Scope:** MV3 melanoma spheroids in 2.4 mg/mL collagen  
**Dataset:** 4TU DOI [10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c](https://doi.org/10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c)  
**Evaluated implementation commit:** `d8085187c3c883fab8eeef955d131cd99aadb8cb`  
**Completed GitHub Actions run:** [50494650612](https://github.com/sooofi2004/Adaptive-Cell-Digital-Twin/actions/runs/50494650612)  
**Current branch head when this report was finalized:** `33a5c0468111b5c84c05417f006ce3ad092ea36f`  
**Artifact:** `phase13-mv3-digital-twin-results` (includes per-spheroid/per-origin parameter CSV)

The evaluated snapshot includes the UI replay-efficiency improvement. The only commit after that successful evaluation adds this report and updates workflow triggering; it does not modify the Track B estimator or benchmark/evaluation code.

---

## 1. Executive conclusion

Phase 13 materially improves the scientific integrity and usability of Track B:

- Inner calibration priors are cross-fitted: a calibration spheroid is excluded from the prior used to predict its own residual.
- Horizon-specific model-discrepancy estimates are also cross-fitted by excluding each spheroid from the discrepancy scale used to score itself.
- Finite-sample conformal logic refuses to claim a distribution-free 90% guarantee when the number of independent calibration spheroids is inadequate.
- Phenotype-transition detection distinguishes persistent core collapse from a transient single-frame dip.
- Track B's primary application now uses the sequential CSIDT inference engine and displays parameter status, local uncertainty, sequential updates, and forecasts.
- The application also shows the best validated forecast baseline rather than silently presenting the weaker sequential forecast as the primary prediction.
- Parameter estimates and diagnostics are exported at every held-out spheroid/origin.

**The sequential CSIDT has not earned promotion as the primary forecaster.** On the real held-out dataset its spheroid-mean RMSE is 0.4165, compared with 0.2885 for `repo_decelerating`. The latter remains the deployment forecast engine. CSIDT remains useful as a sequential phenotype/parameter inference prototype, but its forecasting performance and predictive uncertainty need further work.

No causal treatment effects, physical pixel calibration, clinical claims, or validated disintegration-rate estimates are established.

---

## 2. Raw-data provenance and QC

The Phase 13 run downloaded and checksum-verified the raw MV3 archive.

| Item | Result |
|---|---:|
| Archive size | 851,860,211 bytes |
| Archive MD5 | `2eb521e1c24563650d8e588c68fb797a` |
| Extracted items | 485 |
| Image series audited | 17 |
| Usable series | 15 |
| Excluded series | 2 |
| Frames per full series | 26 hourly frames |
| Image dimensions | 512 × 512 |
| Physical pixel calibration | Unknown |

Usable series comprised five control, five MMP-inhibitor, and five TGF-β spheroids. The two excluded series were MMP-inhibitor segmentation failures.

| QC class | Series |
|---|---:|
| Valid | 9 |
| Possible biological disintegration | 4 |
| Out-of-field / edge clipping | 2 |
| Segmentation failure | 2 |

The four possible biological-disintegration series are not equivalent to four independently confirmed biological events. QC remains an image-derived classification; the synthetic five-scenario QC test is not a substitute for independent human annotation of the complete biological image set.

The observable is image-derived texture/core radius in pixels, not cell density. No physical length or velocity conversion is made.

---

## 3. Parameter estimation

The sequential twin estimates effective phenotype parameters from the normalized core-radius trajectory. The current model family includes onset-linear and onset-decelerating expansion and a conditional post-peak contraction regime.

The principal expansion parameters are:

- (v_0): effective initial expansion rate, in (h^{-1});
- (t_0): effective onset delay, in hours;
- (	au_{dec}): expansion deceleration time, in hours;
- (t_{10}): derived time for normalized core radius to reach 1.10, with explicit censoring status.

The conditional contraction parameters are (t_{dis}), (k_{dis}), and (
ho_{floor}). They are not reported as data-identified when the post-event trajectory does not contain enough information to estimate them.

### 3.1 Identifiability across sequential origins

Across 60 spheroid/origin evaluations:

| Diagnostic | Rate |
|---|---:|
| (v_0) data-identifiable | 98.3% |
| (	au_{dec}) data-identifiable | 83.3% |
| (	au_{dec}) prior-supported only | 16.7% |
| Disintegration rate data-identifiable | 0.0% |
| (t_{10}) right-censored | 0.0% |
| Disintegrating regime activated | 5.0% |

A disintegration regime was activated in three of the 60 origin evaluations, corresponding to two distinct TGF-β spheroids at their later origins. Neither spheroid's disintegration rate was identifiable. Detection of a sustained change in regime is not evidence that the exponential decay rate or residual floor is known.

### 3.2 Last-origin condition summaries

The table below reports descriptive medians and ranges among five spheroids per condition, using each spheroid's latest recorded origin. These are exploratory effective-phenotype estimates, not ground-truth parameter recovery and not causal treatment effects.

| Condition | (v_0) median (range), (h^{-1}) | (t_0) median (range), h | (	au_{dec}) median (range), h |
|---|---:|---:|---:|
| Control | 0.124 (0.066–0.142) | 0.830 (0.604–1.065) | 10.119 (5.888–11.424) |
| MMP inhibitor | 0.073 (0.034–0.086) | 0.961 (0.540–1.720) | 9.351 (6.625–11.277) |
| TGF-β | 0.255 (0.139–0.397) | 0.706 (0.032–1.611) | 2.692 (1.498–12.479) |

There are only five usable spheroids in each arm and no verified independent batch identifiers. The summaries describe this dataset and must not be interpreted as causal estimates of treatment effects.

### 3.3 Parameter-level outputs

The run produced 60 rows in `parameter_estimates_by_spheroid.csv`, one for every usable spheroid at each of the four registered forecast origins. Fields include:

- fitted (v_0), (t_0), (	au_{dec}), and derived (t_{10});
- local parameter standard deviations and correlations;
- condition number and boundary-hit flag;
- selected expansion/phenotype regime;
- transition time, (k_{dis}), (
ho_{floor}), and disintegration uncertainty where applicable;
- data-identifiability and prior-support flags.

The CSV is an output artifact, not a claim that every reported point estimate is independently validated.

---

## 4. Synthetic parameter recovery

The synthetic recovery suite contains 30 trajectory fits across linear, decelerating, no-invasion, late-onset, irregular-sampling, missing-frame, high-noise, core-disintegration, misspecification, and non-identifiable scenarios.

| Diagnostic | Result |
|---|---:|
| Linear identifiable (v_0) RMSE | 0.000668 (h^{-1}) |
| Linear identifiable 95% interval coverage | 100% |
| Decelerating identifiable (v_0) RMSE | 0.001589 (h^{-1}) |
| Decelerating (	au) identifiability rate | 100% |
| Irregular-sampling (v_0) RMSE | 0.000499 (h^{-1}) |
| Missing-frame (v_0) RMSE | 0.005893 (h^{-1}) |
| No-invasion (t_{10}) censoring rate | 100% |
| Non-identifiable scenario correctly flagged | 100% |
| Synthetic core-disintegration regime detected | 100% |
| Future-data leakage invariance | Passed |

These results support recovery of the tested synthetic (v_0) parameters and the tested identifiability flags. They do not prove that the real-data parameter estimates equal unknown biological ground truth.

One important weakness remains: the sequential synthetic forecast RMSE was 0.7435 and raw 90% coverage was 59.9% across the mixed synthetic scenarios. The estimator's ability to recover selected parameters is not equivalent to reliable forecasting under all regimes.

---

## 5. Real-data held-out forecast comparison

The evaluation used leave-one-spheroid-out outer validation, with chronological forecast origins and matched baselines.

Lower RMSE is better.

| Method | Spheroid-mean RMSE | Short RMSE (1–4 h) | Long RMSE (5–9 h) |
|---|---:|---:|---:|
| `repo_decelerating` | **0.2885** | **0.1966** | **0.3852** |
| `repo_diffusive` | 0.3002 | 0.1979 | 0.3886 |
| `repo_constant` | 0.3466 | 0.2000 | 0.3992 |
| `pooled_condition_prior` | 0.3933 | 0.3785 | 0.4806 |
| `sequential_csidt` | 0.4165 | 0.2098 | 0.4487 |
| `persistence` | 0.4161 | 0.2114 | 0.4176 |
| `onset_decelerating` | 0.7845 | 0.2400 | 0.5871 |
| `hybrid_regime` | 0.8048 | 0.2396 | 0.5934 |
| `onset_linear` | 0.9273 | 0.3123 | 0.7826 |
| `linear_last_window` | 0.8140 | 0.2783 | 0.7332 |

Sequential CSIDT has approximately 44.3% higher spheroid-mean RMSE than the strongest baseline. It is also worse on both aggregate short and long forecast horizons. The late origin shows a small relative improvement, but that does not change the overall promotion decision.

| Promotion criterion | Result |
|---|---|
| Better RMSE than strongest baseline | No |
| Adequate independent 90% calibration units | No |
| Synthetic (v_0)/identifiability recovery checks | Passed |
| Promoted | **No** |
| Default forecast engine | `repo_decelerating` |

This is a deliberate scientific decision: keep the better validated forecast engine as default while retaining CSIDT for sequential parameter/state inference and comparison.

---

## 6. Uncertainty and calibration

Cross-fitting is now applied both to the condition prior and the horizon-specific model-discrepancy estimate. For each calibration spheroid, its prior and discrepancy scale are estimated without that spheroid. The outer held-out spheroid remains excluded from training and calibration.

The final run reports:

| Quantity | Result |
|---|---:|
| Raw 90% interval coverage | 39.2% |
| Discrepancy-adjusted interval coverage | 90.9% |
| Mean conformal scale | 1.0 |
| Minimum calibration spheroids per fold | 4 |
| Folds meeting the registered 90% conformal requirement | 0 / all folds |
| All calibration priors cross-fitted | Yes |
| All calibration discrepancy scores cross-fitted | Yes |

The adjusted 90.9% empirical coverage is **not** a distribution-free 90% conformal guarantee. The finite-sample requirement is not met; no conformal scale is estimated from the undersized calibration set. The adjusted intervals include cross-fitted discrepancy variance only and must be described as discrepancy-adjusted, not conformally calibrated.

The application labels parameter covariance intervals as local Gaussian approximations and forecast intervals as raw model-based intervals. Neither label implies validated population-level coverage.

---

## 7. Track B application

The primary Track B page uses `CancerSpheroidTwin` for sequential state and parameter inference. Population priors are constructed from other quality-controlled spheroids of the same condition; the selected target spheroid is excluded.

The UI provides:

- selected spheroid and image QC information;
- core and extent observations;
- sequential parameter estimates and identifiability labels;
- local parameter uncertainty;
- sequential update history at registered origins;
- CSIDT posterior forecast and raw interval;
- the best validated `repo_decelerating` forecast alongside CSIDT;
- machine-readable JSON export with data provenance.

Because the real-data LOO comparison favours `repo_decelerating`, the application identifies that as the primary forecast engine. CSIDT's forecast remains visible for transparent comparison.

---

## 8. Validation and reproducibility

Completed GitHub Actions run: [50494412741](https://github.com/sooofi2004/Adaptive-Cell-Digital-Twin/actions/runs/50494412741)

All dedicated Phase 13 workflow steps passed:

1. Dependency installation.
2. Ruff lint.
3. MV3 raw-image download and MD5 verification.
4. Unit/integration tests including Streamlit AppTest.
5. Raw-image inventory audit.
6. Synthetic parameter recovery and real-data LOO evaluation.
7. Artifact upload.

The repository CI for the evaluated code also passed on Python 3.12 and 3.13 (203 passed, 12 skipped in each environment; the skipped tests are dataset/optional-dependency cases in the generic CI job). The dedicated Phase 13 workflow installed the application dependency and downloaded the MV3 raw archive, so its Streamlit AppTest and image-dependent evaluation ran rather than being skipped.

> Correction (Phase 16 audit): one of the two image-dependent AppTests,
> `tests/test_app.py::test_mv3_front_twin_runs_headless_on_real_images`, also needs the MDCK
> data, which that workflow did not download. That test was therefore skipped. The
> evaluation and its numbers are not affected.

The artifact contains:

- `synthetic_recovery.json`
- `real_evaluation.json`
- `real_evaluation_rows.csv`
- `parameter_estimates_by_spheroid.csv`
- raw-data audit outputs
- dataset download/checksum manifest

Reproduction:

```bash
pip install -e ".[dev,app,gbm]"
ruff check .
pytest -q -rs
python scripts/download_datasets.py a549_mv3
python scripts/audit_cancer_spheroid_data.py --out-dir reports/experiments/phase13/audit
python scripts/evaluate_cancer_spheroid_twin.py \
  --mode all \
  --config configs/phase13_final_twin.yaml \
  --out-dir reports/experiments/phase13
```

---

## 9. Remaining limitations and next scientific work

1. **Forecast gap:** sequential CSIDT still loses to `repo_decelerating` on the primary real-data RMSE. The sequential estimator must be improved using training-only evidence before it can become the default forecaster.
2. **Synthetic forecast robustness:** synthetic parameter recovery is encouraging for selected (v_0) cases, but sequential forecast error/coverage across mixed regimes is not yet adequate.
3. **Small biological sample:** five usable spheroids per condition are insufficient for a reliable distribution-free 90% calibration claim.
4. **Disintegration:** the event can be flagged in some trajectories, but its rate and floor are not data-identifiable.
5. **Observation uncertainty:** core/extent normalization shares the first-frame measurement. The induced covariance from the shared denominator deserves a dedicated measurement-model treatment; current local uncertainty should be interpreted with this limitation.
6. **Edge clipping:** the raw image QC identifies clipped series, but censored extent observations need further sensitivity analysis before extent is used as a strong quantitative likelihood contribution.
7. **Batch and causality:** experimental batch IDs are unknown; treatment comparisons remain observational associations only.
8. **Physical units:** no validated pixel-size metadata is available, so lengths remain in pixels.

## 10. Final decision

Phase 13 is a meaningful engineering and scientific-validation improvement, not a demonstrated predictive-model victory.

The recommended deployment configuration is:

- use CSIDT to update the effective phenotype state and estimate supported parameters sequentially;
- show data-identifiability and uncertainty status explicitly;
- use `repo_decelerating` as the primary future forecast engine until the sequential twin wins a matched held-out comparison;
- keep disintegration parameters unreported as data-identified;
- do not claim a calibrated 90% conformal interval or causal treatment effect.

The system is a stronger, more transparent research prototype. It is not yet a validated superior adaptive forecaster.
