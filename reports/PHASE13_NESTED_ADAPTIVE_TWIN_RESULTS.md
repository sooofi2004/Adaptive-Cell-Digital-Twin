# Phase 13 — Nested validation of the data-adaptive Track B digital twin

**Scope:** MV3 melanoma spheroids in 2.4 mg/mL collagen  
**Dataset DOI:** https://doi.org/10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c  
**Evaluated implementation commit:** \`8d33f6fb548c47607611571e1b6ce6e3aa650199\`  
**GitHub Actions run:** https://github.com/sooofi2004/Adaptive-Cell-Digital-Twin/actions/runs/50502831398  
**Branch:** \`research/final-data-adaptive-digital-twin\`  
**Pull request:** https://github.com/sooofi2004/Adaptive-Cell-Digital-Twin/pull/21

---

## 1. Executive conclusion

The Track B application now contains a sequential parameter-estimating decelerating-front twin and selects its prior strength and forecast blending weight using nested, training-only leave-one-spheroid-out validation.

The changes materially reduce the error of the raw adaptive forecast, but they do **not** establish a predictive improvement over the strongest existing baseline:

| Forecast method | Spheroid-mean normalized RMSE |
|---|---:|
| Persistence | 0.41607 |
| Constant-speed population front | 0.34664 |
| Diffusive population front | 0.30018 |
| **Decelerating population front** | **0.28852** |
| Raw adaptive decelerating twin | 0.31598 |
| Nested-selected adaptive blend | 0.28967 |

The nested-selected blend reduces the raw adaptive twin's RMSE by **8.3%** (0.31598 to 0.28967). It nevertheless remains 0.00015? No: its final RMSE is 0.00115 higher than the decelerating baseline, a relative difference of approximately 0.40%.

The paired spheroid-bootstrap 95% interval for:

\[
\mathrm{RMSE}_{\mathrm{nested\ blend}}-
\mathrm{RMSE}_{\mathrm{repo\ decelerating}}
\]

is:

\[
[-0.000985,\;0.004725].
\]

The interval includes zero, and the candidate's point estimate is slightly worse. Therefore:

- \`promoted = false\`;
- \`repo_decelerating\` remains the default forecast engine;
- the adaptive twin is retained for sequential parameter/state inference and transparent forecast comparison;
- no claim is made that the new twin is a superior forecaster.

This is the scientifically correct outcome for the current sample size. The model is not forced into promotion merely because it has more adaptive components.

---

## 2. Data and provenance

The dedicated workflow downloaded and checksum-verified the raw MV3 image archive before running the evaluation.

| Audit item | Result |
|---|---:|
| Archive size | 851,860,211 bytes |
| Archive MD5 | \`2eb521e1c24563650d8e588c68fb797a\` |
| Extracted items | 485 |
| Image series audited | 17 |
| Usable spheroids | 15 |
| Excluded segmentation-failure series | 2 |
| Frames per full series | 26 hourly frames |
| Image dimensions | 512 × 512 |
| Physical pixel calibration | Unknown |

The 15 usable spheroids comprise five control, five MMP-inhibitor, and five TGF-β spheroids.

QC classes across the 17 audited series:

| QC class | Number |
|---|---:|
| Valid | 9 |
| Possible biological disintegration | 4 |
| Out-of-field / edge clipping | 2 |
| Segmentation failure | 2 |

Possible biological disintegration is an image-derived QC classification, not independent human confirmation of four biological events. No physical µm/px calibration is available; reported radii remain in pixels. The effective normalized expansion rate is reported in h⁻¹, not as a physical cell velocity.

---

## 3. Mathematical model and estimation

The adaptive candidate uses the saturating decelerating-front law that was the strongest previous Track B baseline:

\[
\rho(t)=1+v_0\tau_{\mathrm{dec}}
\left(1-e^{-t/\tau_{\mathrm{dec}}}\right).
\]

The two fitted effective parameters are:

- \(v_0\): initial normalized expansion rate, h⁻¹;
- \(\tau_{\mathrm{dec}}\): characteristic deceleration time, h.

The image-space front rate \(c=R_0v_0\), in px/h, is derived rather than estimated as an independent parameter. It is not a physical velocity.

For each outer held-out spheroid, a population prior is built from quality-controlled spheroids of the same experimental condition only. The held-out spheroid is not used in prior fitting.

The target's prior is updated using only chronologically revealed core-radius observations. The normalized-radius measurement covariance includes the common uncertain initial-radius denominator:

\[
\Sigma_y \approx
\operatorname{diag}\left((\sigma_i/R_0)^2\right)
+(\sigma_0^2/R_0^2)yy^\top
+\sigma_{\min}^2 I.
\]

The estimator uses a bounded MAP/Laplace approximation and computes identifiability from the data-only Jacobian, separately from prior information. Parameter status is labelled as data-identified, prior-supported, or unidentifiable.

---

## 4. Nested training-only selection

The raw sequential estimator initially overreacted to some early target observations and forecast worse than the population decelerating model. Rather than tuning on the outer test spheroid, the final benchmark selects two hyperparameters inside each outer training fold:

1. **Prior temperature:** scales the population-prior covariance. Values below one strengthen the training prior and reduce the movement caused by noisy target prefixes.
2. **Adaptive forecast weight:** determines the proportion of the sequential posterior forecast in the final forecast blend.

The nested blend is:

\[
\hat\rho_{\mathrm{blend}}(t)=
\alpha\hat\rho_{\mathrm{sequential}}(t)
+(1-\alpha)\hat\rho_{\mathrm{population}}(t),
\qquad 0\leq\alpha\leq1.
\]

For each outer held-out spheroid:

1. The outer target is excluded from all training and selection.
2. Each remaining same-condition training spheroid is, in turn, used as an inner validation spheroid.
3. Its condition prior is fit using the other inner-training spheroids only.
4. The candidate twin reveals only the registered chronological prefix and forecasts the unrevealed future.
5. The mean spheroid-level inner-validation RMSE selects prior temperature and adaptive weight.
6. The chosen settings are applied to the outer held-out spheroid.

Registered candidate grid:

- prior temperatures: 0.25, 0.5, 1.0;
- adaptive weights: 0, 0.25, 0.5, 0.75, 1.0.

The outer test spheroid never enters this selection process. If the selected adaptive weight is zero, the population forecast is retained while the sequential parameter estimates remain available. This is a deliberate safeguard against noisy over-adaptation.

Selection frequencies across the 15 outer folds:

| Selected setting | Frequency |
|---|---:|
| Prior temperature 0.25 | 14 / 15 |
| Prior temperature 1.0 | 1 / 15 |
| Adaptive weight 0.0 | 12 / 15 |
| Adaptive weight 0.25 | 1 / 15 |
| Adaptive weight 0.5 | 2 / 15 |
| Adaptive weight 0.75 or 1.0 | 0 / 15 |

The data strongly favour a conservative prior and often favour the population forecast over the full sequential forecast. This is consistent with the earlier observation that aggressive target-specific updates can overpredict future expansion.

---

## 5. Real-data forecasting results

### Overall and horizon-specific performance

Lower RMSE is better.

| Method | Spheroid-mean RMSE | Short RMSE (1–4 h) | Long RMSE (5–9 h) |
|---|---:|---:|---:|
| \`repo_decelerating\` | **0.28852** | **0.19664** | **0.38515** |
| \`nested_adaptive_blend\` | 0.28967 | 0.19666 | 0.38528 |
| \`adaptive_decelerating_twin\` | 0.31598 | 0.20228 | 0.40599 |

The selected blend is nearly indistinguishable from the baseline at the aggregate level but does not beat it.

### By condition

| Condition | Decelerating baseline | Nested adaptive blend |
|---|---:|---:|
| Control | 0.09119 | 0.09428 |
| MMP inhibitor | 0.06269 | 0.06269 |
| TGF-β | 0.78809 | 0.78809 |

The inner selector chose zero adaptive weight for all five MMP-inhibitor spheroids and all five TGF-β spheroids. Only three of the five control outer folds selected a non-zero adaptive weight. One control fold worsened enough to offset the modest gains in the other two.

The result is a useful diagnostic: with five spheroids per condition, the available evidence generally favours retaining the condition-level population forecast rather than moving the forecast strongly toward an individual short-prefix fit.

### Promotion decision

| Criterion | Result |
|---|---|
| Candidate point RMSE lower than strongest baseline | No |
| Paired spheroid-bootstrap 95% interval entirely below zero | No |
| Candidate promoted | **No** |
| Default forecast engine | \`repo_decelerating\` |

No metric, test split, or difficult spheroid was changed after observing the outer test results.

---

## 6. Parameter estimates and identifiability

Across 60 spheroid/origin estimates:

| Diagnostic | Rate |
|---|---:|
| Effective expansion rate \(v_0\) data-identifiable | 100% |
| Deceleration time \(\tau_{\mathrm{dec}}\) data-identifiable | 90% |
| \(\tau_{\mathrm{dec}}\) prior-supported only | 8.3% |

By observation origin, the deceleration-time data-identifiability rate is 60% at frame 4 and 100% at frames 8, 12, and 16. The expansion rate is data-identifiable at all registered origins under the model's declared diagnostic thresholds.

Descriptive parameter summaries at the latest registered origin (frame 16), with five spheroids per condition:

| Condition | Median \(v_0\) (h⁻¹) | Range \(v_0\) (h⁻¹) | Median \(\tau_{\mathrm{dec}}\) (h) | Range \(\tau_{\mathrm{dec}}\) (h) |
|---|---:|---:|---:|---:|
| Control | 0.10781 | 0.07109–0.11939 | 11.39 | 8.66–13.89 |
| MMP inhibitor | 0.06080 | 0.04150–0.07271 | 14.86 | 9.34–17.37 |
| TGF-β | 0.21453 | 0.09405–0.55460 | 2.72 | 0.96–3.77 |

These are effective image-derived phenotype estimates, not ground-truth parameter values. They are descriptive associations from a small sample. The current experimental metadata do not establish independently verified batch IDs, so these differences are not causal treatment effects.

The fitted model does not estimate disintegration kinetics. Phase 13 continues to find the disintegration rate unidentifiable in the real dataset. A contraction parameter must not be reported as known simply because a phenotype transition is suspected.

---

## 7. Synthetic parameter recovery

The adaptive parameter estimator was evaluated on 100 independent synthetic repetitions in each of two regimes, with separate training spheroids and a target spheroid with known generating parameters.

| Diagnostic | Standard identifiable regime | Low-expansion / weak-signal regime |
|---|---:|---:|
| Replicates | 100 | 100 |
| Log-speed RMSE | 0.0611 | 0.3434 |
| Log-\(\tau\) RMSE | 0.0979 | 0.7659 |
| 90% speed interval coverage | 98% | 94% |
| 90% \(\tau\) interval coverage | 96% | 97% |
| Speed data-identifiable rate | 100% | 35% |
| \(\tau\) data-identifiable rate | 100% | 0% |
| Fit success rate | 100% | 100% |

This is the intended behaviour: when the signal is strong, identifiable parameters are recovered with low error; when the expansion signal is weak, the estimator refuses to label \(\tau\) as data-identifiable even though an optimization result exists.

Synthetic recovery does not prove that the real-data estimates equal unknown biological ground truth.

---

## 8. Uncertainty limitations

Phase 13 retains cross-fitted condition priors and cross-fitted discrepancy scoring. The raw forecast interval coverage was 39.2%; discrepancy-adjusted empirical coverage was 90.9%.

However, each outer calibration fold has only four independent same-condition calibration spheroids. No fold meets the configured minimum of ten independent units required for the project's finite-sample 90% conformal rule.

Therefore:

- the 90.9% value is empirical discrepancy-adjusted coverage, not a distribution-free conformal guarantee;
- the adaptive front's local parameter intervals are not calibrated predictive intervals;
- image frames are not counted as independent biological calibration units.

The interactive application labels parameter and forecast uncertainty accordingly.

---

## 9. Application and software validation

The Track B Lab now exposes:

- sequential estimation of normalized expansion rate and deceleration time;
- data-identifiability status and local parameter uncertainty;
- training-only selection of prior temperature and adaptive forecast weight;
- adaptive, population-prior, and selected-blend forecast curves;
- training spheroid provenance;
- JSON export of the estimates, forecast and selection settings.

The new application panel uses the same adaptive-front implementation as the benchmark.

The final dedicated GitHub Actions run completed successfully:

https://github.com/sooofi2004/Adaptive-Cell-Digital-Twin/actions/runs/50502831398

Completed steps:

1. dependency installation;
2. Ruff lint;
3. raw MV3 archive download and checksum verification;
4. unit and integration tests, including the Streamlit AppTest that executes the adaptive panel;
5. raw-image audit;
6. Phase 13 synthetic and real-data LOO benchmark;
7. nested adaptive-front benchmark;
8. scientific-results artifact upload.

Generic CI on Python 3.12 and 3.13: **213 passed, 12 skipped** in each environment. The generic CI skips the optional Streamlit and unavailable MDCK data tests; the dedicated Phase 13 workflow installed Streamlit and downloaded the MV3 raw archive, and its AppTest and image-dependent evaluation passed.

### Reproduction

From the repository root:

~~~bash
pip install -e ".[dev,app,gbm]"
ruff check .
pytest -q -rs

python scripts/download_datasets.py a549_mv3
python scripts/audit_cancer_spheroid_data.py \
  --out-dir reports/experiments/phase13/audit

python scripts/evaluate_cancer_spheroid_twin.py \
  --mode all \
  --config configs/phase13_final_twin.yaml \
  --out-dir reports/experiments/phase13

python scripts/evaluate_adaptive_front.py \
  --mode all \
  --config configs/phase13_final_twin.yaml \
  --out-dir reports/experiments/phase13
~~~

The uploaded GitHub Actions artifact is named \`phase13-mv3-digital-twin-results\` and contains the JSON/CSV forecast results, per-spheroid/origin parameter estimates, nested inner-CV choices, raw-image audit and download manifest.

---

## 10. Final deployment decision

The Track B research application now has a sequential parameter/state estimation path and a nested-selected forecast blend. It learns the parameter values it can identify and marks weaker parameters as prior-supported or unidentifiable.

However, current real-data evidence does not justify replacing the decelerating population model as the primary forecast engine. The deployment choice therefore remains:

- **state/parameter inference:** adaptive decelerating Twin;
- **primary forecast:** \`repo_decelerating\`;
- **adaptive forecast comparison:** nested-selected blend, shown transparently;
- **disintegration kinetics:** not claimed as data-identified;
- **90% prediction coverage:** not claimed as guaranteed conformal coverage;
- **treatment interpretation:** observational only, not causal.

This is a functioning and scientifically more careful Track B digital-twin prototype. It is not yet demonstrated to be a better forecaster than the simple decelerating baseline. More independent spheroids, particularly for heterogeneous TGF-β phenotypes, are needed before stronger adaptive forecasting claims are defensible.
