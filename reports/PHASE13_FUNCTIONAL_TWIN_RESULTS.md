# Phase 13 — Condition-aware functional forecast and OOD evaluation

**Dataset:** MV3 melanoma spheroids in 2.4 mg/mL collagen  
**Dataset DOI:** https://doi.org/10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c  
**Branch:** `research/final-data-adaptive-digital-twin`  
**Pull request:** #21  
**Raw-image GitHub Actions run:** https://github.com/sooofi2004/Adaptive-Cell-Digital-Twin/actions/runs/50508947350  
**Result artifact:** `phase13-mv3-digital-twin-results` (artifact ID `17317963898`)

## 1. Decision

The condition-aware functional model improves the held-out point-RMSE estimate over the established decelerating-front baseline, including after applying the prefix-only out-of-distribution (OOD) reliability multiplier. The improvement is **not statistically established** by the paired spheroid bootstrap, and one important future-regime outlier is not detected by the current prefix-support diagnostic.

Therefore:

- the functional model is integrated into the Track B application as an experimental forecast pathway;
- `repo_decelerating` remains the default forecast engine;
- the functional model is **not promoted** as a fully validated predictive twin;
- no calibrated 90% predictive interval or distribution-free conformal guarantee is claimed.

This is a deliberate holdout decision, not a software failure.

## 2. Data and evaluation protocol

The dedicated workflow downloaded and checksum-verified the raw MV3 archive, audited the image inventory, ran Streamlit AppTest, and completed the registered real-data evaluation.

| Audit item | Result |
|---|---:|
| Image series audited | 17 |
| Usable spheroids | 15 |
| Excluded segmentation-failure series | 2 |
| Conditions | Control, MMP inhibitor, TGF-β |
| Usable spheroids per condition | 5 |
| Frames per series | 26 hourly frames |
| Image dimensions | 512 × 512 |
| Physical pixel calibration | Unknown |

The benchmark is outer leave-one-spheroid-out within each experimental condition. Every outer test spheroid is excluded from all population training and inner model selection. Each inner-validation spheroid is excluded from the functional population and decelerating-prior fits used to score it. At each forecast origin, only the target's revealed prefix is passed to the predictor; target future observations are used only for scoring.

The registered origins and forecast horizons are identical to the existing Track B comparison. The comparator is fixed in advance as `repo_decelerating`.

## 3. Forecast model

For each same-condition training spheroid, the method computes its normalized core-radius trajectory

[
\rho_i(t)=R_i(t)/R_i(0).
]

At a target forecast origin (t_0), it transfers each training trajectory's future increment from the corresponding time:

[
\Delta_i(t;t_0)=\rho_i(t)-\rho_i(t_0).
]

The functional population forecast is

[
\widehat{\rho}_{\mathrm{func}}(t)
=\frac{R_{\mathrm{target}}(t_0)}{R_{\mathrm{target}}(0)}
+\frac{1}{N}\sum_{i=1}^{N}\Delta_i(t;t_0).
]

The final forecast blends this path with the training-only decelerating population forecast:

[
\widehat{\rho}_{\mathrm{blend}}(t)
=\alpha_{\mathrm{eff}}\widehat{\rho}_{\mathrm{func}}(t)
+(1-\alpha_{\mathrm{eff}})
\widehat{\rho}_{\mathrm{decel}}(t).
]

The selected functional weight is chosen by inner leave-one-spheroid-out validation on outer-training spheroids only.

## 4. Prefix-only OOD safeguard

The support diagnostic compares the target's revealed log-normalized prefix against same-condition training prefixes using RMS distance. Its reference threshold is derived from leave-one-training-spheroid-out nearest-neighbour distances. The functional reliability multiplier is

[
q=\min\left(1,\frac{d_{\mathrm{train,LOO}}}
{\max(d_{\mathrm{target}},\epsilon)}\right),
\qquad
\alpha_{\mathrm{eff}}=q\alpha.
]

Only revealed target observations and training trajectories enter this calculation. No target future frame is used. This is an empirical novelty safeguard, **not** a calibrated probability, prediction interval, or conformal coverage guarantee.

The safeguard is intentionally conservative about claims: it can reduce the transferred functional contribution when a target prefix is unlike the training cohort, but it cannot detect every future regime change from an indistinguishable prefix.

## 5. Real-data forecasting results

Lower spheroid-mean normalized RMSE is better.

| Method | Spheroid-mean RMSE | Short horizon (1–4 h) | Long horizon (5–9 h) |
|---|---:|---:|---:|
| Persistence | 0.41607 | 0.21135 | 0.41756 |
| Constant-speed population front | 0.34664 | 0.20004 | 0.39923 |
| Diffusive population front | 0.30018 | 0.19785 | 0.38855 |
| **Decelerating population front (baseline)** | **0.28852** | 0.19664 | 0.38515 |
| Functional population-delta forecast | 0.21210 | 0.15945 | 0.26904 |
| **Nested functional blend with OOD safeguard** | **0.20111** | **0.15030** | **0.26681** |

The nested OOD-aware functional blend has a 30.3% lower point estimate of spheroid-mean RMSE than the baseline:

[
(0.28852-0.20111)/0.28852\approx 30.3\%.
]

However, the paired spheroid-bootstrap 95% confidence interval for

[
\mathrm{RMSE}_{\mathrm{functional\ blend}}
-\mathrm{RMSE}_{\mathrm{decelerating}}
]

is

[
[-0.23788,\;0.07278].
]

It includes zero. The candidate improves the point estimate, but the available independent spheroid sample does not establish a statistically supported improvement. The registered promotion decision is therefore `false`, and the default forecast engine remains `repo_decelerating`.

### By condition

| Condition | Decelerating baseline | OOD-aware functional blend |
|---|---:|---:|
| Control | 0.09119 | 0.09278 |
| MMP inhibitor | 0.06269 | 0.06269 |
| TGF-β | 0.78809 | 0.50293 |

The current candidate's improvement is concentrated in the heterogeneous TGF-β condition. It does not improve the control condition, and the MMP-inhibitor blend selects the baseline.

### Important failure case

For TGF-β/S1, the functional model's spheroid RMSE was 0.8355, versus 0.1211 for the decelerating baseline. Its revealed prefix did not cross the empirical OOD threshold, so the support multiplier remained 1.0 and did not reduce the functional contribution.

This is a key limitation: a target can share a prefix shape with the training cohort and then follow a different future regime. A prefix-only OOD detector cannot reliably foresee a later regime change that is not yet visible. The model must therefore be treated as an experimental point forecaster, not a guarantee of future biological behaviour.

## 6. Scenario envelope and model disagreement (new implementation)

The earlier prefix-only OOD score did not flag TGF-β/S1. This is not merely a threshold-tuning issue: its revealed prefix is compatible with the other four TGF-β spheroids, while its later trajectory follows a different regime. The prefix contains no observable evidence that uniquely identifies that future change.

The implementation now computes an explicit **training-member/model-disagreement scenario envelope** at every forecast origin:

- each same-condition training spheroid contributes its own future normalized-change trajectory, re-anchored at the target's latest revealed observation;
- the decelerating population forecast is included as a competing model scenario;
- the lower and upper curves are the pointwise minimum and maximum across those scenarios;
- the absolute functional-versus-decelerating gap is exported as a model-disagreement diagnostic.

The scenario envelope is displayed in Track B and included in the exported JSON. The outer-LOO evaluator records scenario bounds on every forecast row and calculates descriptive point coverage by forecast point and by held-out spheroid, as well as mean envelope width and maximum model disagreement.

**Interpretation constraint:** this is a range of observed training-member/model scenarios, not a confidence interval, calibrated predictive interval, posterior credible interval, or conformal guarantee. It cannot guarantee containment of a future regime absent from the revealed prefix and training cohort. Its purpose is to expose competing hypotheses and prevent the UI from presenting one functional path as if it were certain.

New tests verify that the envelope contains all member paths and the fixed baseline, is invariant to changes in the target's unrevealed future, and rejects inconsistent input shapes.

## 6. Application integration and software validation

The Track B Streamlit application now includes a separate **Condition-aware functional trajectory Twin** action. It displays:

- the inner-LOO selected functional weight;
- the effective weight after the prefix-only support diagnostic;
- the training support ratio;
- functional, decelerating-baseline and selected-blend forecast curves;
- the contributing same-condition training spheroids;
- a JSON export of the predictions, settings and support diagnostics.

It explicitly labels the output as a point forecast and does not present the support ratio as calibrated uncertainty.

The latest dedicated raw-image workflow completed successfully:

1. scientific dependency installation;
2. Ruff lint;
3. raw MV3 archive download and checksum verification;
4. unit and integration tests, including the functional Streamlit AppTest;
5. raw-image audit;
6. synthetic recovery and real-data LOO evaluation;
7. adaptive decelerating benchmark;
8. nested functional benchmark with OOD safeguard;
9. artifact upload.

Generic CI also passed on Python 3.12 and 3.13: **221 passed, 12 skipped** in the successful CI run. The dedicated workflow independently completed the data-dependent Streamlit AppTest.

## 7. Limitations and next validation requirements

- Only 15 usable spheroids are available, five per condition. This is too small to establish reliable generalization across heterogeneous biological responses.
- Physical pixel calibration is unavailable. Radii remain image-derived pixels; no physical cell velocity is claimed.
- Batch identifiers are not independently verified, so treatment differences are descriptive and not causal.
- The functional forecast is a point forecast. It has no calibrated predictive interval.
- The current independent calibration sample is too small for a distribution-free 90% conformal guarantee.
- The OOD score measures prefix similarity, not future-regime probability. TGF-β/S1 demonstrates this failure mode.

A stronger validation claim requires more independent spheroids, especially in heterogeneous TGF-β conditions, a larger independent calibration cohort, and a prospective or external holdout. Until then, retain the decelerating model as the primary forecast and expose the functional model as an experimentally useful comparison.

## 8. Reproduction

From the repository root:

```bash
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

python scripts/evaluate_functional_front.py \
  --config configs/phase13_final_twin.yaml \
  --out-dir reports/experiments/phase13
```
