# Phase 11 — Cancer Spheroid Invasion Digital Twin (Reconciled)

> Reconciled against Phase 12 QC & evaluation pipeline so counts, QC categories, and JSON/CSV tables agree deterministically.

## 1. Scientific Scope & Units

This Track B benchmark evaluates a sequential **Cancer Spheroid Invasion Digital Twin (CSIDT)** for longitudinal bright-field time series of **MV3** melanoma spheroids in **2.4 mg/mL collagen** (`doi:10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c`, CC BY 4.0). It estimates effective invasion-phenotype parameters in native pixel (`px`) and hour (`h`) units (`v0_per_h` in `h⁻¹`, `t0_h` and `t10_h` in `h`, `tau_dec_h` in `h`, `dispersion_gap` dimensionless). No MDCK Fisher–KPP (`D`, `r`, `K`) or glioma parameters are transferred, no physical pixel calibration is invented, and nothing here is a clinical or patient-specific prediction.

## 2. Data Provenance & Reconciled QC Summary

- **Data source used in this evaluation:** `raw_images_verified_mv3_2.4mg_ml` (raw root on disk: `True`, archive MD5 `2eb521e1c24563650d8e588c68fb797a`).
- **Total audited 26-frame MV3 series:** `17` (`15` usable, `2` excluded).
- **Usable by condition:** `control`: `5`, `mmp_inhibitor`: `5`, `tgf_beta`: `5`.
- **Excluded by condition:** `mmp_inhibitor`: `2`.
- **QC categories:** `out_of_field_or_edge_clipping`: `2`, `possible_biological_disintegration`: `4`, `segmentation_failure`: `2`, `valid`: `9`.

### Per-spheroid QC table

| Condition / Spheroid | QC Category | Usable | Edge-clipped frames | Reason |
|---|---|---|---:|---|
| `control/S1` | `out_of_field_or_edge_clipping` | `True` | 21 | extent reaches field-of-view margin in 21/26 frames |
| `control/S2` | `valid` | `True` | 0 | ok |
| `control/S3` | `out_of_field_or_edge_clipping` | `True` | 26 | extent reaches field-of-view margin in 26/26 frames |
| `control/S4` | `valid` | `True` | 4 | ok |
| `control/S5` | `valid` | `True` | 6 | ok |
| `mmp_inhibitor/S1` | `segmentation_failure` | `False` | 26 | abrupt 46% core drop at frame 1 (frame-0 segmentation/illumination artefact) |
| `mmp_inhibitor/S2` | `valid` | `True` | 11 | ok |
| `mmp_inhibitor/S3` | `segmentation_failure` | `False` | 26 | abrupt 48% core drop at frame 1 (frame-0 segmentation/illumination artefact) |
| `mmp_inhibitor/S4` | `valid` | `True` | 8 | ok |
| `mmp_inhibitor/S5` | `valid` | `True` | 1 | ok |
| `mmp_inhibitor/S6` | `valid` | `True` | 8 | ok |
| `mmp_inhibitor/S7` | `valid` | `True` | 0 | ok |
| `tgf_beta/S1` | `valid` | `True` | 1 | ok |
| `tgf_beta/S2` | `possible_biological_disintegration` | `True` | 0 | core drops 50% at frame 16 while extent ratio is 1.31 (retained dispersal) |
| `tgf_beta/S3` | `possible_biological_disintegration` | `True` | 0 | core drops 50% at frame 11 while extent ratio is 1.73 (retained dispersal) |
| `tgf_beta/S4` | `possible_biological_disintegration` | `True` | 3 | core drops 61% at frame 13 while extent ratio is 0.87 (retained dispersal) |
| `tgf_beta/S5` | `possible_biological_disintegration` | `True` | 10 | core drops 43% at frame 13 while extent ratio is 2.13 (retained dispersal) |

Note on broader 4TU strata: `A549` (2.4 and 8.0 mg/mL collagen), `MV3` in 8.0 mg/mL collagen, and `MV3` in 3wt GelMA exist in the archive only as `.mat`/`.m` analysis summaries without raw time-lapse images ([data_inventory.csv](experiments/phase11/data_inventory.csv)).

## 3. Mathematical, Observation & Estimation Models

- **Observation model:** `R_core_px(t) = sqrt(area / pi)`, `R_extent90_px(t)` enclosing 90% of interior textured pixels around the frame-0 centroid, normalized `rho_core = R_core / R_core(0)`, `rho_extent = R_extent90 / R_extent90(0)`, and derived diagnostic `DispersionGap = log(rho_extent / rho_core)` (not treated as an independent likelihood term). Per-frame measurement SD (`sigma_core_px`, `sigma_extent_px`) is estimated via threshold sensitivity (`k ± 0.5`).
- **Hybrid phenotype kinetics (`hybrid_regime`):** Fits the bounded onset-decelerating law `rho(t) = 1 + v0 * tau * (1 - exp(-max(t - t0, 0) / tau))` (nested `onset_linear` when `tau -> infinity`), and switches to a piecewise post-peak contraction regime `rho(t) = rho_floor + (rho_peak - rho_floor) * exp(-k_dis * (t - t_peak))` only when revealed frames show genuine contraction (`drop >= max(0.12, 2.5*sigma)`).
- **Estimation & uncertainty:** Sequential `ReplayStream`-guarded posterior update using only frames `<= origin`, training-only condition priors (no outer test leakage), data-only Fisher identifiability diagnostics, and training-only inner-LOO uncertainty calibration combining measurement variance, posterior parameter draws, horizon discrepancy SD, and spheroid-block finite-sample conformal scaling.

## 4. Synthetic Recovery & Leakage Validation

- **Scenarios & seeds evaluated:** `30` trajectory fits across linear, decelerating, no-invasion, late-onset, irregular-interval, missing-frame, high-noise, core-disintegration, diffusive-misspecification, and non-identifiable.
- **Identifiable linear `v0` RMSE / 95% coverage:** `0.00067 h⁻¹` / `100.0%`.
- **Identifiable decelerating `v0` RMSE / `tau` identifiable rate:** `0.00159 h⁻¹` / `100.0%`.
- **Irregular intervals / missing frames `v0` RMSE:** `0.00050 h⁻¹` / `0.00589 h⁻¹`.
- **No-invasion `t10_h` censoring rate:** `100.0%`.
- **Non-identifiable case flagged rate:** `100.0%`.
- **Core disintegration regime detected rate:** `100.0%`.
- **Image QC matrix (5 regimes):** false-positive exclusions `0`, false-negative exclusions `0`.
- **Strict future-data leakage invariance (all posterior & forecast fields):** `True`.

## 5. Real-Data Held-Out Results (Leave-One-Spheroid-Out)

All metrics aggregate errors per spheroid first (treating spheroids as biological units, with 1000-draw spheroid-block bootstrap 95% CIs) and report pooled RMSE.

| Method | Spheroid Mean RMSE (95% CI) | Pooled RMSE | Short RMSE (1–4h) | Long RMSE (5–9h) |
|---|---:|---:|---:|---:|
| `persistence` | 0.4161 ([0.282, 0.563]) | 0.5074 | 0.2114 | 0.4176 |
| `linear_last_window` | 0.8140 ([0.474, 1.180]) | 1.0785 | 0.2783 | 0.7332 |
| `repo_constant` | 0.3466 ([0.194, 0.522]) | 0.4755 | 0.2000 | 0.3992 |
| `repo_decelerating` | 0.2885 ([0.124, 0.479]) | 0.4595 | 0.1966 | 0.3852 |
| `repo_diffusive` | 0.3002 ([0.139, 0.487]) | 0.4623 | 0.1979 | 0.3886 |
| `onset_linear` | 0.9273 ([0.563, 1.337]) | 1.2021 | 0.3123 | 0.7826 |
| `onset_decelerating` | 0.7845 ([0.470, 1.146]) | 1.0296 | 0.2400 | 0.5871 |
| `hybrid_regime` | 0.7987 ([0.483, 1.147]) | 1.0357 | 0.2231 | 0.5731 |
| `sequential_csidt` | 0.4122 ([0.223, 0.624]) | 0.5750 | 0.1938 | 0.4282 |
| `pooled_condition_prior` | 0.4092 ([0.255, 0.574]) | 0.5219 | 0.3959 | 0.5080 |

### Per-condition breakdown

| Condition | Method | Spheroid Mean RMSE | Short RMSE | Long RMSE | Raw 90% Cov | Cal 90% Cov | Cal Width |
|---|---|---:|---:|---:|---:|---:|---:|
| `control` | `persistence` | 0.2976 | 0.1178 | 0.2374 | — | — | — |
| `control` | `repo_decelerating` | 0.0829 | 0.0435 | 0.0787 | — | — | — |
| `control` | `repo_diffusive` | 0.1106 | 0.0553 | 0.1103 | — | — | — |
| `control` | `hybrid_regime` | 0.4569 | 0.0618 | 0.1971 | — | — | — |
| `control` | `sequential_csidt` | 0.1674 | 0.0441 | 0.1098 | 43.3% | 94.7% | 0.571 |
| `control` | `pooled_condition_prior` | 0.2377 | 0.2298 | 0.2607 | — | — | — |
| `mmp_inhibitor` | `persistence` | 0.2263 | 0.0871 | 0.1785 | — | — | — |
| `mmp_inhibitor` | `repo_decelerating` | 0.0583 | 0.0393 | 0.0632 | — | — | — |
| `mmp_inhibitor` | `repo_diffusive` | 0.0643 | 0.0407 | 0.0690 | — | — | — |
| `mmp_inhibitor` | `hybrid_regime` | 0.2897 | 0.0584 | 0.1400 | — | — | — |
| `mmp_inhibitor` | `sequential_csidt` | 0.1468 | 0.0488 | 0.1050 | 47.7% | 94.7% | 0.572 |
| `mmp_inhibitor` | `pooled_condition_prior` | 0.1758 | 0.1841 | 0.2045 | — | — | — |
| `tgf_beta` | `persistence` | 0.7243 | 0.3355 | 0.6594 | — | — | — |
| `tgf_beta` | `repo_decelerating` | 0.7243 | 0.3355 | 0.6594 | — | — | — |
| `tgf_beta` | `repo_diffusive` | 0.7257 | 0.3357 | 0.6603 | — | — | — |
| `tgf_beta` | `hybrid_regime` | 1.6494 | 0.3769 | 0.9627 | — | — | — |
| `tgf_beta` | `sequential_csidt` | 0.9225 | 0.3291 | 0.7260 | 27.7% | 93.3% | 3.642 |
| `tgf_beta` | `pooled_condition_prior` | 0.8141 | 0.6194 | 0.8150 | — | — | — |

### Per-origin breakdown (`sequential_csidt` vs `repo_decelerating` vs `repo_diffusive`)

| Origin frame | `repo_decelerating` Spheroid RMSE | `repo_diffusive` Spheroid RMSE | `sequential_csidt` Spheroid RMSE | Raw 90% Cov | Cal 90% Cov |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.3124 | 0.3195 | 0.4995 | 46.0% | 97.1% |
| 8 | 0.3209 | 0.3299 | 0.4221 | 26.3% | 88.2% |
| 12 | 0.2554 | 0.2749 | 0.2673 | 28.2% | 93.8% |
| 16 | 0.0645 | 0.0831 | 0.0616 | 65.9% | 99.3% |

## 6. Uncertainty Calibration & Identifiability Diagnostics

- **Raw uncalibrated 90% coverage / width:** `39.6%` / `0.278`.
- **Training-calibrated 90% coverage / width:** `94.2%` / `1.595` (short: `91.7%`, long: `99.3%`).
- **Calibration parameters (training inner-LOO):** mean conformal scale `1.253`, mean discrepancy SD (short / long): `0.1340` / `0.4753`.
- **Sample size sufficiency:** minimum calibration spheroids per condition-fold = `4`; `sufficient_for_90_conformal = False` (at least 10 training spheroids are needed for exact finite-sample 90% conformal resolution).
- **Identifiability across `60` origin evaluations:** `v0` data-identifiable `98.3%`, `tau_dec` data-identifiable `80.0%` (prior-supported only `20.0%`), disintegration rate identifiable `0.0%`, disintegrating regime triggered `13.3%`, `t10_h` right-censored `0.0%`.

## 7. Promotion Decision & Limitations

- **Strongest existing baseline:** `repo_decelerating` (spheroid-mean RMSE `0.2885`).
- **`sequential_csidt` spheroid-mean RMSE:** `0.4122`.
- **Promoted:** `False` -> **Default forecast engine retained:** `repo_decelerating`.
- **Limitations:** No physical pixel calibration (`µm/px = unknown`), no independent batch IDs (treatment contrasts are observational associations only, `causal_claim_allowed = False`), only 5 spheroids per condition (4 training spheroids per inner calibration fold), and `tgf_beta` pre-disintegration origins cannot predict the exact hour of late core collapse from early frames alone.

## 8. Reproducible Commands

```bash
python scripts/audit_cancer_spheroid_data.py
python scripts/evaluate_cancer_spheroid_twin.py --mode all --out-dir reports/experiments/phase12
python scripts/generate_phase12_report.py
ruff check .
pytest -q -rs
```
