# Tracks B and C: status

Updated 2026-12-11, after network access to the data hosts was granted. Full
metadata, licences and checksums: `data/manifests/dataset_catalog.yaml`.

| Dataset | Obtained | What the data support | Status |
|---|---|---|---|
| MV3/A549 spheroids (4TU) | full archive, MD5-checked | effective radius over 25 h for MV3 in 2.4 mg/mL collagen only | **implemented and evaluated** (`spheroid_twin.py`) |
| Interstitial flow (4TU) | one condition's images + all Figure 2 tables via range requests | reporter intensity every 5 h, same spheroids; flow simulated | reporter model and kinetics evaluated (`run_reporter_analysis.py`) |
| Tumour–stroma (figshare) | metadata | cross-sectional 3D morphology (different spheroids per time point) | excluded from forecasting by design |
| PREDICT-GBM (Hugging Face) | all 243 archive patients streamed (not stored) | pre-op state + one post-treatment recurrence per patient | heterogeneous Fisher–KPP benchmark (`run_gbm_benchmark.py`) |

## What changed from the specification's assumptions

- **A549 cannot be forecast from this release.** Raw time-lapse images exist
  only for MV3 in 2.4 mg/mL collagen. A549, 8 mg/mL collagen and GelMA appear
  only as analysis outputs (`onset_time.mat`). A549 forecasting, A549↔MV3
  transfer and cross-matrix evaluation are therefore not possible with these data.
- **No density field.** Bright-field images give a projected cell-covered area,
  not density. The observation model is the texture-segmented area's effective
  radius, in pixels (no pixel size stored in the files), relative to frame 0.
- **The TGF-β condition defeats the observation model.** Cells disperse into
  disconnected pieces, the connected area collapses and 4 of 5 series fail
  quality control. Two MMP-inhibitor series fail on a frame-0 illumination
  artefact. Exclusions are listed with reasons in
  `reports/experiments/spheroid_radius_px.csv`.
- **Reporter fluorescence is not density** (interstitial-flow data), and the
  flow velocities are COMSOL outputs, not measurements.
- **Tumour–stroma data are cross-sectional**: 90 distinct spheroids over three
  time points, so no sequential forecasting is attempted.
- **PREDICT-GBM is not a time series** for growth assimilation: one pre-operative
  state and one recurrence after surgery and therapy per patient. It suits the
  official recurrence benchmark, which is a separate project.

## Next steps that the data allow

1. Spheroids: done in phase 6 — a decelerating front model (fits 4× better
   than constant speed) and an extent radius robust to dispersal (3 TGF-β
   series usable). Open: a mechanistic reason for the deceleration (e.g.
   nutrient- or matrix-limited growth) and a pixel size to report µm.
2. Interstitial flow: reporter-intensity observation model per spheroid
   (background-corrected mean GFP within the spheroid mask) and a condition-
   dependent kinetics model; flow enters only as a simulated covariate.
3. PREDICT-GBM: done for all 243 archive patients (phases 8–9). Open: the
   official PredictGBM pipeline and patient-specific D_w/D_g ratios.
