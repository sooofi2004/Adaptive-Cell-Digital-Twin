# Identifiability-aware parameter-subspace Twin (Phase 8 extension)

Status: full evaluation completed; the parameter-subspace update was **not activated**
in any outer fold or observation setting.

## Research question

Can a training-fold estimate of identifiable correlated directions in
(log D, log r, log K) allow the Track A Kalman Twin to update parameters
without the drift seen in earlier coordinate-wise parameter updates?

Track A uses MDCK epithelial barrier assays. These are in-vitro epithelial
measurements, not cancer or patient data.

## Method

The physical model is Fisher–KPP,

\[
u_t = D\nabla^2u + r u(1-u/K),
\]

with positive parameters represented in log coordinates. In each outer
leave-one-experiment-out fold, a parameter-information subspace was estimated
from the other seven experiments using window drift and scaled local CRLB
uncertainty. Only selected combinations were permitted to update; the
orthogonal complement remained frozen. The state-only process-error model was
retained because the Phase 7 dynamic AR discrepancy state worsened long-horizon
forecasts.

## Full evaluation

- GitHub Actions run: https://github.com/sooofi2004/Adaptive-Cell-Digital-Twin/actions/runs/49518301075
- Evaluated code snapshot: aa05d1ae809453e488d0475ce567b63d538af3f4
- Eight MDCK experiments; seven registered observation settings; three
  mask/noise seeds for sparse settings and one deterministic full-frame seed.
- 152 fold × setting × seed result records.
- MDCK files downloaded and checksum-verified; Streamlit app smoke test passed.
- Full leave-one-experiment-out computation, summary generation and artifact
  upload all completed successfully.
- Artifact: phase8-mdck-49518301075 (GitHub artifact ID 16868541655).

## Main result: the parameter subspace was empty

The estimated subspace rank was zero in **all 152 result records**. No stable
parameter direction met both the parameter-window drift and uncertainty
criteria. Consequently, kf_state_subspace produced exactly the same forecasts
as kf_state; this Phase 8 experiment did not demonstrate online adaptation
of D, r or K.

This is a useful negative result. It indicates that the current MDCK sampling
and Fisher–KPP model do not support stable online parameter adaptation under
the present identifiability thresholds. It is not evidence that the filter
successfully estimates changing biological parameters.

## Correct comparison against the strongest baselines

For full observations, the strongest reference is the raw-frame PDE plus the
nested discrepancy correction (RMSE 310.1), not the weaker static-reconstruction
correction (RMSE 348.0). For sparse observations, the matched reference is
offline_static_corrected.

| Observation setting | State Twin / rank-zero subspace RMSE | Matched strongest baseline RMSE | Difference | Folds better |
|---|---:|---:|---:|---:|
| Full | 330.6 | 310.1 | +20.5 | 0/8 |
| Random 10% | 410.1 | 399.4 | +10.7 | 2/8 |
| Random 2% | 505.6 | 434.9 | +70.7 | 0/8 |
| Fixed rows 10% | 582.8 | 419.5 | +163.4 | 0/8 |
| Random 10%, noisy | 513.8 | 420.6 | +93.3 | 0/8 |
| Random 10%, hourly | 451.3 | 399.4 | +51.9 | 0/8 |
| Random 30%, hourly | 393.7 | 379.2 | +14.5 | 1/8 |

The apparent full-frame promotion in the first generated Phase 8 summary was
incorrect: it compared 330.6 with 348.0 while omitting the stronger 310.1
raw-frame corrected baseline, and it did not require a non-zero parameter
subspace. The summary logic has been corrected to use the matched strongest
baseline and to reject rank-zero parameter-adaptation claims.

## What the Twin does contribute

Although it does not win on the full forecast horizon, the state-only Twin
improves reconstruction of the current field under randomly sparse observations
by carrying information forward from previous observations. It also improves
short-horizon forecasts. For the 10% random setting, mean RMSE is:

| Forecast horizon | State Twin | Static PDE + correction |
|---|---:|---:|
| 0–1 h | 247.9 | 311.5 |
| 1–2 h | 267.3 | 314.4 |
| 2–4 h | 291.3 | 326.1 |
| 4–8 h | 336.2 | 358.1 |
| 8–12 h | 398.3 | 403.8 |
| 12–16 h | 494.8 | 453.1 |
| 16–24 h | 704.0 | 538.5 |

This exposes a complementary error profile: the Twin helps at short horizons,
while the nested discrepancy correction is stronger at long horizons.

## Decision and next research step

Phase 8 does **not** promote an adaptive-parameter Twin. The correct next
hypothesis is a **nested Twin + horizon-aware discrepancy correction**:
assimilate sparse observations with the state-only Kalman Twin, learn a
correction from cross-fitted residuals of that same Twin on training
experiments, choose the correction only in an inner validation loop, and score
the outer held-out experiment once. The estimator must continue to receive
only chronologically revealed observations. This design combines the Twin's
short-horizon state-reconstruction advantage with the correction's long-horizon
bias control, without tuning on the outer test experiment.

No microscope connection, prospective biological validation, clinical use or
patient-specific inference is claimed.
