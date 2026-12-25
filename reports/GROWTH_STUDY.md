# Does an early outline predict future spheroid growth?

On one reference plate, a serially updated forecast estimated equivalent
diameter with 3.28% mean absolute percentage error over four visits. A simple
proportional forecast achieved 3.31%. The useful evidence is that matched
historical trajectories plus a few images can forecast this measured endpoint.
There is no established advantage over the best simple model.

[Run the study](../docs/GROWTH.md) · [Design before scoring](experiments/growth/design.md)
· [Data and attribution](../data/external/growth/README.md)

## Why extend Track B

The original work contains a padded, five-point Fisher–KPP solver, a POD-based
DeepONet and reduced-state filtering for MDCK. The explicit step condition
accounts for both diffusion and growth on [0,K]. Reflecting boundaries belong
at the outer padded edge. MDCK provides epithelial densities but is not a
cancer assay. A549 in the downloaded 4TU archive lacks the long raw series
needed here. CAGA12-GFP is a reporter signal. The glioma solver uses
heterogeneous diffusion and normalized MRI labels, and one preoperative state
cannot separately identify D and proliferation. Neither that benchmark nor
the oxygen-zone reference tables supply longitudinal densities for these wells.

The best foundation was the MV3 replay. It already excludes the held-out
spheroid, scores issues before assimilation, and checks restart consistency.
The problem is biological interpretation. Texture can fragment or be clipped,
and a monotonically increasing front cannot describe abrupt component loss.
We preserved the existing default, solver, app and branches. The extension
uses a direct outline measurement and a new time-grid model without a spatial
boundary condition or an unobserved cell density. Earlier training of the
neural operator, reporter kinetics and the full patient benchmark were not
repeated. This audit is narrower than a validation of every historical claim.

## Experiment and model

![Two wells and their measured diameters](experiments/growth/outlines.png)

The 480 PNGs of S-BIAD2312 plate 21 correspond to 30 FaDu and 30 SAS wells,
days 0/3/5/7/10/12/14/17. Every image matched its published whole-field energy.
No decoded frame was duplicated. The original largest-component rule selected
a dark corner in six first images. The corrected rule ignores border components
before selecting the largest filled object. All 60 wells and all target frames
remain. This correction was made **after** the initial scores. Results are
exploratory. The original traces and forecast rows are retained. The corrected
rule is appropriate only where the complete object is expected to be visible.

Let R be the vector of equivalent radii, sqrt(area/pi), along the time grid.
From 24 wells of one line, excluding all six wells of the target column, estimate
mean m and sample covariance S. Initialize P = 0.9 S and assume independent
observation noise V_i = 0.1 S_ii + 1 px². These are working assumptions about
variability, not a measured separation of noise and biology. On seeing the
radius y_i, use the linear Gaussian update with the pre-update column c = P[:,i].

    gain = c / (P[i,i] + V_i)
    m_new = m + gain (y_i - m[i])
    P_new = P - gain cᵀ

Nonnegative future means are issued before seeing new frames. Estimated net
radial velocities are successive latent differences divided by elapsed days.
Signed forecast velocity uses the last measured radius as its anchor. Pixel
diameter and percent changes follow directly from the radius. These are related
measurements. They cannot identify proliferation, density, viability or 3D volume.

## What was predicted

![Forecast and held-out diameter by line](experiments/growth/forecasts.png)

Each example is the lower median well by day-7 forecast RMSE within its line.
Only open-loop predictions from day 7 are shown. The empirical band uses the
90th percentile (higher order statistic) of absolute errors at that origin and
target, leaving out whole columns again within training. It is pointwise.
Its coverage was 217/240 with mean diameter width 67.47 px.

| Model through day 7 | Mean well radius RMSE, px | Diameter MAE, px | Diameter MAPE |
|---|---:|---:|---:|
| Original rule, Gaussian update | 8.96 | 15.54 | 3.43% |
| Corrected Gaussian update | 8.61 | 14.83 | 3.28% |
| Last radius × mean historical ratio | 8.63 | 15.05 | 3.31% |
| Last radius + mean increment | 8.88 | 15.63 | 3.46% |
| Mean profile by line | 10.96 | 20.04 | 4.49% |
| Day-zero update only | 11.12 | 20.23 | 4.51% |
| Individual Gompertz fit | 16.41 | 26.50 | 5.52% |
| Linear extrapolation | 30.64 | 55.51 | 12.08% |
| Last observation | 54.55 | 102.08 | 21.59% |

![Benchmark by model and forecast origin](experiments/growth/comparison.png)

For each well compute RMSE over four future visits, then average the 60
scores. Against proportional growth, the paired radius improvement was 0.020 px
(95% descriptive interval −0.246 to 0.273, 31/60 wins). Against the planned
anchored comparator it was 0.268 px (−0.164 to 0.682). We resampled entire
columns within each line 10,000 times with seed 42. There are only five
columns per line, shared training sets and one plate. These are not independent
clinical observations. Over all four origins the proportional model was
slightly better on radius RMSE (8.47 vs 8.50). Repeating segmentation and
training at 0.35 and 0.45 gave 8.75 and 8.48 px for the day-7 twin.

Day-7 diameter MAE increased from 6.20 px at day 10 to 24.75 px at day 17.
For that same day-17 target, updating through day 12 reduced MAE to 14.44 px.
The worst day-7 error was SAS/02G at day 17 (492.1 predicted vs 360.7 px).
The observed outline shrank after day 10. For the primary four visits, MAE in
area change was 11.15 percentage points and in radial change 1.16 px/day.
The synthetic speed check uses 50 training banks and 1,000 simulated targets
with saturating radii and 2 px noise. At day 7 velocity RMSE was 0.655 vs
1.418 px/day for direct differences, but the nominal 90% model interval
covered 99.5%. There is no independent biological speed measurement.

## Transfer tests

- Swapping cell lines increased diameter MAPE to 14.80% and reduced coverage
  to 17.92%. Never pool these lines.
- On 104 different, treated FaDu images from S-BIAD1637 the corrected mask
  had median absolute radius error 41.44% against expert H1 masks. IoU was
  below 0.5 in 52 images. Border filtering can reject a true clipped object.
  Human masks are needed for the primary plate. Forecast error against the
  same algorithm is not absolute biological accuracy.
- Re-extracting the 4TU images reproduced both original MV3 search tables.
  Same-condition mean normalized RMSE was 0.2127 for the selector and
  0.2121 for its historical normalized profile. On the same 900 issues the
  new Gaussian rule scored 0.2247 versus 0.2026 for the proportional profile.
  Gaussian errors were 0.112, 0.141 and 0.421 initial radii for control,
  MMP inhibitor and TGF-β. Cross-condition selector error was 0.4685.

## Do early features add regrowth information?

[Secondary design](experiments/growth/regrowth_design.md). Separate from the
growth task, train on 2,321 March wells and test 2,586 June wells on 44 plates.
Exclude plate 21, 73 missing diagnosis labels and two ambiguous records.
The event is a recorded DaysofRelapse, earliest day 7, latest day 49. Models
never use that field as a predictor. A source-negative record has no documented
event, not a guarantee of lifetime control. Use separate logistic models by
line, with a fixed unit L2 penalty and training-only scaling. Compare protocol
metadata alone with pre-event intensity and texture features and their changes.
These features describe the field and are not measurements of viable cells.

| Model | ROC AUC | Brier loss | Mean AUC within 20 mixed arms |
|---|---:|---:|---:|
| Line prevalence | 0.561 | 0.244 | 0.500 |
| Protocol only | 0.992 | 0.045 | 0.500 |
| Protocol + day 0 | 0.990 | 0.072 | 0.485 |
| Protocol + through day 3 | 0.985 | 0.085 | 0.565 |
| Protocol + through day 5 | 0.985 | 0.056 | 0.567 |

The day-5 model predicted 33.9% events versus 39.0% observed. Brier loss
worsened by 0.0110 (95% plate-bootstrap difference 0.0004–0.0254). Within-arm
AUC was 0.421 for FaDu and 0.664 for SAS. Most discrimination came from
separating conditions. The score cannot reliably personalize treatment.
This is a held-out experiment within the same archive, not external clinical
validation. We did not reproduce or claim superiority over the published classifier.

## Sources and interpretation

- [Shojaee et al., data](https://doi.org/10.6019/S-BIAD2312) and
  [study](https://doi.org/10.3389/fonc.2026.1963090) motivate the separate
  experiment split and within-arm evaluation.
- [Chen et al.](https://doi.org/10.3390/cancers13133168) describe the assays.
  Their volumetric and control endpoints require their own definitions.
- [Streller et al.](https://doi.org/10.1093/gigascience/giaf027) and
  [expert masks](https://doi.org/10.6019/S-BIAD1637) document the debris problem.
- [van der Net et al.](https://doi.org/10.1016/j.isci.2024.111424) and
  [4TU data](https://doi.org/10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c)
  provide the distinct MV3 invasion track.
- [Browning and Simpson](https://doi.org/10.1371/journal.pcbi.1010844) motivate
  fitting only quantities supported by the observations.
- [Yankeelov et al.](https://doi.org/10.1016/j.isci.2023.108589) discuss sequential
  data assimilation. This work replays observations offline and has no live
  microscope connection or intervention loop.
