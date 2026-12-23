# MV3 online replay and held-out evaluation

**Decision.** Keep `repo_decelerating` as the default. The adaptive forecast has lower average error in this dataset, but only 7 of 15 spheroids improve. The paired interval crosses zero, MMP-inhibitor error increases, and the simpler fixed profile performs at least as well. The contribution is a resumable state and a complete prediction history.

[Protocol](experiments/mv3_online/protocol.md) · [Generated summary](experiments/mv3_online/summary.md) · [Model card and guide](../docs/MV3_ONLINE.md) · [Fold manifest](experiments/mv3_online/loso/manifest.json)

## Observation and forecast cycle

```mermaid
flowchart TD
    A["Verified 4TU frames"] --> B["Reveal one frame"]
    B --> C["Measure against frame zero"]
    C --> D{"Valid frame?"}
    D -->|No| E["Reject without state change"]
    D -->|Yes| F["Match every due timestamp"]
    F --> G["Append scores"]
    F --> H["Update state and slope gates"]
    I["Outer training spheroids"] --> J["Fit condition profiles"]
    I --> K["Cross-fit residual widths"]
    J --> H
    K --> L["Issue forecasts"]
    H --> L
    L --> M["Write ledger and checkpoint"]
    M --> B
    M -->|Restart| N["Verify visible prefix"]
    N --> H
```

The previous CSIDT interface scored a previous forecast at the next selected origin. The new engine settles every matching issue, even across overlapping horizons. Missing hours leave unmatched predictions unscored. It saves the complete visible feature history, current estimates, parameter bounds, identifiability status, fold provenance, intervals and a separate score log. A restore requires a visible-time limit and deterministic reconstruction of the saved records.

**Example from TGF-β S2.** At hour 8 the measured radius was 144.55 px. The adaptive one-hour prediction was 143.12 px (empirical band 130.72–155.52). At hour 9 the observed radius was 144.22 px, an absolute error of 1.10 px. The hourly replay then forecast 143.79 px for hour 10. The formal benchmark issues at four registered hours only. All 15 LOSO and 15 transfer replays restored their hour-8 checkpoint before continuing.

![TGF-beta S2 trajectories, bands and local slope estimates](experiments/mv3_online/replay.png)

One held-out spheroid. The vertical line separates the visible prefix from later measurements. The shaded region is the adaptive empirical band. The slope panel shows successive fits as more observations become available. Speed gaps reflect censoring.

## Evidence and split

The 851,860,211-byte [4TU archive](https://doi.org/10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c) matched the registered MD5. Preparation compared every selected image byte with the archive. It verified 17 full hourly series of 26 frames (512 × 512), excluding the separate truncated TGF-β stack. Prefix QC at hour 4 rejected MMP-inhibitor S1 and S3. The other 15 match the historical cohort. Later drops remain in the evaluation. The historical comparator script still performs retrospective QC. The evaluator checks identical identities, origins and horizons, and verifies the normalized decelerating errors against an independent online replay.

Each outer fold excludes the test spheroid. Four same-condition peers determine the profile and decelerating prior. The other 14 spheroids provide inner held-out errors, each predicted without itself or the outer target. Every origin uses the target's own frame-zero scale and revealed prefix only. The cached features are independent of later frames. Extraction passes only frame zero and the current frame to each legacy API and discards batch QC. Preprocessing and the app can hold future measurements on disk or in memory. The estimator receives one observation per call.

Forecasts start at 4, 8, 12 and 16 h and end at 25 h, giving 60 targets per spheroid and 900 paired radius comparisons per method. At each aggregation level, compute RMSE within each spheroid and average over spheroids. R₀ is the first nominal connected radius. Paired intervals use 10,000 resamples of the 15 spheroid differences with seed 42. The biological sample size is 15. Shared training folds and unknown batch structure limit inference.

## Radius error

| Model | RMSE / R₀ | MAE / R₀ |
|---|---:|---:|
| Fixed condition profile | 0.2121 | 0.1725 |
| Adaptive profile | 0.2143 | 0.1729 |
| Decelerating default | 0.2885 | 0.2327 |
| Diffusive | 0.3002 | 0.2418 |
| Constant front with onset | 0.3466 | 0.2796 |
| Pooled condition prior | 0.3933 | 0.3681 |
| Persistence | 0.4161 | 0.3378 |
| Sequential CSIDT | 0.4165 | 0.3233 |
| Three-frame constant slope | 0.8140 | 0.5897 |

[All 12 methods](experiments/mv3_online/loso/radius_overall.csv) · [Paired differences](experiments/mv3_online/loso/paired.csv) · [Leave one origin out](experiments/mv3_online/loso/leave_origin_out.csv)

The mean reduction against deceleration was 0.0742 R₀ (95% interval −0.0815 to 0.2279). It remained positive on dropping any single origin or spheroid. The adaptive method trailed the fixed profile by 0.0022 R₀. Reproducing the Phase 13 settings gives CSIDT 0.4165 and raw/adjusted coverage 39.2%/90.9%. The 0.412 and 39.6%/94.2% historical figures refer to earlier results. The new bands use a separate residual procedure.

| Subset | Default RMSE | Adaptive RMSE | Adaptive coverage | Mean width |
|---|---:|---:|---:|---:|
| Control (5) | 0.083 | 0.096 | 100% | 1.046 |
| MMP inhibitor (5) | 0.058 | 0.094 | 100% | 1.046 |
| TGF-β (5) | 0.724 | 0.453 | 65.7% | 0.836 |
| 1 h | 0.062 | 0.063 | 86.7% | 0.324 |
| 3 h | 0.139 | 0.128 | 88.3% | 0.684 |
| 6 h | 0.219 | 0.181 | 91.7% | 0.882 |
| 12 h | 0.362 | 0.230 | 88.9% | 1.074 |
| 21 h | 0.396 | 0.260 | 86.7% | 1.396 |

Errors and widths in R₀. Every horizon covers 15 spheroids. Four origins contribute through hour 9, three through 13, two through 17 and one thereafter. [All horizon × condition results](experiments/mv3_online/loso/radius_joint.csv).

![Multi-horizon RMSE, treatment, coverage and width](experiments/mv3_online/comparison.png)

Coverage averaged 88.6% at nominal 90%, width 0.976 R₀, interval score 1.744 R₀. Deceleration with the same cross-fitting procedure reached 87.6%, width 1.606 and score 2.305. Pooled bands overcover two arms and miss many TGF-β observations. They provide no guaranteed coverage.

![Individual spheroid comparisons](experiments/mv3_online/individual.png)

[Per-spheroid table](experiments/mv3_online/loso/radius_spheroid.csv). The TGF-β S1 error rose from 0.121 to 0.789 R₀ with only 23.3% coverage. Its four training peers all lose segmented core, so their profile predicts a collapse that never occurs in S1. Conversely S4 improves from 1.009 to 0.424, while missing the hour-8 event criterion. In MMP S4 the regression from 0.036 to 0.122 is material. Its first radius is only about 60 px and a normalized peer trajectory scales growth differently from a displacement in pixels. No post-hoc corrections were fitted.

## Core loss, extent and dispersion

The event is two consecutive hourly nominal core areas below one quarter of initial area. From hour 8, the default missed all four events. The adaptive model detected S2 two hours late and S3 on time, missed S4 and S5 and falsely flagged S1. Sensitivity was 2/4, specificity 10/11 and precision 2/3. Mean absolute timing error was one hour for the two true positives. [Event times](experiments/mv3_online/loso/events.csv).

Visual inspection of the control and TGF-β S2 overlays at hours 0, 12 and 25 exposed a failure mode. At hour 25 in TGF-β S2 the mask selects a small fragment despite a larger dark region. The component identity may change. The event describes segmentation and cannot establish cell death or physical loss of the biological core.

The Phase 16 checks reproduced 56 spatial edge flags, 50 core-border flags and 45 denominator warnings. The nominal extent check flagged 99 frames, with 107 in the union. At hour 25 after excluding spatial edge flags, median TGF-β burden was 4.08 vs control 0.059, while dispersed texture area was 4,338 vs 4,696 px² (4 vs 3 spheroids). The high ratio is sensitive to the denominator. The prefix permutation check again gave 19 of 240 intervals with p ≤ 0.05 through hour 16. Adjacent sectors and repeated intervals are dependent.

[Native-unit outcomes](experiments/mv3_online/loso/native_overall.csv). Adaptive RMSE was 18.52 px for connected radius, 28.18 px for extent, 10,972 px² for occupied texture, 2,510 px² for dispersed texture and 11,008 px² for connected area. Apparent speed RMSE was 5.74 px/h on 466 valid comparisons (13 spheroids). Sector error was 37.15 px on 5,981 paired sector readings (14 spheroids). Persistence beat the adaptive model on extent and dispersed area. Censoring changes the available sample by outcome.

### Sensitivity of the measured event to segmentation

After inspecting the S2 overlays, we repeated the measurement at the three
thresholds already used for Phase 16 sensitivity analysis. This is a post-hoc
diagnostic. No threshold was selected from these results. The cohort, nominal
event, predictions, calibration and performance tables remain frozen.

The table gives the first hour of two consecutive low-area observations after
hour 8. Each threshold uses its own initial connected area as the denominator.
A dash means no event through hour 25. None of the ten control or MMP-inhibitor
spheroids met the criterion at any threshold.

| TGF-β spheroid | k = 2.5 | k = 3.0 (nominal) | k = 3.5 | Nominal pairs with zero overlap, out of 25 |
|---|---:|---:|---:|---:|
| S1 | — | — | — | 0 |
| S2 | 16 | 16 | 15 | 6 |
| S3 | 20 | 16 | 12 | 1 |
| S4 | 17 | 15 | 13 | 0 |
| S5 | — | 18 | 17 | 0 |

Three events persist at all three thresholds. The onset for S3 shifts by eight
hours, and S5 has no event at k = 2.5. The one-hour timing error above therefore
measures agreement with one segmentation convention. It cannot establish
one-hour precision for a biological event.

For each of 375 successive frame pairs per threshold, we compared the selected
masks in the original image coordinates. At nominal k, seven pairs share no
pixels, all in S2 and S3. At k = 2.5 and 3.5 the counts are zero and 17.
These are repeated observations from the same 15 spheroids. Differences can
reflect motion, fragmentation or a different component being selected. Mask
overlap alone cannot distinguish them. The 16–17 h pair in TGF-β S2 is a useful
case to inspect before annotating the component by hand.

[All spheroids and thresholds](experiments/mv3_online/mask_continuity.csv) ·
[How to reproduce and inspect the masks](../docs/MV3_ONLINE.md#inspect-the-measured-core)

## Transfer and next experiment

In [exploratory leave-one-condition-out replay](experiments/mv3_online/loco/radius_overall.csv), the two other arms supplied a pooled prior. Inner calibration held out an entire remaining arm. Adaptive RMSE rose to 0.630 R₀ versus 0.483 for pooled deceleration and 0.416 for persistence, with 72.8% adaptive coverage. The TGF-β holdout reached 0.966 R₀ and 18.3% coverage. These three splits show poor transfer. An independent, pixel-calibrated batch with blinded serial masks and component tracking would test whether segmentation failure or real morphological change drives the largest errors.
