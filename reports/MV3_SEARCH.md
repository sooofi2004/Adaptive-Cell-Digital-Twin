# Which reference histories help predict MV3 radius?

**Takeaway.** The selector reached 0.213 R₀ mean spheroid RMSE. The anchored
group profile reached 0.212. The selector's nominal 90% bands covered only
80.2% of the targets. Keep the decelerating default and use the selector
as a research comparison. The source data were already familiar from the
[online study](MV3_ONLINE.md). This extension is exploratory.

The [follow-up validation](MV3_VALIDATION.md) checks the original decision
criteria, screens for re-encoded duplicates and separately scores a short
field from the same release.

## Held-out results

Each row averages within-spheroid RMSE in initial-radius units. Each of 15
spheroids contributed 60 forecasts from hours 4, 8, 12 and 16 through hour
25. There are five spheroids per arm. The 900 targets are correlated.

| Model | All | Control | MMP inhibitor | TGF-β |
|---|---:|---:|---:|---:|
| Decelerating default | 0.289 | 0.083 | 0.058 | 0.724 |
| Persistence | 0.416 | 0.298 | 0.226 | 0.724 |
| Anchored group profile | 0.212 | 0.108 | 0.091 | 0.437 |
| Two nearest histories | 0.228 | 0.101 | 0.095 | 0.488 |
| Damped area rate | 0.388 | 0.227 | 0.163 | 0.775 |
| Selector | 0.213 | 0.084 | 0.064 | 0.490 |
| Adaptive profile, separate comparison | 0.214 | 0.096 | 0.094 | 0.453 |

Selection improved on deceleration for 8/15 spheroids. The mean paired
reduction was 0.076 R₀ with a 95% bootstrap interval of −0.086 to 0.224
(10,000 resamples of whole spheroids, seed 42). Against the anchored profile
it won 7/15 with mean reduction −0.00057 R₀. Coverage was 84.0%, 77.7%
and 79.0% across the three arms. The [promotion criteria](experiments/mv3_online/protocol.md)
failed. At a one-hour lead, deceleration also had lower error, 0.062 vs 0.076.

The selector chose deceleration for 503 targets, the group profile for 236,
neighbors for 93, persistence for 35 and the radial model for 33. At hour
12 with a six-hour lead, the same neighbor rule produced 166.4 px against
166.1 observed for control/S3, but 45.6 px against 125.9 for tgf_beta/S1.
A similar early trajectory does not establish that the same later disruption
will be observed. These cases illustrate the spread of errors.

In the separate leave-one-condition-out check the selector averaged 0.468
versus 0.416 for persistence and 0.388 for damped area rate. Overall coverage
fell to 71.0% and to 14.0% in held-out TGF-β. Do not rely on the bands when
transferring between conditions. No independent MV3 forecast cohort
was available. A [separate FaDu experiment](EXTERNAL_MASKS.md) checks
the segmentation step only.

[Protocol](experiments/mv3_online/search_protocol.md) ·
[LOSO by origin, horizon and sample](experiments/mv3_online/search/loso.csv) ·
[Paired comparisons](experiments/mv3_online/search/loso_paired.csv) ·
[Transfer](experiments/mv3_online/search/loco.csv) ·
[Reproduction and presentation](../docs/MV3_ONLINE.md#similarity-search-and-model-selection)
