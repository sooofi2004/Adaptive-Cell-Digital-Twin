# Phase 4 tables

Primary metric as in configs/track_a_protocol.yaml. Descriptive; experiments are the independent units.

### offline_seeds

8 folds × 5 residual-sampling seeds.

Per fold (mean and spread over seeds):

| experiment | geometry | uncorrected | selected_mean | selected_sd_over_seeds | change_mean | change_min | change_max |
|---|---|---|---|---|---|---|---|
| 1 | circular | 353 | 330 | 0.05 | -22.6 | -22.7 | -22.6 |
| 2 | circular | 336 | 326 | 0.13 | -10.3 | -10.4 | -10.1 |
| 3 | triangular | 303 | 298 | 0.38 | -4.55 | -5.09 | -4.17 |
| 4 | triangular | 302 | 296 | 0.1 | -6.15 | -6.29 | -6.05 |
| 5 | circular | 350 | 338 | 0.15 | -12.1 | -12.3 | -11.9 |
| 6 | circular | 388 | 333 | 0.21 | -55 | -55.2 | -54.7 |
| 7 | triangular | 290 | 286 | 0.17 | -4.2 | -4.37 | -4.01 |
| 8 | triangular | 282 | 272 | 0.12 | -9.77 | -9.89 | -9.58 |

Fold-mean primary RMSE for each seed:

| seed | uncorrected | selected | change |
|---|---|---|---|
| 0 | 326 | 310 | -15.6 |
| 1 | 326 | 310 | -15.7 |
| 2 | 326 | 310 | -15.6 |
| 3 | 326 | 310 | -15.5 |
| 4 | 326 | 310 | -15.5 |

Variability of the change (selected − uncorrected, cells mm⁻²):

- SD over seeds of the fold-mean change: 0.07
- mean over folds of the within-fold SD over seeds: 0.16
- SD over folds of the seed-mean change: 16.96
- SD over origins of the mean change: 3.52
- folds improved / worsened (seed means): 8 / 0
- fold-seed pairs improved / worsened: 40 / 0

Change by horizon (all folds, seeds and origins):

| bin | mean | std | count |
|---|---|---|---|
| (0, 2] | 2.84 | 6.58 | 1200 |
| (2, 4] | -3.06 | 12.8 | 1200 |
| (4, 8] | -9.53 | 23.3 | 2400 |
| (8, 12] | -16 | 32.6 | 2080 |
| (12, 16] | -23.5 | 36.1 | 1600 |
| (16, 24] | -34.7 | 49.4 | 1680 |

Selected strategy counts: {'geometry': 40}.

Selected penalties (counts over folds × seeds):

| index | pooled | geometry |
|---|---|---|
| 0 | 24 | 0 |
| 1e-05 | 1 | 0 |
| 0.0001 | 3 | 0 |
| 0.001 | 10 | 2 |
| 0.01 | 2 | 38 |

- pooled λ at lower edge (0): 24 of 40
- geometry λ at lower edge (0): 0 of 40
- pooled λ at upper edge (1000): 0 of 40
- geometry λ at upper edge (1000): 0 of 40

Coefficients of the selected model (standardised features, target in units of 10⁴ cells mm⁻²):

| index | mean | sd_within_fold_over_seeds | sd_across_folds | sign_over_folds |
|---|---|---|---|---|
| u | 0.0046 | 0.0006 | 0.0019 | 8+/0- |
| u2 | -0.0058 | 0.0007 | 0.0062 | 2+/6- |
| lap | -0.0002 | 0.0001 | 0.0003 | 4+/4- |
| h | -0.001 | 0 | 0.0001 | 0+/8- |
| h*u | 0.0052 | 0.0004 | 0.0016 | 8+/0- |
| h*u2 | 0.0001 | 0.0005 | 0.0052 | 4+/4- |
| h*lap | 0.0018 | 0.0001 | 0.0011 | 8+/0- |

### Feature subsets (offline, seed 0, each with its own nested selection)

| feature_set | selected | change | improved | worsened | none_chosen |
|---|---|---|---|---|---|
| full | 310 | -15.6 | 8 | 0 | 0 |
| no_curvature | 311 | -14.8 | 8 | 0 | 0 |
| no_horizon | 314 | -11.6 | 8 | 0 | 0 |
| density_only | 314 | -11.3 | 8 | 0 | 0 |
| horizon_only | 317 | -8.26 | 7 | 1 | 0 |

### Extrapolation in time (correction refitted on residual horizons ≤ 8 h)

| window | full_window | none | short_window |
|---|---|---|---|
| > 8 h | 352 | 376 | 366 |
| ≤ 8 h | 264 | 269 | 263 |

Beyond 8 h, short-window correction vs uncorrected: improved 3 / worsened 5 folds; vs full-window correction: 14.0 cells mm⁻² on average.
