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

### twin_seeds

8 folds × 5 residual-sampling seeds.

Per fold (mean and spread over seeds):

| experiment | geometry | uncorrected | selected_mean | selected_sd_over_seeds | change_mean | change_min | change_max |
|---|---|---|---|---|---|---|---|
| 1 | circular | 344 | 333 | 0.06 | -11.1 | -11.2 | -11.1 |
| 2 | circular | 331 | 326 | 0.12 | -5.1 | -5.24 | -4.96 |
| 3 | triangular | 306 | 300 | 0.21 | -6.72 | -7.05 | -6.48 |
| 4 | triangular | 310 | 299 | 0.92 | -11.4 | -11.9 | -9.74 |
| 5 | circular | 345 | 339 | 0.12 | -5.95 | -6.15 | -5.84 |
| 6 | circular | 381 | 333 | 0.22 | -48 | -48.2 | -47.7 |
| 7 | triangular | 296 | 289 | 0.15 | -7.63 | -7.78 | -7.42 |
| 8 | triangular | 290 | 275 | 0.12 | -15.5 | -15.6 | -15.3 |

Fold-mean primary RMSE for each seed:

| seed | uncorrected | selected | change |
|---|---|---|---|
| 0 | 326 | 312 | -14 |
| 1 | 326 | 312 | -14 |
| 2 | 326 | 312 | -14 |
| 3 | 326 | 312 | -13.9 |
| 4 | 326 | 312 | -13.7 |

Variability of the change (selected − uncorrected, cells mm⁻²):

- SD over seeds of the fold-mean change: 0.14
- mean over folds of the within-fold SD over seeds: 0.24
- SD over folds of the seed-mean change: 14.19
- SD over origins of the mean change: 3.06
- folds improved / worsened (seed means): 8 / 0
- fold-seed pairs improved / worsened: 40 / 0

Change by horizon (all folds, seeds and origins):

| bin | mean | std | count |
|---|---|---|---|
| (0, 2] | 3.49 | 6.88 | 1200 |
| (2, 4] | -3.7 | 11.6 | 1200 |
| (4, 8] | -8.62 | 21.4 | 2400 |
| (8, 12] | -14.5 | 29.3 | 2080 |
| (12, 16] | -22.9 | 31 | 1600 |
| (16, 24] | -34.7 | 41.6 | 1680 |

Selected strategy counts: {'geometry': 40}.

Selected penalties (counts over folds × seeds):

| index | pooled | geometry |
|---|---|---|
| 0 | 5 | 0 |
| 0.001 | 20 | 22 |
| 0.01 | 15 | 17 |
| 0.1 | 0 | 1 |

- pooled λ at lower edge (0): 5 of 40
- geometry λ at lower edge (0): 0 of 40
- pooled λ at upper edge (1000): 0 of 40
- geometry λ at upper edge (1000): 0 of 40

Coefficients of the selected model (standardised features, target in units of 10⁴ cells mm⁻²):

| index | mean | sd_within_fold_over_seeds | sd_across_folds | sign_over_folds |
|---|---|---|---|---|
| u | 0.0047 | 0.0007 | 0.0035 | 8+/0- |
| u2 | -0.008 | 0.0008 | 0.0073 | 0+/8- |
| lap | 0.0006 | 0.0001 | 0.0004 | 8+/0- |
| h | -0.0025 | 0.0001 | 0.0006 | 0+/8- |
| h*u | 0.0036 | 0.0005 | 0.0041 | 7+/1- |
| h*u2 | 0.0013 | 0.0004 | 0.0039 | 5+/3- |
| h*lap | -0.0026 | 0.0001 | 0.0015 | 0+/8- |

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

### Residual structure (outer test forecasts, seed 0; means over folds and origins)

| forecaster | model | spatial_lag1 | temporal_lag1 | bias | rms | correction_rms | correction_spatial_lag1 |
|---|---|---|---|---|---|---|---|
| offline | none | 0.437 | 0.866 | 42.8 | 334 | 110 | nan |
| offline | selected | 0.421 | 0.857 | -0.046 | 316 | 110 | 0.974 |
| twin | none | 0.442 | 0.866 | 14.1 | 334 | 108 | nan |
| twin | selected | 0.424 | 0.858 | -1.85 | 317 | 108 | 0.955 |

Condition number of the standardised training design (7 features): offline median 37 (range 37–38), twin median 36 (range 36–37).

Mean feature correlation (offline):

| index | u | u2 | lap | h | h*u | h*u2 | h*lap |
|---|---|---|---|---|---|---|---|
| u | 1 | 0.98 | -0.27 | 0.11 | 0.74 | 0.74 | -0.4 |
| u2 | 0.98 | 1 | -0.27 | 0.09 | 0.72 | 0.76 | -0.38 |
| lap | -0.27 | -0.27 | 1 | -0 | -0.16 | -0.15 | 0.54 |
| h | 0.11 | 0.09 | -0 | 1 | 0.56 | 0.51 | -0 |
| h*u | 0.74 | 0.72 | -0.16 | 0.56 | 1 | 0.99 | -0.39 |
| h*u2 | 0.74 | 0.76 | -0.15 | 0.51 | 0.99 | 1 | -0.38 |
| h*lap | -0.4 | -0.38 | 0.54 | -0 | -0.39 | -0.38 | 1 |
