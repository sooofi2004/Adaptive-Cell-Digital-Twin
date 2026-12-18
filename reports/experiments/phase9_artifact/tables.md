# Phase 7 tables

Primary RMSE in cells mm⁻² (mean over horizons, then origins 6–48, then the 8 held-out experiments with equal weight; seeds averaged within an experiment). 'better/worse' counts experiments against the strongest baseline (`offline_static_corrected`) in the same setting.

## All methods by setting

| setting | method | RMSE | SD over experiments | SD over seeds | baseline_method | Δ vs baseline | better/worse | MAE | rel. L2 | front (µm) | coverage90 | width90 | spread-error corr | origin RMSE | origin cov90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | persistence | 642.0 | 70.8 | — | offline_rawframe_corrected | 331.9 | 0/8 | 408.6 | 0.407 | 212.8 | — | — | — | 93.3 | 0.979 |
| full | offline_rawframe | 325.7 | 37.1 | — | offline_rawframe_corrected | 15.6 | 0/8 | 205.6 | 0.211 | 57.6 | — | — | — | 93.3 | 0.979 |
| full | offline_rawframe_corrected | 310.1 | 24.9 | — | — | — | — | — | — | — | — | — | — | — | — |
| full | offline_static | 370.0 | 45.2 | — | offline_rawframe_corrected | 59.9 | 0/8 | 262.2 | 0.238 | 75.1 | — | — | — | 93.3 | 0.979 |
| full | offline_static_corrected | 348.0 | 49.3 | — | offline_rawframe_corrected | 37.9 | 0/8 | 227.9 | 0.226 | 70.0 | — | — | — | — | — |
| full | kf_identity | 657.5 | 72.0 | — | offline_rawframe_corrected | 347.4 | 0/8 | 409.1 | 0.418 | 205.2 | 0.710 | 875.1 | 0.488 | 42.3 | 0.998 |
| full | kf_noQ | 368.7 | 24.6 | — | offline_rawframe_corrected | 58.6 | 0/8 | 262.8 | 0.240 | 67.7 | 0.588 | 475.4 | 0.326 | 216.9 | 0.801 |
| full | kf_state | 330.6 | 34.4 | — | offline_rawframe_corrected | 20.5 | 0/8 | 221.3 | 0.214 | 58.1 | 0.862 | 892.9 | 0.482 | 42.0 | 0.999 |
| full | kf_disc | 381.9 | 26.6 | — | offline_rawframe_corrected | 71.7 | 0/8 | 269.9 | 0.251 | 84.8 | 0.868 | 1090.4 | 0.451 | 42.4 | 0.999 |
| full | kf_disc_gated | 381.9 | 26.6 | — | offline_rawframe_corrected | 71.7 | 0/8 | 269.9 | 0.251 | 84.8 | 0.868 | 1090.4 | 0.451 | 42.4 | 0.999 |
| full | kf_disc_allparams | 382.0 | 34.5 | — | offline_rawframe_corrected | 71.9 | 0/8 | 271.8 | 0.252 | 85.1 | 0.870 | 1121.0 | 0.439 | 42.4 | 0.999 |
| full | kf_state_subspace | 330.6 | 34.4 | — | offline_rawframe_corrected | 20.5 | 0/8 | 221.3 | 0.214 | 58.1 | 0.862 | 892.9 | 0.482 | 42.0 | 0.999 |
| rand10 | persistence | 661.2 | 87.3 | 1.1 | offline_static_corrected | 261.7 | 0/8 | 429.4 | 0.421 | 221.9 | — | — | — | 329.4 | 0.862 |
| rand10 | offline_static | 459.0 | 60.2 | 4.4 | offline_static_corrected | 59.5 | 0/8 | 331.1 | 0.300 | 115.3 | — | — | — | 329.4 | 0.862 |
| rand10 | offline_static_corrected | 399.4 | 71.0 | 0.9 | — | — | — | 265.4 | 0.260 | 88.6 | — | — | — | — | — |
| rand10 | kf_identity | 684.6 | 73.1 | 2.1 | offline_static_corrected | 285.1 | 0/8 | 432.4 | 0.437 | 236.1 | 0.695 | 882.2 | 0.493 | 279.6 | 0.896 |
| rand10 | kf_noQ | 460.7 | 39.9 | 2.6 | offline_static_corrected | 61.3 | 1/7 | 346.9 | 0.298 | 113.2 | 0.546 | 563.0 | 0.201 | 256.1 | 0.802 |
| rand10 | kf_state | 410.1 | 43.2 | 0.9 | offline_static_corrected | 10.7 | 2/6 | 303.2 | 0.265 | 90.1 | 0.772 | 900.9 | 0.317 | 227.9 | 0.925 |
| rand10 | kf_disc | 440.1 | 33.2 | 3.5 | offline_static_corrected | 40.7 | 3/5 | 334.5 | 0.286 | 109.5 | 0.788 | 1107.5 | 0.248 | 227.8 | 0.925 |
| rand10 | kf_disc_gated | 440.1 | 33.2 | 3.5 | offline_static_corrected | 40.7 | 3/5 | 334.5 | 0.286 | 109.5 | 0.788 | 1107.5 | 0.248 | 227.8 | 0.925 |
| rand10 | kf_disc_allparams | 494.3 | 34.9 | 14.6 | offline_static_corrected | 94.9 | 1/7 | 381.3 | 0.320 | 137.6 | 0.748 | 1152.8 | 0.109 | 230.4 | 0.919 |
| rand10 | kf_state_subspace | 410.1 | 43.2 | 0.9 | offline_static_corrected | 10.7 | 2/6 | 303.2 | 0.265 | 90.1 | 0.772 | 900.9 | 0.317 | 227.9 | 0.925 |
| rand02 | persistence | 671.8 | 100.2 | 3.8 | offline_static_corrected | 236.9 | 0/8 | 442.4 | 0.427 | 223.9 | — | — | — | 378.3 | 0.861 |
| rand02 | offline_static | 508.4 | 65.8 | 1.6 | offline_static_corrected | 73.6 | 0/8 | 365.9 | 0.335 | 140.1 | — | — | — | 378.3 | 0.861 |
| rand02 | offline_static_corrected | 434.9 | 73.3 | 8.5 | — | — | — | 291.0 | 0.284 | 105.0 | — | — | — | — | — |
| rand02 | kf_identity | 714.7 | 79.4 | 2.9 | offline_static_corrected | 279.8 | 0/8 | 458.7 | 0.457 | 259.5 | 0.678 | 896.4 | 0.509 | 356.7 | 0.843 |
| rand02 | kf_noQ | 571.4 | 55.4 | 7.5 | offline_static_corrected | 136.5 | 0/8 | 437.8 | 0.372 | 171.6 | 0.538 | 684.7 | 0.118 | 315.2 | 0.800 |
| rand02 | kf_state | 505.6 | 53.5 | 9.4 | offline_static_corrected | 70.7 | 0/8 | 384.2 | 0.327 | 138.5 | 0.694 | 916.0 | 0.185 | 294.3 | 0.872 |
| rand02 | kf_disc | 525.4 | 54.0 | 11.6 | offline_static_corrected | 90.5 | 0/8 | 405.5 | 0.340 | 152.2 | 0.723 | 1133.7 | 0.131 | 294.2 | 0.871 |
| rand02 | kf_disc_gated | 525.4 | 54.0 | 11.6 | offline_static_corrected | 90.5 | 0/8 | 405.5 | 0.340 | 152.2 | 0.723 | 1133.7 | 0.131 | 294.2 | 0.871 |
| rand02 | kf_disc_allparams | 549.6 | 47.8 | 19.2 | offline_static_corrected | 114.7 | 0/8 | 424.4 | 0.356 | 165.0 | 0.715 | 1192.3 | 0.072 | 295.9 | 0.867 |
| rand02 | kf_state_subspace | 505.6 | 53.5 | 9.4 | offline_static_corrected | 70.7 | 0/8 | 384.2 | 0.327 | 138.5 | 0.694 | 916.0 | 0.185 | 294.3 | 0.872 |
| rows10 | persistence | 671.2 | 95.6 | 0.0 | offline_static_corrected | 251.7 | 0/8 | 435.7 | 0.427 | 226.1 | — | — | — | 349.8 | 0.855 |
| rows10 | offline_static | 476.5 | 54.6 | 0.0 | offline_static_corrected | 57.1 | 0/8 | 341.2 | 0.313 | 123.2 | — | — | — | 349.8 | 0.855 |
| rows10 | offline_static_corrected | 419.5 | 62.4 | 0.0 | — | — | — | 276.9 | 0.273 | 99.4 | — | — | — | — | — |
| rows10 | kf_identity | 774.3 | 85.2 | 0.0 | offline_static_corrected | 354.8 | 0/8 | 496.2 | 0.495 | 294.0 | 0.656 | 882.9 | 0.523 | 416.0 | 0.815 |
| rows10 | kf_noQ | 663.2 | 101.2 | 0.0 | offline_static_corrected | 243.8 | 0/8 | 497.5 | 0.439 | 219.2 | 0.523 | 718.0 | 0.090 | 396.9 | 0.760 |
| rows10 | kf_state | 582.8 | 85.6 | 0.0 | offline_static_corrected | 163.4 | 0/8 | 430.9 | 0.386 | 175.0 | 0.652 | 901.4 | 0.200 | 350.8 | 0.829 |
| rows10 | kf_disc | 602.2 | 98.2 | 0.0 | offline_static_corrected | 182.7 | 0/8 | 449.7 | 0.401 | 186.5 | 0.689 | 1107.8 | 0.181 | 348.0 | 0.830 |
| rows10 | kf_disc_gated | 602.2 | 98.2 | 0.0 | offline_static_corrected | 182.7 | 0/8 | 449.7 | 0.401 | 186.5 | 0.689 | 1107.8 | 0.181 | 348.0 | 0.830 |
| rows10 | kf_disc_allparams | 623.4 | 123.4 | 0.0 | offline_static_corrected | 203.9 | 0/8 | 466.3 | 0.416 | 193.4 | 0.686 | 1154.3 | 0.155 | 354.0 | 0.826 |
| rows10 | kf_state_subspace | 582.8 | 85.6 | 0.0 | offline_static_corrected | 163.4 | 0/8 | 430.9 | 0.386 | 175.0 | 0.652 | 901.4 | 0.200 | 350.8 | 0.829 |
| rand10_noisy | persistence | 660.2 | 87.5 | 0.9 | offline_static_corrected | 239.7 | 0/8 | 434.7 | 0.420 | 223.4 | — | — | — | 341.4 | 0.862 |
| rand10_noisy | offline_static | 490.0 | 60.6 | 7.2 | offline_static_corrected | 69.4 | 0/8 | 355.5 | 0.322 | 132.0 | — | — | — | 341.4 | 0.862 |
| rand10_noisy | offline_static_corrected | 420.6 | 66.6 | 4.4 | — | — | — | 281.7 | 0.273 | 98.5 | — | — | — | — | — |
| rand10_noisy | kf_identity | 688.4 | 74.3 | 2.5 | offline_static_corrected | 267.8 | 0/8 | 442.2 | 0.440 | 249.7 | 0.690 | 888.4 | 0.497 | 307.5 | 0.868 |
| rand10_noisy | kf_noQ | 582.0 | 58.3 | 15.4 | offline_static_corrected | 161.4 | 0/8 | 452.8 | 0.379 | 180.7 | 0.500 | 639.7 | 0.100 | 298.0 | 0.786 |
| rand10_noisy | kf_state | 513.8 | 40.0 | 14.0 | offline_static_corrected | 93.3 | 0/8 | 396.6 | 0.333 | 145.2 | 0.679 | 907.5 | 0.135 | 267.3 | 0.885 |
| rand10_noisy | kf_disc | 537.2 | 45.8 | 16.4 | offline_static_corrected | 116.6 | 0/8 | 419.2 | 0.349 | 161.0 | 0.705 | 1119.2 | 0.063 | 268.9 | 0.881 |
| rand10_noisy | kf_disc_gated | 537.2 | 45.8 | 16.4 | offline_static_corrected | 116.6 | 0/8 | 419.2 | 0.349 | 161.0 | 0.705 | 1119.2 | 0.063 | 268.9 | 0.881 |
| rand10_noisy | kf_disc_allparams | 598.8 | 61.5 | 21.7 | offline_static_corrected | 178.3 | 1/7 | 467.6 | 0.389 | 188.6 | 0.682 | 1172.7 | -0.032 | 277.5 | 0.867 |
| rand10_noisy | kf_state_subspace | 513.8 | 40.0 | 14.0 | offline_static_corrected | 93.3 | 0/8 | 396.6 | 0.333 | 145.2 | 0.679 | 907.5 | 0.135 | 267.3 | 0.885 |
| rand10_hourly | persistence | 661.2 | 87.3 | 1.1 | offline_static_corrected | 261.7 | 0/8 | 429.4 | 0.421 | 221.9 | — | — | — | 329.4 | 0.862 |
| rand10_hourly | offline_static | 459.0 | 60.2 | 4.4 | offline_static_corrected | 59.5 | 0/8 | 331.1 | 0.300 | 115.3 | — | — | — | 329.4 | 0.862 |
| rand10_hourly | offline_static_corrected | 399.4 | 71.0 | 0.9 | — | — | — | 265.4 | 0.260 | 88.6 | — | — | — | — | — |
| rand10_hourly | kf_identity | 696.1 | 76.5 | 0.7 | offline_static_corrected | 296.7 | 0/8 | 443.9 | 0.445 | 246.4 | 0.686 | 886.8 | 0.501 | 328.3 | 0.860 |
| rand10_hourly | kf_noQ | 510.2 | 51.1 | 4.1 | offline_static_corrected | 110.8 | 0/8 | 384.9 | 0.332 | 138.5 | 0.556 | 637.7 | 0.185 | 289.1 | 0.810 |
| rand10_hourly | kf_state | 451.3 | 50.4 | 4.3 | offline_static_corrected | 51.9 | 0/8 | 335.2 | 0.292 | 109.5 | 0.738 | 905.5 | 0.273 | 270.0 | 0.891 |
| rand10_hourly | kf_disc | 471.9 | 45.4 | 3.0 | offline_static_corrected | 72.4 | 0/8 | 358.1 | 0.307 | 123.1 | 0.764 | 1113.0 | 0.224 | 268.6 | 0.891 |
| rand10_hourly | kf_disc_gated | 471.9 | 45.4 | 3.0 | offline_static_corrected | 72.4 | 0/8 | 358.1 | 0.307 | 123.1 | 0.764 | 1113.0 | 0.224 | 268.6 | 0.891 |
| rand10_hourly | kf_disc_allparams | 494.9 | 38.4 | 1.0 | offline_static_corrected | 95.5 | 1/7 | 377.7 | 0.322 | 135.3 | 0.751 | 1160.8 | 0.158 | 269.2 | 0.889 |
| rand10_hourly | kf_state_subspace | 451.3 | 50.4 | 4.3 | offline_static_corrected | 51.9 | 0/8 | 335.2 | 0.292 | 109.5 | 0.738 | 905.5 | 0.273 | 270.0 | 0.891 |
| rand30_hourly | persistence | 654.7 | 80.9 | 2.6 | offline_static_corrected | 275.4 | 0/8 | 421.2 | 0.417 | 218.3 | — | — | — | 286.7 | 0.888 |
| rand30_hourly | offline_static | 428.6 | 57.9 | 4.5 | offline_static_corrected | 49.3 | 0/8 | 307.7 | 0.278 | 101.0 | — | — | — | 286.7 | 0.888 |
| rand30_hourly | offline_static_corrected | 379.2 | 65.5 | 2.8 | — | — | — | 250.7 | 0.247 | 80.8 | — | — | — | — | — |
| rand30_hourly | kf_identity | 676.5 | 73.3 | 1.1 | offline_static_corrected | 297.3 | 0/8 | 426.2 | 0.431 | 231.0 | 0.699 | 879.6 | 0.490 | 253.5 | 0.911 |
| rand30_hourly | kf_noQ | 447.4 | 44.3 | 8.4 | offline_static_corrected | 68.2 | 0/8 | 334.0 | 0.290 | 106.8 | 0.553 | 549.3 | 0.226 | 244.4 | 0.808 |
| rand30_hourly | kf_state | 393.7 | 40.0 | 3.8 | offline_static_corrected | 14.5 | 1/7 | 287.0 | 0.254 | 82.4 | 0.788 | 897.8 | 0.345 | 207.7 | 0.937 |
| rand30_hourly | kf_disc | 421.5 | 33.2 | 5.9 | offline_static_corrected | 42.2 | 1/7 | 314.8 | 0.275 | 99.8 | 0.810 | 1100.0 | 0.312 | 207.4 | 0.937 |
| rand30_hourly | kf_disc_gated | 421.5 | 33.2 | 5.9 | offline_static_corrected | 42.2 | 1/7 | 314.8 | 0.275 | 99.8 | 0.810 | 1100.0 | 0.312 | 207.4 | 0.937 |
| rand30_hourly | kf_disc_allparams | 449.1 | 42.4 | 9.0 | offline_static_corrected | 69.8 | 2/6 | 340.8 | 0.293 | 112.9 | 0.786 | 1138.6 | 0.221 | 208.2 | 0.935 |
| rand30_hourly | kf_state_subspace | 393.7 | 40.0 | 3.8 | offline_static_corrected | 14.5 | 1/7 | 287.0 | 0.254 | 82.4 | 0.788 | 897.8 | 0.345 | 207.7 | 0.937 |

## Promotion rule for `kf_disc_gated` against `offline_static_corrected`

| setting | candidate | baseline | (a) lower mean | (b) better in ≥6/8 | experiments better | (c) every seed | promoted |
|---|---|---|---|---|---|---|---|
| full | 381.9 | 348.0 | False | False | 3 | False | False |
| rand10 | 440.1 | 399.4 | False | False | 3 | False | False |
| rand02 | 525.4 | 434.9 | False | False | 0 | False | False |
| rows10 | 602.2 | 419.5 | False | False | 0 | False | False |
| rand10_noisy | 537.2 | 420.6 | False | False | 0 | False | False |
| rand10_hourly | 471.9 | 399.4 | False | False | 0 | False | False |
| rand30_hourly | 421.5 | 379.2 | False | False | 1 | False | False |

## Phase 8 exploratory promotion: identifiable-subspace Twin

`kf_state_subspace` is compared with the matched strongest baseline: `offline_rawframe_corrected` for full-frame observations and `offline_static_corrected` for sparse observations. Promotion additionally requires non-zero parameter directions in at least 6/8 outer folds; a rank-zero run is the state-only Twin, not a parameter-adaptive Twin. This does not revise Phase 7's pre-registered decision.

| setting | candidate | baseline | baseline_method | lower_mean | better_in_≥6_of_8 | experiments_better | every_shared_seed | active_parameter_folds | active_parameter_directions_sum | promoted |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 330.6 | 310.1 | offline_rawframe_corrected | False | False | 0 | False | 0 | 0 | False |
| rand10 | 410.1 | 399.4 | offline_static_corrected | False | False | 2 | False | 0 | 0 | False |
| rand02 | 505.6 | 434.9 | offline_static_corrected | False | False | 0 | False | 0 | 0 | False |
| rows10 | 582.8 | 419.5 | offline_static_corrected | False | False | 0 | False | 0 | 0 | False |
| rand10_noisy | 513.8 | 420.6 | offline_static_corrected | False | False | 0 | False | 0 | 0 | False |
| rand10_hourly | 451.3 | 399.4 | offline_static_corrected | False | False | 0 | False | 0 | 0 | False |
| rand30_hourly | 393.7 | 379.2 | offline_static_corrected | False | False | 1 | False | 0 | 0 | False |

## Phase 9 exploratory promotion: nested state-Twin correction

`twin_state_nested_corrected` is compared with the matched strongest baseline: `offline_rawframe_corrected` for full observations and `offline_static_corrected` for sparse observations. Promotion requires a selected non-zero correction in at least 6/8 outer folds, lower aggregate RMSE, improvement in at least six folds, and lower mean RMSE for every shared seed.

| setting | candidate | baseline | baseline_method | lower_mean | better_in_≥6_of_8 | experiments_better | every_shared_seed | active_correction_folds | promoted |
|---|---|---|---|---|---|---|---|---|---|
| full | 318.1 | 310.1 | offline_rawframe_corrected | False | False | 1 | False | 8 | False |
| rand10 | 372.8 | 399.4 | offline_static_corrected | True | True | 8 | True | 8 | True |
| rand02 | 414.5 | 434.9 | offline_static_corrected | True | True | 7 | True | 8 | True |
| rows10 | 450.8 | 419.5 | offline_static_corrected | False | False | 1 | False | 8 | False |
| rand10_noisy | 411.7 | 420.6 | offline_static_corrected | True | False | 4 | True | 8 | False |
| rand10_hourly | 392.0 | 399.4 | offline_static_corrected | True | False | 3 | True | 8 | False |
| rand30_hourly | 360.0 | 379.2 | offline_static_corrected | True | False | 5 | True | 8 | False |

## Primary RMSE per held-out experiment (seed mean)

| setting | experiment | offline_static | offline_static_corrected | kf_state | kf_disc | kf_disc_gated | kf_state_subspace |
|---|---|---|---|---|---|---|---|
| full | 1 | 468.9 | 447.838 | 358.7 | 384.7 | 384.7 | 358.7 |
| full | 2 | 354.6 | 343.895 | 337.4 | 330.9 | 330.9 | 337.4 |
| full | 3 | 353.1 | 334.556 | 309.3 | 405.7 | 405.7 | 309.3 |
| full | 4 | 345.3 | 324.130 | 307.0 | 399.6 | 399.6 | 307.0 |
| full | 5 | 373.6 | 356.308 | 352.5 | 351.9 | 351.9 | 352.5 |
| full | 6 | 396.4 | 381.683 | 389.0 | 392.1 | 392.1 | 389.0 |
| full | 7 | 341.4 | 298.671 | 301.7 | 402.6 | 402.6 | 301.7 |
| full | 8 | 326.6 | 296.669 | 289.3 | 387.5 | 387.5 | 289.3 |
| rand02 | 1 | 644.3 | 605.226 | 631.1 | 639.3 | 639.3 | 631.1 |
| rand02 | 2 | 438.4 | 404.314 | 451.8 | 455.5 | 455.5 | 451.8 |
| rand02 | 3 | 514.9 | 420.517 | 502.4 | 539.2 | 539.2 | 502.4 |
| rand02 | 4 | 550.1 | 415.262 | 501.0 | 543.4 | 543.4 | 501.0 |
| rand02 | 5 | 453.2 | 438.137 | 498.8 | 503.3 | 503.3 | 498.8 |
| rand02 | 6 | 465.9 | 443.442 | 492.0 | 488.2 | 488.2 | 492.0 |
| rand02 | 7 | 508.4 | 383.244 | 493.3 | 514.8 | 514.8 | 493.3 |
| rand02 | 8 | 492.3 | 368.918 | 474.2 | 519.3 | 519.3 | 474.2 |
| rand10 | 1 | 602.0 | 556.182 | 507.7 | 511.3 | 511.3 | 507.7 |
| rand10 | 2 | 408.0 | 378.939 | 389.2 | 401.4 | 401.4 | 389.2 |
| rand10 | 3 | 451.7 | 370.139 | 391.9 | 447.5 | 447.5 | 391.9 |
| rand10 | 4 | 447.1 | 377.155 | 383.0 | 429.7 | 429.7 | 383.0 |
| rand10 | 5 | 427.5 | 414.227 | 411.5 | 413.7 | 413.7 | 411.5 |
| rand10 | 6 | 438.2 | 426.372 | 429.3 | 425.4 | 425.4 | 429.3 |
| rand10 | 7 | 464.0 | 341.957 | 397.2 | 448.5 | 448.5 | 397.2 |
| rand10 | 8 | 433.2 | 330.601 | 371.2 | 443.4 | 443.4 | 371.2 |
| rand10_hourly | 1 | 602.0 | 556.182 | 570.7 | 574.0 | 574.0 | 570.7 |
| rand10_hourly | 2 | 408.0 | 378.939 | 418.6 | 432.0 | 432.0 | 418.6 |
| rand10_hourly | 3 | 451.7 | 370.139 | 446.7 | 486.5 | 486.5 | 446.7 |
| rand10_hourly | 4 | 447.1 | 377.155 | 426.1 | 459.2 | 459.2 | 426.1 |
| rand10_hourly | 5 | 427.5 | 414.227 | 441.2 | 440.8 | 440.8 | 441.2 |
| rand10_hourly | 6 | 438.2 | 426.372 | 450.9 | 441.1 | 441.1 | 450.9 |
| rand10_hourly | 7 | 464.0 | 341.957 | 446.1 | 477.8 | 477.8 | 446.1 |
| rand10_hourly | 8 | 433.2 | 330.601 | 410.4 | 463.7 | 463.7 | 410.4 |
| rand10_noisy | 1 | 621.4 | 568.661 | 600.6 | 604.2 | 604.2 | 600.6 |
| rand10_noisy | 2 | 429.5 | 398.903 | 475.0 | 493.7 | 493.7 | 475.0 |
| rand10_noisy | 3 | 495.2 | 407.283 | 522.3 | 570.1 | 570.1 | 522.3 |
| rand10_noisy | 4 | 493.4 | 397.678 | 495.4 | 531.2 | 531.2 | 495.4 |
| rand10_noisy | 5 | 436.5 | 431.377 | 483.6 | 484.6 | 484.6 | 483.6 |
| rand10_noisy | 6 | 455.1 | 438.913 | 488.3 | 485.3 | 485.3 | 488.3 |
| rand10_noisy | 7 | 511.3 | 374.742 | 522.8 | 552.0 | 552.0 | 522.8 |
| rand10_noisy | 8 | 477.6 | 346.986 | 522.7 | 576.2 | 576.2 | 522.7 |
| rand30_hourly | 1 | 567.9 | 519.552 | 478.7 | 487.2 | 487.2 | 478.7 |
| rand30_hourly | 2 | 384.3 | 372.234 | 374.5 | 373.7 | 373.7 | 374.5 |
| rand30_hourly | 3 | 417.7 | 356.587 | 383.9 | 434.4 | 434.4 | 383.9 |
| rand30_hourly | 4 | 413.0 | 350.518 | 366.9 | 424.7 | 424.7 | 366.9 |
| rand30_hourly | 5 | 408.2 | 393.253 | 395.4 | 394.4 | 394.4 | 395.4 |
| rand30_hourly | 6 | 424.0 | 408.805 | 420.1 | 409.0 | 409.0 | 420.1 |
| rand30_hourly | 7 | 420.4 | 321.820 | 380.6 | 427.2 | 427.2 | 380.6 |
| rand30_hourly | 8 | 393.3 | 311.205 | 349.7 | 421.2 | 421.2 | 349.7 |
| rows10 | 1 | 602.0 | 560.737 | 645.4 | 644.3 | 644.3 | 645.4 |
| rows10 | 2 | 425.7 | 409.082 | 491.8 | 496.3 | 496.3 | 491.8 |
| rows10 | 3 | 478.7 | 390.855 | 664.5 | 707.9 | 707.9 | 664.5 |
| rows10 | 4 | 484.0 | 389.582 | 574.8 | 607.3 | 607.3 | 574.8 |
| rows10 | 5 | 439.5 | 436.514 | 466.4 | 470.5 | 470.5 | 466.4 |
| rows10 | 6 | 445.2 | 430.270 | 518.0 | 520.6 | 520.6 | 518.0 |
| rows10 | 7 | 472.5 | 363.000 | 702.6 | 737.9 | 737.9 | 702.6 |
| rows10 | 8 | 464.6 | 375.627 | 599.0 | 632.6 | 632.6 | 599.0 |

## RMSE by horizon (mean over experiments, origins, seeds)

| setting | method | (0, 1] | (1, 2] | (2, 4] | (4, 8] | (8, 12] | (12, 16] | (16, 24] |
|---|---|---|---|---|---|---|---|---|
| full | offline_static | 188.0 | 239.8 | 272.1 | 317.0 | 366.6 | 435.4 | 611.6 |
| full | offline_static_corrected | 190.9 | 243.7 | 275.2 | 319.2 | 365.3 | 407.4 | 482.1 |
| full | kf_state | 171.2 | 229.7 | 263.5 | 306.9 | 344.8 | 377.0 | 448.7 |
| full | kf_disc | 171.1 | 228.9 | 262.2 | 309.3 | 378.3 | 495.9 | 703.8 |
| full | kf_disc_gated | 171.1 | 228.9 | 262.2 | 309.3 | 378.3 | 495.9 | 703.8 |
| full | kf_state_subspace | 171.2 | 229.7 | 263.5 | 306.9 | 344.8 | 377.0 | 448.7 |
| rand10 | offline_static | 316.7 | 315.9 | 328.8 | 369.9 | 445.0 | 563.8 | 789.6 |
| rand10 | offline_static_corrected | 311.5 | 314.4 | 326.1 | 358.1 | 403.8 | 453.1 | 538.5 |
| rand10 | kf_state | 247.9 | 267.3 | 291.3 | 336.2 | 398.3 | 494.8 | 704.0 |
| rand10 | kf_disc | 247.9 | 267.3 | 291.8 | 342.5 | 425.6 | 565.6 | 809.2 |
| rand10 | kf_disc_gated | 247.9 | 267.3 | 291.8 | 342.5 | 425.6 | 565.6 | 809.2 |
| rand10 | kf_state_subspace | 247.9 | 267.3 | 291.3 | 336.2 | 398.3 | 494.8 | 704.0 |
| rand02 | offline_static | 360.8 | 357.1 | 369.4 | 415.5 | 500.8 | 631.7 | 855.8 |
| rand02 | offline_static_corrected | 352.0 | 351.1 | 359.3 | 388.6 | 435.1 | 492.8 | 579.8 |
| rand02 | kf_state | 302.5 | 314.8 | 338.1 | 398.4 | 496.6 | 638.0 | 870.4 |
| rand02 | kf_disc | 302.6 | 315.2 | 339.4 | 406.1 | 520.5 | 682.5 | 909.9 |
| rand02 | kf_disc_gated | 302.6 | 315.2 | 339.4 | 406.1 | 520.5 | 682.5 | 909.9 |
| rand02 | kf_state_subspace | 302.5 | 314.8 | 338.1 | 398.4 | 496.6 | 638.0 | 870.4 |
| rows10 | offline_static | 335.4 | 333.3 | 345.0 | 386.1 | 464.6 | 589.1 | 821.9 |
| rows10 | offline_static_corrected | 328.7 | 329.5 | 340.1 | 372.8 | 422.5 | 482.3 | 573.4 |
| rows10 | kf_state | 362.4 | 378.7 | 407.9 | 481.3 | 589.2 | 719.9 | 902.6 |
| rows10 | kf_disc | 358.6 | 374.2 | 405.2 | 489.7 | 622.3 | 776.4 | 961.8 |
| rows10 | kf_disc_gated | 358.6 | 374.2 | 405.2 | 489.7 | 622.3 | 776.4 | 961.8 |
| rows10 | kf_state_subspace | 362.4 | 378.7 | 407.9 | 481.3 | 589.2 | 719.9 | 902.6 |
| rand10_noisy | offline_static | 327.5 | 326.8 | 340.8 | 388.7 | 480.7 | 625.6 | 864.1 |
| rand10_noisy | offline_static_corrected | 322.0 | 323.3 | 334.2 | 368.7 | 420.9 | 483.6 | 592.4 |
| rand10_noisy | kf_state | 282.2 | 300.1 | 328.6 | 397.9 | 509.4 | 668.0 | 903.6 |
| rand10_noisy | kf_disc | 284.2 | 302.7 | 333.1 | 411.3 | 538.5 | 711.2 | 942.4 |
| rand10_noisy | kf_disc_gated | 284.2 | 302.7 | 333.1 | 411.3 | 538.5 | 711.2 | 942.4 |
| rand10_noisy | kf_state_subspace | 282.2 | 300.1 | 328.6 | 397.9 | 509.4 | 668.0 | 903.6 |
| rand10_hourly | offline_static | 316.7 | 315.9 | 328.8 | 369.9 | 445.0 | 563.8 | 789.6 |
| rand10_hourly | offline_static_corrected | 311.5 | 314.4 | 326.1 | 358.1 | 403.8 | 453.1 | 538.5 |
| rand10_hourly | kf_state | 281.2 | 294.9 | 316.9 | 366.5 | 441.9 | 551.2 | 758.2 |
| rand10_hourly | kf_disc | 279.8 | 293.4 | 315.7 | 370.4 | 463.2 | 603.1 | 825.0 |
| rand10_hourly | kf_disc_gated | 279.8 | 293.4 | 315.7 | 370.4 | 463.2 | 603.1 | 825.0 |
| rand10_hourly | kf_state_subspace | 281.2 | 294.9 | 316.9 | 366.5 | 441.9 | 551.2 | 758.2 |
| rand30_hourly | offline_static | 284.7 | 292.9 | 310.1 | 350.6 | 414.4 | 517.1 | 728.5 |
| rand30_hourly | offline_static_corrected | 283.7 | 293.3 | 309.5 | 344.5 | 388.6 | 431.6 | 500.1 |
| rand30_hourly | kf_state | 235.0 | 259.3 | 284.8 | 328.9 | 385.4 | 468.4 | 656.7 |
| rand30_hourly | kf_disc | 234.6 | 258.5 | 284.1 | 332.2 | 409.8 | 540.1 | 765.1 |
| rand30_hourly | kf_disc_gated | 234.6 | 258.5 | 284.1 | 332.2 | 409.8 | 540.1 | 765.1 |
| rand30_hourly | kf_state_subspace | 235.0 | 259.3 | 284.8 | 328.9 | 385.4 | 468.4 | 656.7 |

## RMSE by forecast origin (frame)

| setting | method | 6 | 12 | 24 | 36 | 48 |
|---|---|---|---|---|---|---|
| full | offline_static | 417.0 | 380.6 | 357.4 | 347.4 | 347.6 |
| full | offline_static_corrected | 369.3 | 359.2 | 345.4 | 335.2 | 330.8 |
| full | kf_state | 338.1 | 329.9 | 328.7 | 328.3 | 328.2 |
| full | kf_disc | 478.6 | 426.2 | 362.1 | 324.7 | 317.7 |
| full | kf_disc_gated | 478.6 | 426.2 | 362.1 | 324.7 | 317.7 |
| full | kf_state_subspace | 338.1 | 329.9 | 328.7 | 328.3 | 328.2 |
| rand10 | offline_static | 543.0 | 497.8 | 435.5 | 414.1 | 404.3 |
| rand10 | offline_static_corrected | 420.5 | 407.1 | 395.4 | 388.8 | 385.4 |
| rand10 | kf_state | 475.7 | 429.8 | 387.9 | 377.7 | 379.5 |
| rand10 | kf_disc | 510.2 | 498.5 | 423.1 | 385.5 | 383.4 |
| rand10 | kf_disc_gated | 510.2 | 498.5 | 423.1 | 385.5 | 383.4 |
| rand10 | kf_state_subspace | 475.7 | 429.8 | 387.9 | 377.7 | 379.5 |
| rand02 | offline_static | 611.9 | 555.3 | 493.5 | 443.3 | 438.3 |
| rand02 | offline_static_corrected | 456.0 | 437.6 | 438.2 | 418.1 | 424.4 |
| rand02 | kf_state | 580.0 | 526.8 | 479.0 | 467.3 | 474.8 |
| rand02 | kf_disc | 584.2 | 559.9 | 515.4 | 481.8 | 485.6 |
| rand02 | kf_disc_gated | 584.2 | 559.9 | 515.4 | 481.8 | 485.6 |
| rand02 | kf_state_subspace | 580.0 | 526.8 | 479.0 | 467.3 | 474.8 |
| rows10 | offline_static | 583.2 | 527.2 | 443.5 | 413.2 | 415.5 |
| rows10 | offline_static_corrected | 442.6 | 439.4 | 410.0 | 401.8 | 403.6 |
| rows10 | kf_state | 617.9 | 598.9 | 572.5 | 560.9 | 563.9 |
| rows10 | kf_disc | 674.3 | 638.7 | 584.8 | 557.5 | 555.7 |
| rows10 | kf_disc_gated | 674.3 | 638.7 | 584.8 | 557.5 | 555.7 |
| rows10 | kf_state_subspace | 617.9 | 598.9 | 572.5 | 560.9 | 563.9 |
| rand10_noisy | offline_static | 601.2 | 547.5 | 459.6 | 423.2 | 418.4 |
| rand10_noisy | offline_static_corrected | 444.8 | 432.0 | 414.6 | 406.6 | 404.9 |
| rand10_noisy | kf_state | 588.3 | 544.0 | 489.8 | 470.3 | 476.7 |
| rand10_noisy | kf_disc | 590.6 | 585.6 | 521.4 | 491.3 | 496.9 |
| rand10_noisy | kf_disc_gated | 590.6 | 585.6 | 521.4 | 491.3 | 496.9 |
| rand10_noisy | kf_state_subspace | 588.3 | 544.0 | 489.8 | 470.3 | 476.7 |
| rand10_hourly | offline_static | 543.0 | 497.8 | 435.5 | 414.1 | 404.3 |
| rand10_hourly | offline_static_corrected | 420.5 | 407.1 | 395.4 | 388.8 | 385.4 |
| rand10_hourly | kf_state | 515.1 | 468.8 | 427.9 | 421.0 | 423.9 |
| rand10_hourly | kf_disc | 539.4 | 509.1 | 457.7 | 427.0 | 426.3 |
| rand10_hourly | kf_disc_gated | 539.4 | 509.1 | 457.7 | 427.0 | 426.3 |
| rand10_hourly | kf_state_subspace | 515.1 | 468.8 | 427.9 | 421.0 | 423.9 |
| rand30_hourly | offline_static | 495.0 | 457.4 | 412.5 | 389.3 | 388.8 |
| rand30_hourly | offline_static_corrected | 396.1 | 386.7 | 375.0 | 369.9 | 368.6 |
| rand30_hourly | kf_state | 449.2 | 407.2 | 374.6 | 367.7 | 369.9 |
| rand30_hourly | kf_disc | 489.8 | 474.3 | 409.1 | 369.2 | 365.2 |
| rand30_hourly | kf_disc_gated | 489.8 | 474.3 | 409.1 | 369.2 | 365.2 |
| rand30_hourly | kf_state_subspace | 449.2 | 407.2 | 374.6 | 367.7 | 369.9 |

## Filter diagnostics (NIS = mean squared normalised innovation per observation; 1 = consistent)

| setting | method | nis_mean | nis_median | nis_last10_mean | innovation_rms_mean | pred_sd_rms_mean | omega_min_eig | omega_max_eig |
|---|---|---|---|---|---|---|---|---|
| full | kf_disc | 0.307 | 0.255 | 0.386 | 146.735 | 231.069 | 22658.374 | 748499.736 |
| full | kf_disc_allparams | 0.306 | 0.255 | 0.386 | 146.614 | 231.085 | 0.000 | 748499.736 |
| full | kf_disc_gated | 0.307 | 0.255 | 0.386 | 146.735 | 231.069 | 22658.374 | 748499.736 |
| full | kf_identity | 0.312 | 0.258 | 0.403 | 151.997 | 236.621 | 22232.080 | 95004.856 |
| full | kf_noQ | 2.488 | 2.523 | 3.820 | 232.701 | 154.146 | 431.722 | 95004.856 |
| full | kf_state | 0.304 | 0.252 | 0.383 | 146.689 | 232.309 | 22776.331 | 95004.856 |
| full | kf_state_subspace | 0.304 | 0.252 | 0.383 | 146.689 | 232.309 | 1.000 | 95004.856 |
| rand02 | kf_disc | 1.217 | 0.951 | 1.879 | 298.506 | 256.045 | 174589.766 | 28274173.755 |
| rand02 | kf_disc_allparams | 1.243 | 0.978 | 1.996 | 299.881 | 256.357 | 0.000 | 28274173.755 |
| rand02 | kf_disc_gated | 1.217 | 0.951 | 1.879 | 298.506 | 256.045 | 174589.766 | 28274173.755 |
| rand02 | kf_identity | 1.612 | 1.440 | 2.216 | 362.031 | 254.547 | 201692.703 | 28274173.755 |
| rand02 | kf_noQ | 2.008 | 1.451 | 3.800 | 316.043 | 226.378 | 27824.378 | 28274173.755 |
| rand02 | kf_state | 1.202 | 0.913 | 1.839 | 298.226 | 255.551 | 213131.548 | 28274173.755 |
| rand02 | kf_state_subspace | 1.202 | 0.913 | 1.839 | 298.226 | 255.551 | 1.000 | 28274173.755 |
| rand10 | kf_disc | 0.763 | 0.664 | 0.988 | 244.702 | 247.286 | 92136.250 | 1697380.031 |
| rand10 | kf_disc_allparams | 0.799 | 0.695 | 1.132 | 246.354 | 247.371 | 0.000 | 1697380.031 |
| rand10 | kf_disc_gated | 0.763 | 0.664 | 0.988 | 244.702 | 247.286 | 92136.250 | 1697380.031 |
| rand10 | kf_identity | 1.126 | 1.014 | 1.444 | 300.282 | 247.267 | 89193.455 | 1697380.031 |
| rand10 | kf_noQ | 2.182 | 1.941 | 3.651 | 267.368 | 184.420 | 5038.393 | 1697380.031 |
| rand10 | kf_state | 0.759 | 0.653 | 0.973 | 244.764 | 247.480 | 93293.544 | 1697380.031 |
| rand10 | kf_state_subspace | 0.759 | 0.653 | 0.973 | 244.764 | 247.480 | 1.000 | 1697380.031 |
| rand10_hourly | kf_disc | 1.063 | 0.898 | 1.134 | 297.438 | 267.910 | 138519.235 | 1697380.031 |
| rand10_hourly | kf_disc_allparams | 1.076 | 0.912 | 1.159 | 297.923 | 268.227 | 0.000 | 1697380.031 |
| rand10_hourly | kf_disc_gated | 1.063 | 0.898 | 1.134 | 297.438 | 267.910 | 138519.235 | 1697380.031 |
| rand10_hourly | kf_identity | 1.528 | 1.312 | 1.740 | 365.659 | 265.917 | 136186.029 | 1697380.031 |
| rand10_hourly | kf_noQ | 2.073 | 1.594 | 2.634 | 314.856 | 225.270 | 16273.469 | 1697380.031 |
| rand10_hourly | kf_state | 1.069 | 0.863 | 1.142 | 298.474 | 267.138 | 137680.354 | 1697380.031 |
| rand10_hourly | kf_state_subspace | 1.069 | 0.863 | 1.142 | 298.474 | 267.138 | 1.000 | 1697380.031 |
| rand10_noisy | kf_disc | 1.090 | 1.026 | 1.237 | 411.291 | 392.523 | 154137.406 | 3034547.791 |
| rand10_noisy | kf_disc_allparams | 1.118 | 1.050 | 1.348 | 415.564 | 392.620 | 0.000 | 3034547.791 |
| rand10_noisy | kf_disc_gated | 1.090 | 1.026 | 1.237 | 411.291 | 392.523 | 154137.406 | 3034547.791 |
| rand10_noisy | kf_identity | 1.229 | 1.177 | 1.375 | 442.295 | 391.955 | 188454.800 | 3034547.791 |
| rand10_noisy | kf_noQ | 1.365 | 1.258 | 1.796 | 428.825 | 367.093 | 23659.662 | 3034547.791 |
| rand10_noisy | kf_state | 1.084 | 1.025 | 1.218 | 410.468 | 392.451 | 189010.774 | 3034547.791 |
| rand10_noisy | kf_state_subspace | 1.084 | 1.025 | 1.218 | 410.468 | 392.451 | 1.000 | 3034547.791 |
| rand30_hourly | kf_disc | 0.795 | 0.685 | 0.808 | 262.575 | 263.972 | 67710.121 | 748499.736 |
| rand30_hourly | kf_disc_allparams | 0.805 | 0.691 | 0.827 | 262.671 | 264.143 | 0.000 | 748499.736 |
| rand30_hourly | kf_disc_gated | 0.795 | 0.685 | 0.808 | 262.575 | 263.972 | 67710.121 | 748499.736 |
| rand30_hourly | kf_identity | 1.167 | 1.056 | 1.273 | 319.358 | 262.744 | 66491.653 | 414218.225 |
| rand30_hourly | kf_noQ | 2.312 | 2.071 | 2.940 | 284.395 | 195.725 | 4902.974 | 414218.225 |
| rand30_hourly | kf_state | 0.796 | 0.680 | 0.809 | 262.784 | 263.768 | 68115.559 | 414218.225 |
| rand30_hourly | kf_state_subspace | 0.796 | 0.680 | 0.809 | 262.784 | 263.768 | 1.000 | 414218.225 |
| rows10 | kf_disc | 0.349 | 0.284 | 0.542 | 152.852 | 235.203 | 89074.647 | 2512494.636 |
| rows10 | kf_disc_allparams | 0.342 | 0.280 | 0.524 | 151.908 | 235.292 | 0.000 | 2512494.636 |
| rows10 | kf_disc_gated | 0.349 | 0.284 | 0.542 | 152.852 | 235.203 | 89074.647 | 2512494.636 |
| rows10 | kf_identity | 0.300 | 0.275 | 0.383 | 151.621 | 239.948 | 84776.013 | 2512494.636 |
| rows10 | kf_noQ | 3.740 | 2.989 | 7.544 | 275.333 | 155.136 | 2293.959 | 2512494.636 |
| rows10 | kf_state | 0.350 | 0.279 | 0.552 | 153.092 | 236.214 | 89770.161 | 2512494.636 |
| rows10 | kf_state_subspace | 0.350 | 0.279 | 0.552 | 153.092 | 236.214 | 1.000 | 2512494.636 |

## Runtime per held-out experiment (s; 5 origins; 2-core CPU)

| setting | persistence | offline_rawframe | offline_static | offline_static_corrected | kf_identity | kf_noQ | kf_state | kf_disc | kf_disc_gated | kf_disc_allparams | kf_state_subspace |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.09 | 0.08 | 0.22 | 77.364 | 0.24 | 0.27 | 0.27 | 0.31 | 0.31 | 0.46 | 0.43 |
| rand02 | 0.07 | — | 0.07 | 20.133 | 0.12 | 0.16 | 0.17 | 0.18 | 0.18 | 0.30 | 0.29 |
| rand10 | 0.07 | — | 0.08 | 21.204 | 0.14 | 0.18 | 0.18 | 0.19 | 0.19 | 0.31 | 0.29 |
| rand10_hourly | 0.07 | — | 0.07 | 19.687 | 0.12 | 0.15 | 0.16 | 0.17 | 0.17 | 0.28 | 0.27 |
| rand10_noisy | 0.07 | — | 0.07 | 20.329 | 0.14 | 0.18 | 0.18 | 0.19 | 0.19 | 0.31 | 0.30 |
| rand30_hourly | 0.07 | — | 0.07 | 20.734 | 0.13 | 0.17 | 0.17 | 0.18 | 0.18 | 0.30 | 0.29 |
| rows10 | 0.07 | — | 0.07 | 20.035 | 0.14 | 0.17 | 0.17 | 0.18 | 0.18 | 0.31 | 0.30 |
