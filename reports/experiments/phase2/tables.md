# Track A, Phase 2 protocol: summary tables

Primary metric: per experiment, mean over origins of the mean RMSE over the remaining horizons (cells mm⁻²); folds weighted equally. Descriptive only.

## Leave-one-experiment-out, 8 folds

| Model | Mean RMSE | Median fold RMSE | Folds | Seeds | Seed SD | MAE | rel. L2 | Front error (µm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| persistence | 659.6 | 664.5 | 8 | 1 | — | 409.4 | 0.419 | 200.9 |
| offline_pde | 325.7 | 319.7 | 8 | 1 | — | 205.6 | 0.211 | 57.6 |
| offline_pde_corrected | 310.1 | 312.1 | 8 | 1 | — | 197.2 | 0.203 | 56.3 |
| enkf_state | 610.9 | 615.0 | 8 | 3 | 47.6 | 518.1 | 0.399 | 232.9 |
| enkf_state_params | 486.0 | 489.8 | 8 | 3 | 9.7 | 362.1 | 0.313 | 140.4 |
| twin_param | 355.3 | 348.6 | 8 | 3 | 2.1 | 228.7 | 0.230 | 73.9 |
| twin_param_corrected | 347.5 | 344.2 | 8 | 1 | — | 225.4 | 0.225 | 71.5 |
| pod_enkf_reduced | 492.2 | 484.1 | 8 | 3 | 2.6 | 338.0 | 0.320 | 135.8 |

Per-fold primary RMSE:

| experiment | geometry | persistence | offline_pde | offline_pde_corrected | enkf_state | enkf_state_params | twin_param | twin_param_corrected | pod_enkf_reduced |
|---|---|---|---|---|---|---|---|---|---|
| 1 | circular | 720.2 | 353.1 | 330.5 | 566.7 | 589.4 | 390.8 | 376.7 | 631.6 |
| 2 | circular | 707.2 | 336.4 | 326.1 | 574.4 | 434.0 | 354.0 | 346.8 | 417.3 |
| 3 | triangular | 621.8 | 303.0 | 298.2 | 633.7 | 493.2 | 342.4 | 331.5 | 501.8 |
| 4 | triangular | 621.7 | 302.1 | 295.9 | 644.7 | 486.4 | 343.3 | 341.6 | 461.9 |
| 5 | circular | 725.8 | 350.1 | 338.2 | 564.6 | 562.5 | 411.6 | 402.2 | 476.2 |
| 6 | circular | 741.5 | 388.4 | 333.4 | 596.4 | 496.7 | 368.0 | 364.0 | 562.0 |
| 7 | triangular | 569.0 | 290.3 | 286.2 | 663.1 | 413.3 | 304.7 | 302.1 | 492.0 |
| 8 | triangular | 569.3 | 282.0 | 272.4 | 643.6 | 412.1 | 327.4 | 315.1 | 394.6 |

Paired fold-level differences in primary RMSE:

| comparison | mean_change | relative_pct | median_change | improved | worsened | folds |
|---|---|---|---|---|---|---|
| persistence − offline_pde | 333.9 | 102.5 | 336.4 | 0 | 8 | 8 |
| offline_pde_corrected − offline_pde | -15.6 | -4.8 | -10.0 | 8 | 0 | 8 |
| enkf_state − offline_pde | 285.2 | 87.6 | 284.4 | 0 | 8 | 8 |
| enkf_state_params − offline_pde | 160.3 | 49.2 | 157.2 | 0 | 8 | 8 |
| twin_param − offline_pde | 29.6 | 9.1 | 38.6 | 1 | 7 | 8 |
| twin_param_corrected − offline_pde | 21.8 | 6.7 | 26.1 | 1 | 7 | 8 |
| pod_enkf_reduced − offline_pde | 166.5 | 51.1 | 166.7 | 0 | 8 | 8 |
| persistence − offline_pde_corrected | 349.5 | 112.7 | 353.5 | 0 | 8 | 8 |
| offline_pde − offline_pde_corrected | 15.6 | 5.0 | 10.0 | 0 | 8 | 8 |
| enkf_state − offline_pde_corrected | 300.8 | 97.0 | 299.2 | 0 | 8 | 8 |
| enkf_state_params − offline_pde_corrected | 175.8 | 56.7 | 176.9 | 0 | 8 | 8 |
| twin_param − offline_pde_corrected | 45.2 | 14.6 | 45.8 | 0 | 8 | 8 |
| twin_param_corrected − offline_pde_corrected | 37.4 | 12.1 | 38.0 | 0 | 8 | 8 |
| pod_enkf_reduced − offline_pde_corrected | 182.1 | 58.7 | 184.8 | 0 | 8 | 8 |

Mean primary RMSE by initial geometry:

| method | circular | triangular |
|---|---|---|
| persistence | 723.7 | 595.5 |
| offline_pde | 357.0 | 294.3 |
| offline_pde_corrected | 332.0 | 288.2 |
| enkf_state | 575.5 | 646.3 |
| enkf_state_params | 520.6 | 451.3 |
| twin_param | 381.1 | 329.4 |
| twin_param_corrected | 372.4 | 322.6 |
| pod_enkf_reduced | 521.8 | 462.6 |

Inner selection (nested validation on training experiments only):

| experiment | forecaster | selected | lambda_pooled | lambda_geometry | inner_wins |
|---|---|---|---|---|---|
| 1 | offline | geometry:0.01 | 0.01 | 0.01 | geometry 7 |
| 1 | twin | geometry:0.1 | 0.1 | 0.1 | geometry 6, none 1 |
| 2 | offline | geometry:0.01 | 0.0001 | 0.01 | geometry 6, pooled 1 |
| 2 | twin | geometry:0.0001 | 0.1 | 0.0001 | geometry 6, none 1 |
| 3 | offline | geometry:0.01 | 0.0001 | 0.01 | geometry 5, pooled 2 |
| 3 | twin | geometry:1 | 1 | 1 | geometry 5, pooled 2 |
| 4 | offline | geometry:0.01 | 0.0001 | 0.01 | geometry 5, pooled 2 |
| 4 | twin | geometry:0.1 | 1 | 0.1 | geometry 6, pooled 1 |
| 5 | offline | geometry:0.001 | 0.001 | 0.001 | geometry 6, pooled 1 |
| 5 | twin | geometry:0.1 | 0.1 | 0.1 | geometry 6, none 1 |
| 6 | offline | geometry:0.01 | 0.0001 | 0.01 | geometry 7 |
| 6 | twin | geometry:0.0001 | 0.1 | 0.0001 | geometry 7 |
| 7 | offline | geometry:0.01 | 0.0001 | 0.01 | geometry 5, pooled 2 |
| 7 | twin | geometry:0.1 | 1 | 0.1 | geometry 6, none 1 |
| 8 | offline | geometry:0.01 | 0.0001 | 0.01 | geometry 5, pooled 2 |
| 8 | twin | geometry:1 | 1 | 1 | geometry 6, none 1 |

Each correction against the same forecaster's uncorrected forecasts (same seed and machinery):

| Forecaster | Uncorrected | Corrected | Mean change | Relative | Improved | Worsened |
|---|---:|---:|---:|---:|---:|---:|
| offline | 325.7 | 310.1 | -15.6 | -4.8 % | 8 | 0 |
| twin | 355.6 | 347.5 | -8.1 | -2.3 % | 7 | 1 |

RMSE by forecast horizon (secondary view, added after the primary results were seen; earlier reports evaluated the operators at 4 h):

| Model | 1 h | 4 h | 8 h | 16 h |
|---|---:|---:|---:|---:|
| persistence | 232.0 | 412.0 | 628.3 | 1028.5 |
| offline_pde | 196.2 | 275.8 | 329.8 | 391.3 |
| offline_pde_corrected | 199.4 | 271.0 | 316.3 | 362.9 |
| enkf_state | 219.0 | 330.3 | 551.8 | 1062.0 |
| enkf_state_params | 235.9 | 335.3 | 460.8 | 712.3 |
| twin_param | 197.4 | 274.9 | 338.9 | 492.2 |
| twin_param_corrected | 198.9 | 272.5 | 334.4 | 474.4 |
| pod_enkf_reduced | 337.6 | 366.4 | 443.8 | 681.4 |

## Operator block: experiments 2 and 7, both withheld from every method

| Model | Mean RMSE | Median fold RMSE | Folds | Seeds | Seed SD | MAE | rel. L2 | Front error (µm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| persistence | 638.1 | 638.1 | 2 | 1 | — | 391.9 | 0.413 | 195.1 |
| offline_pde | 311.9 | 311.9 | 2 | 1 | — | 195.1 | 0.208 | 58.1 |
| offline_pde_corrected | 306.2 | 306.2 | 2 | 1 | — | 193.9 | 0.205 | 57.4 |
| enkf_state | 627.6 | 627.6 | 2 | 3 | 51.6 | 532.7 | 0.417 | 251.6 |
| enkf_state_params | 430.0 | 430.0 | 2 | 3 | 5.4 | 328.8 | 0.285 | 112.9 |
| twin_param | 334.3 | 334.3 | 2 | 3 | 5.0 | 213.7 | 0.222 | 67.3 |
| twin_param_corrected | 327.4 | 327.4 | 2 | 1 | — | 211.1 | 0.218 | 65.4 |
| pod_enkf_reduced | 443.5 | 443.5 | 2 | 3 | 7.1 | 294.1 | 0.301 | 120.9 |
| deeponet_physics_informed | 821.1 | 821.1 | 2 | 1 | — | 674.6 | 0.554 | 353.8 |
| deeponet_data_only | 556.5 | 556.5 | 2 | 1 | — | 418.6 | 0.373 | 137.3 |

Per-fold primary RMSE:

| experiment | geometry | persistence | offline_pde | offline_pde_corrected | enkf_state | enkf_state_params | twin_param | twin_param_corrected | pod_enkf_reduced | deeponet_physics_informed | deeponet_data_only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | circular | 707.2 | 334.0 | 326.5 | 591.5 | 449.7 | 359.0 | 351.6 | 409.6 | 787.6 | 609.7 |
| 7 | triangular | 569.0 | 289.8 | 285.8 | 663.8 | 410.4 | 309.6 | 303.2 | 477.4 | 854.6 | 503.4 |

Paired fold-level differences in primary RMSE:

| comparison | mean_change | relative_pct | median_change | improved | worsened | folds |
|---|---|---|---|---|---|---|
| persistence − offline_pde | 326.2 | 104.6 | 326.2 | 0 | 2 | 2 |
| offline_pde_corrected − offline_pde | -5.7 | -1.8 | -5.7 | 2 | 0 | 2 |
| enkf_state − offline_pde | 315.7 | 101.2 | 315.7 | 0 | 2 | 2 |
| enkf_state_params − offline_pde | 118.1 | 37.9 | 118.1 | 0 | 2 | 2 |
| twin_param − offline_pde | 22.4 | 7.2 | 22.4 | 0 | 2 | 2 |
| twin_param_corrected − offline_pde | 15.5 | 5.0 | 15.5 | 0 | 2 | 2 |
| pod_enkf_reduced − offline_pde | 131.6 | 42.2 | 131.6 | 0 | 2 | 2 |
| deeponet_physics_informed − offline_pde | 509.2 | 163.3 | 509.2 | 0 | 2 | 2 |
| deeponet_data_only − offline_pde | 244.7 | 78.4 | 244.7 | 0 | 2 | 2 |
| offline_pde − persistence | -326.2 | -51.1 | -326.2 | 2 | 0 | 2 |
| offline_pde_corrected − persistence | -331.9 | -52.0 | -331.9 | 2 | 0 | 2 |
| enkf_state − persistence | -10.5 | -1.6 | -10.5 | 1 | 1 | 2 |
| enkf_state_params − persistence | -208.1 | -32.6 | -208.1 | 2 | 0 | 2 |
| twin_param − persistence | -303.8 | -47.6 | -303.8 | 2 | 0 | 2 |
| twin_param_corrected − persistence | -310.7 | -48.7 | -310.7 | 2 | 0 | 2 |
| pod_enkf_reduced − persistence | -194.6 | -30.5 | -194.6 | 2 | 0 | 2 |
| deeponet_physics_informed − persistence | 183.0 | 28.7 | 183.0 | 0 | 2 | 2 |
| deeponet_data_only − persistence | -81.5 | -12.8 | -81.5 | 2 | 0 | 2 |

Mean primary RMSE by initial geometry:

| method | circular | triangular |
|---|---|---|
| persistence | 707.2 | 569.0 |
| offline_pde | 334.0 | 289.8 |
| offline_pde_corrected | 326.5 | 285.8 |
| enkf_state | 591.5 | 663.8 |
| enkf_state_params | 449.7 | 410.4 |
| twin_param | 359.0 | 309.6 |
| twin_param_corrected | 351.6 | 303.2 |
| pod_enkf_reduced | 409.6 | 477.4 |
| deeponet_physics_informed | 787.6 | 854.6 |
| deeponet_data_only | 609.7 | 503.4 |

Inner selection (nested validation on training experiments only):

| experiment | forecaster | selected | lambda_pooled | lambda_geometry | inner_wins |
|---|---|---|---|---|---|
| 2 | offline | geometry:0.01 | 0.01 | 0.01 | geometry 5, pooled 1 |
| 2 | twin | geometry:0.1 | 0.1 | 0.1 | geometry 4, none 2 |
| 7 | offline | geometry:0.01 | 0.01 | 0.01 | geometry 5, pooled 1 |
| 7 | twin | geometry:0.1 | 0.1 | 0.1 | geometry 4, none 2 |

Each correction against the same forecaster's uncorrected forecasts (same seed and machinery):

| Forecaster | Uncorrected | Corrected | Mean change | Relative | Improved | Worsened |
|---|---:|---:|---:|---:|---:|---:|
| offline | 311.9 | 306.2 | -5.7 | -1.8 % | 2 | 0 |
| twin | 334.8 | 327.4 | -7.4 | -2.2 % | 2 | 0 |

RMSE by forecast horizon (secondary view, added after the primary results were seen; earlier reports evaluated the operators at 4 h):

| Model | 1 h | 4 h | 8 h | 16 h |
|---|---:|---:|---:|---:|
| persistence | 227.9 | 397.9 | 604.5 | 995.2 |
| offline_pde | 192.4 | 264.4 | 313.8 | 373.4 |
| offline_pde_corrected | 197.2 | 266.2 | 310.1 | 362.7 |
| enkf_state | 214.4 | 326.4 | 568.9 | 1106.2 |
| enkf_state_params | 227.2 | 311.5 | 413.5 | 611.4 |
| twin_param | 193.9 | 266.6 | 327.5 | 443.7 |
| twin_param_corrected | 195.7 | 265.5 | 323.4 | 426.4 |
| pod_enkf_reduced | 302.9 | 329.6 | 400.3 | 613.6 |
| deeponet_physics_informed | 493.2 | 519.9 | 742.0 | 1429.4 |
| deeponet_data_only | 468.2 | 480.2 | 526.8 | 642.1 |
