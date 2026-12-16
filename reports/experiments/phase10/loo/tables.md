# Phase 10 leave-one-experiment-out evaluation

Primary RMSE in cells mm⁻²: mean over horizons, then origins 6, 12, 24, 36, 48, then the 8 held-out experiments with equal weight (seeds averaged within an experiment), as in Phase 7. All five Phase 10 methods start every forecast from the same Kalman-twin analysis (`kf_state`, Phase 10 solver) and differ only in the parameters used after the origin. `hist:` rows are the immutable Phase 7 and Phase 9 artifacts (Phase 9 artifact per-experiment table; previous solver, which changes these numbers by at most 0.3 %, see the report).

Records per setting (experiment × seed): full 8, rand10 24, rand02 24, rows10 24, rand10_noisy 24, rand10_hourly 24, rand30_hourly 24

## All methods by setting

| setting | method | RMSE | SD over exps | SD over seeds | front (µm) | cov90 | width90 | spread-err corr | param var share | Δ vs kf_state | better/worse |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | kf_state | 330.68 | 34.36 | — | 58.07 | 0.86 | 892.22 | 0.48 | — | — | — |
| full | twin_pop_future | 326.97 | 23.81 | — | 57.52 | 0.89 | 955.60 | 0.50 | 0.18 | -3.71 | 4/4 |
| full | twin_param_all | 386.22 | 29.60 | — | 87.24 | 0.85 | 985.86 | 0.47 | 0.19 | 55.54 | 1/7 |
| full | twin_param_window | 414.85 | 32.85 | — | 100.62 | 0.82 | 964.06 | 0.43 | 0.15 | 84.17 | 0/8 |
| full | twin_param_hier | 323.51 | 21.77 | — | 57.49 | 0.89 | 951.87 | 0.49 | 0.17 | -7.17 | 4/4 |
| full | hist:persistence | 642.03 | 70.79 | — | 212.84 | — | — | — | — | — | — |
| full | hist:offline_static | 370.00 | 45.24 | — | 75.09 | — | — | — | — | — | — |
| full | hist:kf_state_subspace | 330.62 | 34.40 | — | 58.08 | 0.86 | 892.92 | 0.48 | — | — | — |
| full | hist:offline_static_corrected | 347.97 | 49.29 | — | 70.03 | — | — | — | — | — | — |
| full | hist:offline_rawframe_corrected | 310.11 | 24.89 | — | — | — | — | — | — | — | — |
| full | hist:twin_state_nested_corrected | 318.08 | 25.13 | — | 58.85 | — | — | — | — | — | — |
| rand10 | kf_state | 410.77 | 43.25 | 0.90 | 90.46 | 0.77 | 900.17 | 0.32 | — | — | — |
| rand10 | twin_pop_future | 413.90 | 38.42 | 0.87 | 95.22 | 0.80 | 988.32 | 0.37 | 0.21 | 3.13 | 4/4 |
| rand10 | twin_param_all | 468.27 | 39.78 | 6.72 | 107.07 | 0.84 | 1394.52 | 0.47 | 0.42 | 57.50 | 1/7 |
| rand10 | twin_param_window | 582.32 | 50.82 | 12.67 | 179.08 | 0.72 | 1031.64 | 0.29 | 0.24 | 171.55 | 0/8 |
| rand10 | twin_param_hier | 410.01 | 39.57 | 1.06 | 95.23 | 0.80 | 985.34 | 0.36 | 0.20 | -0.76 | 4/4 |
| rand10 | hist:persistence | 661.18 | 87.28 | — | 221.87 | — | — | — | — | — | — |
| rand10 | hist:offline_static | 458.95 | 60.18 | — | 115.30 | — | — | — | — | — | — |
| rand10 | hist:kf_state_subspace | 410.12 | 43.20 | — | 90.10 | 0.77 | 900.87 | 0.32 | — | — | — |
| rand10 | hist:offline_static_corrected | 399.45 | 71.04 | — | 88.60 | — | — | — | — | — | — |
| rand10 | hist:twin_state_nested_corrected | 372.82 | 41.36 | — | 79.05 | — | — | — | — | — | — |
| rand02 | kf_state | 506.56 | 53.48 | 9.40 | 139.04 | 0.69 | 915.30 | 0.18 | — | — | — |
| rand02 | twin_pop_future | 512.05 | 54.16 | 9.61 | 145.04 | 0.72 | 1012.66 | 0.24 | 0.22 | 5.48 | 2/6 |
| rand02 | twin_param_all | 530.33 | 65.31 | 29.27 | 131.75 | 0.85 | 1781.94 | 0.47 | 0.56 | 23.77 | 3/5 |
| rand02 | twin_param_window | 712.51 | 52.65 | 13.41 | 242.92 | 0.64 | 1065.85 | 0.16 | 0.27 | 205.95 | 0/8 |
| rand02 | twin_param_hier | 510.46 | 54.65 | 9.83 | 144.96 | 0.72 | 1011.23 | 0.24 | 0.21 | 3.89 | 2/6 |
| rand02 | hist:persistence | 671.76 | 100.23 | — | 223.95 | — | — | — | — | — | — |
| rand02 | hist:offline_static | 508.45 | 65.76 | — | 140.12 | — | — | — | — | — | — |
| rand02 | hist:kf_state_subspace | 505.56 | 53.49 | — | 138.46 | 0.69 | 916.02 | 0.18 | — | — | — |
| rand02 | hist:offline_static_corrected | 434.88 | 73.33 | — | 104.95 | — | — | — | — | — | — |
| rand02 | hist:twin_state_nested_corrected | 414.47 | 44.01 | — | 98.21 | — | — | — | — | — | — |
| rows10 | kf_state | 583.69 | 85.70 | 0.00 | 175.58 | 0.65 | 900.66 | 0.20 | — | — | — |
| rows10 | twin_pop_future | 590.76 | 89.94 | 0.00 | 183.02 | 0.68 | 996.52 | 0.25 | 0.22 | 7.06 | 1/7 |
| rows10 | twin_param_all | 634.96 | 92.29 | 0.00 | 174.79 | 0.75 | 1322.33 | 0.36 | 0.45 | 51.26 | 0/8 |
| rows10 | twin_param_window | 765.07 | 85.86 | 2.79 | 271.75 | 0.60 | 1020.93 | 0.14 | 0.23 | 181.37 | 0/8 |
| rows10 | twin_param_hier | 587.30 | 87.73 | 0.04 | 182.73 | 0.68 | 993.29 | 0.24 | 0.21 | 3.61 | 2/6 |
| rows10 | hist:persistence | 671.15 | 95.57 | — | 226.08 | — | — | — | — | — | — |
| rows10 | hist:offline_static | 476.52 | 54.65 | — | 123.19 | — | — | — | — | — | — |
| rows10 | hist:kf_state_subspace | 582.82 | 85.61 | — | 175.03 | 0.65 | 901.36 | 0.20 | — | — | — |
| rows10 | hist:offline_static_corrected | 419.46 | 62.44 | — | 99.37 | — | — | — | — | — | — |
| rows10 | hist:twin_state_nested_corrected | 450.80 | 55.28 | — | 116.09 | — | — | — | — | — | — |
| rand10_noisy | kf_state | 514.84 | 39.99 | 14.04 | 145.84 | 0.68 | 906.80 | 0.13 | — | — | — |
| rand10_noisy | twin_pop_future | 519.73 | 41.39 | 14.33 | 151.72 | 0.70 | 1006.86 | 0.20 | 0.22 | 4.89 | 1/7 |
| rand10_noisy | twin_param_all | 499.50 | 35.37 | 9.98 | 122.75 | 0.83 | 1445.98 | 0.44 | 0.48 | -15.34 | 4/4 |
| rand10_noisy | twin_param_window | 716.05 | 46.86 | 18.18 | 248.96 | 0.62 | 1047.77 | 0.11 | 0.25 | 201.21 | 0/8 |
| rand10_noisy | twin_param_hier | 517.47 | 42.29 | 14.71 | 151.51 | 0.71 | 1004.74 | 0.19 | 0.22 | 2.63 | 2/6 |
| rand10_noisy | hist:persistence | 660.24 | 87.53 | — | 223.45 | — | — | — | — | — | — |
| rand10_noisy | hist:offline_static | 490.00 | 60.56 | — | 131.96 | — | — | — | — | — | — |
| rand10_noisy | hist:kf_state_subspace | 513.83 | 39.96 | — | 145.19 | 0.68 | 907.51 | 0.13 | — | — | — |
| rand10_noisy | hist:offline_static_corrected | 420.57 | 66.62 | — | 98.52 | — | — | — | — | — | — |
| rand10_noisy | hist:twin_state_nested_corrected | 411.74 | 34.80 | — | 97.41 | — | — | — | — | — | — |
| rand10_hourly | kf_state | 452.14 | 50.46 | 4.31 | 109.95 | 0.74 | 904.81 | 0.27 | — | — | — |
| rand10_hourly | twin_pop_future | 455.82 | 48.48 | 4.51 | 114.64 | 0.77 | 994.87 | 0.33 | 0.21 | 3.68 | 3/5 |
| rand10_hourly | twin_param_all | 463.21 | 42.17 | 6.17 | 107.07 | 0.85 | 1306.13 | 0.48 | 0.45 | 11.07 | 3/5 |
| rand10_hourly | twin_param_window | 632.76 | 57.26 | 7.47 | 201.03 | 0.69 | 1040.25 | 0.25 | 0.25 | 180.62 | 0/8 |
| rand10_hourly | twin_param_hier | 452.72 | 49.94 | 3.99 | 114.58 | 0.77 | 992.65 | 0.32 | 0.21 | 0.59 | 3/5 |
| rand10_hourly | hist:persistence | 661.18 | 87.28 | — | 221.87 | — | — | — | — | — | — |
| rand10_hourly | hist:offline_static | 458.95 | 60.18 | — | 115.30 | — | — | — | — | — | — |
| rand10_hourly | hist:kf_state_subspace | 451.33 | 50.41 | — | 109.48 | 0.74 | 905.51 | 0.27 | — | — | — |
| rand10_hourly | hist:offline_static_corrected | 399.45 | 71.04 | — | 88.60 | — | — | — | — | — | — |
| rand10_hourly | hist:twin_state_nested_corrected | 392.05 | 40.46 | — | 87.10 | — | — | — | — | — | — |
| rand30_hourly | kf_state | 394.31 | 40.09 | 3.85 | 82.78 | 0.79 | 897.11 | 0.34 | — | — | — |
| rand30_hourly | twin_pop_future | 396.58 | 34.99 | 4.11 | 86.79 | 0.82 | 981.11 | 0.39 | 0.21 | 2.27 | 4/4 |
| rand30_hourly | twin_param_all | 432.44 | 28.90 | 12.94 | 95.98 | 0.84 | 1172.11 | 0.46 | 0.34 | 38.13 | 1/7 |
| rand30_hourly | twin_param_window | 531.75 | 75.69 | 9.48 | 153.18 | 0.74 | 1007.26 | 0.32 | 0.21 | 137.44 | 0/8 |
| rand30_hourly | twin_param_hier | 392.26 | 36.19 | 4.33 | 86.75 | 0.82 | 977.90 | 0.39 | 0.20 | -2.05 | 4/4 |
| rand30_hourly | hist:persistence | 654.66 | 80.86 | — | 218.31 | — | — | — | — | — | — |
| rand30_hourly | hist:offline_static | 428.60 | 57.91 | — | 101.03 | — | — | — | — | — | — |
| rand30_hourly | hist:kf_state_subspace | 393.72 | 40.03 | — | 82.45 | 0.79 | 897.80 | 0.35 | — | — | — |
| rand30_hourly | hist:offline_static_corrected | 379.25 | 65.54 | — | 80.77 | — | — | — | — | — | — |
| rand30_hourly | hist:twin_state_nested_corrected | 360.00 | 38.08 | — | 73.02 | — | — | — | — | — | — |

## Per held-out experiment (primary RMSE)

| setting | method | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| full | hist:offline_rawframe_corrected | 330.5 | 326.1 | 298.2 | 295.9 | 338.2 | 333.4 | 286.2 | 272.4 |
| full | hist:offline_static_corrected | 447.8 | 343.9 | 334.6 | 324.1 | 356.3 | 381.7 | 298.7 | 296.7 |
| full | hist:twin_state_nested_corrected | 339.3 | 325.0 | 314.3 | 307.6 | 340.6 | 348.7 | 291.8 | 277.4 |
| full | kf_state | 358.9 | 337.4 | 309.3 | 307.0 | 352.5 | 389.0 | 301.9 | 289.5 |
| full | twin_param_all | 398.9 | 379.7 | 420.7 | 392.4 | 407.4 | 356.6 | 330.7 | 403.4 |
| full | twin_param_hier | 343.1 | 328.2 | 312.1 | 309.7 | 342.6 | 353.3 | 309.2 | 289.8 |
| full | twin_param_window | 458.0 | 385.4 | 379.7 | 454.6 | 440.5 | 420.9 | 384.4 | 395.4 |
| full | twin_pop_future | 347.0 | 328.8 | 312.0 | 312.2 | 342.4 | 367.7 | 308.5 | 297.2 |
| rand02 | hist:offline_static_corrected | 605.2 | 404.3 | 420.5 | 415.3 | 438.1 | 443.4 | 383.2 | 368.9 |
| rand02 | hist:twin_state_nested_corrected | 498.3 | 403.6 | 406.8 | 393.6 | 443.0 | 436.6 | 373.3 | 360.5 |
| rand02 | kf_state | 632.0 | 452.7 | 503.5 | 502.0 | 499.6 | 492.8 | 494.5 | 475.4 |
| rand02 | twin_param_all | 657.0 | 503.1 | 579.5 | 542.9 | 542.3 | 475.7 | 484.0 | 458.2 |
| rand02 | twin_param_hier | 635.5 | 452.5 | 515.3 | 514.0 | 506.6 | 479.2 | 496.4 | 484.2 |
| rand02 | twin_param_window | 828.6 | 652.4 | 721.9 | 727.5 | 699.5 | 702.6 | 677.0 | 690.8 |
| rand02 | twin_pop_future | 635.4 | 452.6 | 517.0 | 517.2 | 506.6 | 483.0 | 498.6 | 486.0 |
| rand10 | hist:offline_static_corrected | 556.2 | 378.9 | 370.1 | 377.2 | 414.2 | 426.4 | 342.0 | 330.6 |
| rand10 | hist:twin_state_nested_corrected | 449.6 | 366.3 | 366.0 | 354.8 | 391.5 | 402.6 | 330.0 | 321.7 |
| rand10 | kf_state | 508.5 | 389.8 | 392.5 | 383.6 | 412.0 | 429.8 | 398.0 | 371.9 |
| rand10 | twin_param_all | 499.0 | 484.9 | 505.8 | 436.2 | 453.3 | 472.2 | 503.4 | 391.2 |
| rand10 | twin_param_hier | 504.2 | 388.3 | 403.2 | 393.2 | 411.6 | 401.4 | 401.9 | 376.2 |
| rand10 | twin_param_window | 704.6 | 551.3 | 576.6 | 583.5 | 570.3 | 559.4 | 548.9 | 564.0 |
| rand10 | twin_pop_future | 505.1 | 388.4 | 405.0 | 397.0 | 411.3 | 415.8 | 404.8 | 383.7 |
| rand10_hourly | hist:offline_static_corrected | 556.2 | 378.9 | 370.1 | 377.2 | 414.2 | 426.4 | 342.0 | 330.6 |
| rand10_hourly | hist:twin_state_nested_corrected | 468.3 | 381.3 | 389.2 | 372.3 | 415.2 | 415.2 | 354.0 | 340.9 |
| rand10_hourly | kf_state | 571.6 | 419.3 | 447.6 | 426.9 | 441.8 | 451.5 | 447.1 | 411.2 |
| rand10_hourly | twin_param_all | 527.0 | 495.4 | 464.7 | 430.6 | 472.7 | 441.8 | 483.2 | 390.2 |
| rand10_hourly | twin_param_hier | 571.0 | 418.0 | 457.7 | 436.7 | 443.9 | 427.9 | 449.7 | 417.0 |
| rand10_hourly | twin_param_window | 762.1 | 592.1 | 653.0 | 631.9 | 603.4 | 634.8 | 591.7 | 592.9 |
| rand10_hourly | twin_pop_future | 570.9 | 418.3 | 459.0 | 440.6 | 443.6 | 439.2 | 452.7 | 422.2 |
| rand10_noisy | hist:offline_static_corrected | 568.7 | 398.9 | 407.3 | 397.7 | 431.4 | 438.9 | 374.7 | 347.0 |
| rand10_noisy | hist:twin_state_nested_corrected | 472.2 | 401.8 | 415.6 | 392.1 | 439.9 | 429.1 | 373.0 | 370.2 |
| rand10_noisy | kf_state | 601.5 | 475.9 | 523.5 | 496.4 | 484.4 | 489.2 | 524.0 | 523.9 |
| rand10_noisy | twin_param_all | 538.7 | 529.3 | 533.0 | 475.4 | 490.5 | 494.1 | 502.7 | 432.3 |
| rand10_noisy | twin_param_hier | 603.4 | 475.4 | 535.7 | 507.7 | 489.6 | 473.4 | 524.9 | 529.8 |
| rand10_noisy | twin_param_window | 794.9 | 652.2 | 746.4 | 719.6 | 675.2 | 677.5 | 715.2 | 747.5 |
| rand10_noisy | twin_pop_future | 603.3 | 476.6 | 536.5 | 510.4 | 489.7 | 479.6 | 527.7 | 534.0 |
| rand30_hourly | hist:offline_static_corrected | 519.6 | 372.2 | 356.6 | 350.5 | 393.3 | 408.8 | 321.8 | 311.2 |
| rand30_hourly | hist:twin_state_nested_corrected | 439.6 | 350.9 | 359.5 | 344.7 | 374.3 | 370.1 | 325.9 | 315.0 |
| rand30_hourly | kf_state | 479.5 | 375.0 | 384.5 | 367.4 | 395.9 | 420.6 | 381.4 | 350.2 |
| rand30_hourly | twin_param_all | 454.5 | 415.7 | 451.8 | 420.4 | 427.7 | 450.3 | 463.6 | 375.5 |
| rand30_hourly | twin_param_hier | 474.5 | 370.9 | 394.2 | 376.1 | 393.8 | 390.8 | 386.1 | 351.7 |
| rand30_hourly | twin_param_window | 663.4 | 509.2 | 574.0 | 569.3 | 540.5 | 501.3 | 402.8 | 493.5 |
| rand30_hourly | twin_pop_future | 475.8 | 371.6 | 396.1 | 380.3 | 393.6 | 405.4 | 388.8 | 361.1 |
| rows10 | hist:offline_static_corrected | 560.7 | 409.1 | 390.9 | 389.6 | 436.5 | 430.3 | 363.0 | 375.6 |
| rows10 | hist:twin_state_nested_corrected | 574.3 | 414.4 | 448.7 | 421.0 | 449.7 | 393.7 | 470.5 | 434.1 |
| rows10 | kf_state | 646.1 | 492.7 | 665.5 | 575.6 | 467.1 | 518.8 | 703.7 | 600.1 |
| rows10 | twin_param_all | 650.7 | 531.7 | 687.3 | 651.4 | 549.3 | 558.1 | 815.1 | 636.1 |
| rows10 | twin_param_hier | 650.6 | 495.9 | 678.1 | 583.9 | 469.7 | 510.9 | 702.2 | 607.1 |
| rows10 | twin_param_window | 801.1 | 667.5 | 809.7 | 764.9 | 628.9 | 757.8 | 905.8 | 784.8 |
| rows10 | twin_pop_future | 649.8 | 495.5 | 680.9 | 591.7 | 470.1 | 513.9 | 713.5 | 610.7 |

## Primary RMSE by forecast horizon

| setting | method | 0–4 h | 4–8 h | 8–16 h | 16–24 h |
|---|---|---|---|---|---|
| full | kf_state | 232.0 | 306.8 | 369.7 | 448.2 |
| full | twin_param_all | 231.0 | 311.2 | 425.8 | 712.5 |
| full | twin_param_hier | 230.2 | 296.7 | 351.5 | 458.1 |
| full | twin_param_window | 229.3 | 303.0 | 439.4 | 850.8 |
| full | twin_pop_future | 231.3 | 300.8 | 357.4 | 458.9 |
| rand02 | kf_state | 323.6 | 398.9 | 570.9 | 847.3 |
| rand02 | twin_param_all | 322.5 | 424.2 | 613.2 | 860.5 |
| rand02 | twin_param_hier | 322.5 | 391.9 | 564.5 | 897.8 |
| rand02 | twin_param_window | 335.9 | 499.6 | 882.8 | 1335.6 |
| rand02 | twin_pop_future | 323.4 | 393.8 | 566.7 | 898.0 |
| rand10 | kf_state | 274.5 | 336.4 | 450.2 | 682.3 |
| rand10 | twin_param_all | 275.3 | 364.1 | 545.0 | 821.9 |
| rand10 | twin_param_hier | 272.7 | 327.3 | 437.4 | 719.6 |
| rand10 | twin_param_window | 277.4 | 385.9 | 693.8 | 1194.3 |
| rand10 | twin_pop_future | 274.5 | 331.8 | 443.0 | 721.0 |
| rand10_hourly | kf_state | 302.6 | 366.9 | 501.8 | 738.5 |
| rand10_hourly | twin_param_all | 297.7 | 376.1 | 532.9 | 735.3 |
| rand10_hourly | twin_param_hier | 301.1 | 358.3 | 490.7 | 779.9 |
| rand10_hourly | twin_param_window | 309.1 | 436.0 | 763.7 | 1229.7 |
| rand10_hourly | twin_pop_future | 302.6 | 361.9 | 495.1 | 780.7 |
| rand10_noisy | kf_state | 310.1 | 398.5 | 591.8 | 886.3 |
| rand10_noisy | twin_param_all | 305.6 | 400.8 | 577.3 | 815.8 |
| rand10_noisy | twin_param_hier | 308.2 | 389.2 | 583.1 | 939.3 |
| rand10_noisy | twin_param_window | 322.1 | 501.3 | 900.9 | 1340.6 |
| rand10_noisy | twin_pop_future | 309.2 | 391.7 | 586.4 | 940.1 |
| rand30_hourly | kf_state | 266.0 | 329.0 | 432.4 | 637.7 |
| rand30_hourly | twin_param_all | 264.3 | 345.8 | 503.1 | 733.3 |
| rand30_hourly | twin_param_hier | 264.3 | 319.6 | 418.4 | 670.2 |
| rand30_hourly | twin_param_window | 266.8 | 362.1 | 621.8 | 1082.7 |
| rand30_hourly | twin_pop_future | 266.1 | 324.4 | 424.5 | 672.7 |
| rows10 | kf_state | 389.4 | 481.9 | 659.5 | 892.2 |
| rows10 | twin_param_all | 392.9 | 509.0 | 729.4 | 1044.3 |
| rows10 | twin_param_hier | 386.9 | 474.1 | 656.2 | 941.3 |
| rows10 | twin_param_window | 406.9 | 585.9 | 925.1 | 1308.2 |
| rows10 | twin_pop_future | 388.4 | 477.8 | 661.3 | 943.4 |

## Nominal-90 % interval coverage by horizon

| setting | method | 0–4 h | 4–8 h | 8–16 h | 16–24 h |
|---|---|---|---|---|---|
| full | kf_state | 0.929 | 0.883 | 0.840 | 0.761 |
| full | twin_param_all | 0.931 | 0.885 | 0.808 | 0.704 |
| full | twin_param_hier | 0.935 | 0.907 | 0.882 | 0.825 |
| full | twin_param_window | 0.932 | 0.891 | 0.798 | 0.574 |
| full | twin_pop_future | 0.934 | 0.905 | 0.879 | 0.825 |
| rand02 | kf_state | 0.849 | 0.783 | 0.617 | 0.484 |
| rand02 | twin_param_all | 0.872 | 0.858 | 0.825 | 0.860 |
| rand02 | twin_param_hier | 0.855 | 0.808 | 0.662 | 0.521 |
| rand02 | twin_param_window | 0.844 | 0.722 | 0.527 | 0.425 |
| rand02 | twin_pop_future | 0.855 | 0.806 | 0.661 | 0.521 |
| rand10 | kf_state | 0.894 | 0.845 | 0.722 | 0.546 |
| rand10 | twin_param_all | 0.904 | 0.871 | 0.791 | 0.803 |
| rand10 | twin_param_hier | 0.900 | 0.872 | 0.774 | 0.597 |
| rand10 | twin_param_window | 0.894 | 0.819 | 0.626 | 0.458 |
| rand10 | twin_pop_future | 0.899 | 0.869 | 0.771 | 0.597 |
| rand10_hourly | kf_state | 0.868 | 0.814 | 0.680 | 0.530 |
| rand10_hourly | twin_param_all | 0.883 | 0.860 | 0.814 | 0.851 |
| rand10_hourly | twin_param_hier | 0.874 | 0.840 | 0.729 | 0.574 |
| rand10_hourly | twin_param_window | 0.867 | 0.776 | 0.589 | 0.450 |
| rand10_hourly | twin_pop_future | 0.873 | 0.838 | 0.726 | 0.574 |
| rand10_noisy | kf_state | 0.852 | 0.768 | 0.587 | 0.471 |
| rand10_noisy | twin_param_all | 0.872 | 0.843 | 0.797 | 0.843 |
| rand10_noisy | twin_param_hier | 0.859 | 0.795 | 0.632 | 0.506 |
| rand10_noisy | twin_param_window | 0.845 | 0.698 | 0.498 | 0.415 |
| rand10_noisy | twin_pop_future | 0.859 | 0.794 | 0.629 | 0.507 |
| rand30_hourly | kf_state | 0.901 | 0.852 | 0.744 | 0.583 |
| rand30_hourly | twin_param_all | 0.908 | 0.867 | 0.786 | 0.798 |
| rand30_hourly | twin_param_hier | 0.907 | 0.879 | 0.795 | 0.639 |
| rand30_hourly | twin_param_window | 0.902 | 0.836 | 0.665 | 0.489 |
| rand30_hourly | twin_pop_future | 0.906 | 0.876 | 0.791 | 0.637 |
| rows10 | kf_state | 0.799 | 0.723 | 0.584 | 0.480 |
| rows10 | twin_param_all | 0.812 | 0.780 | 0.718 | 0.669 |
| rows10 | twin_param_hier | 0.804 | 0.745 | 0.624 | 0.515 |
| rows10 | twin_param_window | 0.787 | 0.665 | 0.510 | 0.424 |
| rows10 | twin_pop_future | 0.804 | 0.743 | 0.621 | 0.516 |

## Primary RMSE by forecast origin (frame index)

| setting | method | 6 | 12 | 24 | 36 | 48 |
|---|---|---|---|---|---|---|
| full | kf_state | 338.3 | 330.0 | 328.6 | 328.3 | 328.2 |
| full | twin_param_all | 479.3 | 392.4 | 394.2 | 338.3 | 327.0 |
| full | twin_param_hier | 344.6 | 334.1 | 321.6 | 313.1 | 304.2 |
| full | twin_param_window | 620.6 | 404.1 | 388.5 | 335.8 | 325.2 |
| full | twin_pop_future | 342.3 | 332.0 | 327.5 | 322.4 | 310.8 |
| rand02 | kf_state | 581.3 | 527.8 | 479.9 | 468.2 | 475.7 |
| rand02 | twin_param_all | 730.4 | 562.2 | 446.9 | 463.2 | 449.0 |
| rand02 | twin_param_hier | 602.4 | 557.4 | 488.1 | 458.3 | 446.0 |
| rand02 | twin_param_window | 1041.9 | 838.8 | 671.0 | 521.5 | 489.3 |
| rand02 | twin_pop_future | 602.4 | 557.4 | 488.6 | 461.3 | 450.5 |
| rand10 | kf_state | 476.8 | 430.6 | 388.4 | 378.1 | 379.9 |
| rand10 | twin_param_all | 636.5 | 480.7 | 436.8 | 405.5 | 381.9 |
| rand10 | twin_param_hier | 492.6 | 451.9 | 390.3 | 363.4 | 351.9 |
| rand10 | twin_param_window | 920.5 | 638.9 | 549.9 | 414.1 | 388.2 |
| rand10 | twin_pop_future | 492.6 | 452.2 | 393.6 | 371.9 | 359.2 |
| rand10_hourly | kf_state | 516.2 | 469.7 | 428.6 | 421.6 | 424.6 |
| rand10_hourly | twin_param_all | 579.0 | 474.6 | 421.5 | 431.7 | 409.3 |
| rand10_hourly | twin_param_hier | 533.4 | 494.0 | 432.8 | 408.7 | 394.7 |
| rand10_hourly | twin_param_window | 964.9 | 701.7 | 597.0 | 465.2 | 435.1 |
| rand10_hourly | twin_pop_future | 533.4 | 494.2 | 435.0 | 414.9 | 401.5 |
| rand10_noisy | kf_state | 589.5 | 545.1 | 490.7 | 471.2 | 477.7 |
| rand10_noisy | twin_param_all | 640.6 | 523.7 | 449.6 | 451.2 | 432.4 |
| rand10_noisy | twin_param_hier | 611.4 | 575.5 | 499.6 | 458.5 | 442.4 |
| rand10_noisy | twin_param_window | 1048.1 | 821.5 | 687.1 | 532.9 | 490.7 |
| rand10_noisy | twin_pop_future | 611.4 | 576.3 | 500.3 | 462.7 | 447.9 |
| rand30_hourly | kf_state | 450.2 | 408.0 | 375.1 | 368.1 | 370.2 |
| rand30_hourly | twin_param_all | 549.0 | 421.9 | 429.9 | 391.1 | 370.4 |
| rand30_hourly | twin_param_hier | 464.5 | 425.8 | 375.0 | 353.0 | 343.1 |
| rand30_hourly | twin_param_window | 790.7 | 584.6 | 515.5 | 393.7 | 374.2 |
| rand30_hourly | twin_pop_future | 464.5 | 426.7 | 379.7 | 361.9 | 350.1 |
| rows10 | kf_state | 618.8 | 599.8 | 573.3 | 561.8 | 564.7 |
| rows10 | twin_param_all | 805.7 | 653.5 | 653.7 | 526.5 | 535.4 |
| rows10 | twin_param_hier | 638.7 | 628.5 | 582.3 | 551.0 | 536.1 |
| rows10 | twin_param_window | 1037.3 | 853.5 | 756.1 | 609.0 | 569.4 |
| rows10 | twin_pop_future | 638.9 | 628.8 | 586.0 | 558.6 | 541.5 |

## Gated identifiability of past-window estimates (all experiments and seeds)

`rank_pos`: share of (experiment, seed) with informed rank > 0; `informed_*`: share where that front coordinate's data variance is below its training-population variance; `beta_*`: past→future regression slope of the hierarchical predictor (shrunk correlation × SD ratio).

| setting | origin | gated_rank | rank_pos | informed_c | informed_l | informed_K | lam_max | robust_sd_c | robust_sd_l | total_sd_c | total_sd_l | beta_c | beta_l | beta_K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 6 | 1.62 | 1.00 | 0.25 | 0.25 | 0.88 | 3.58 | 0.15 | 0.20 | 0.15 | 0.21 | 0.01 | -0.01 | 0.04 |
| full | 12 | 1.75 | 1.00 | 0.12 | 0.75 | 0.88 | 7.18 | 0.13 | 0.13 | 0.13 | 0.14 | 0.00 | 0.02 | 0.12 |
| full | 24 | 1.75 | 1.00 | 0.25 | 0.50 | 1.00 | 11.13 | 0.06 | 0.11 | 0.06 | 0.11 | 0.00 | 0.07 | 0.41 |
| full | 36 | 1.88 | 1.00 | 0.38 | 0.62 | 1.00 | 12.30 | 0.06 | 0.10 | 0.07 | 0.10 | 0.02 | 0.07 | 0.49 |
| full | 48 | 1.62 | 1.00 | 0.50 | 0.00 | 1.00 | 27.27 | 0.06 | 0.10 | 0.07 | 0.10 | 0.01 | 0.00 | 0.32 |
| rand02 | 6 | 0.04 | 0.04 | 0.00 | 0.00 | 0.04 | 0.19 | 1.00 | 1.26 | 1.04 | 1.29 | 0.00 | 0.00 | 0.00 |
| rand02 | 12 | 0.12 | 0.12 | 0.00 | 0.00 | 0.04 | 0.40 | 0.59 | 0.68 | 0.76 | 0.82 | 0.00 | 0.00 | 0.00 |
| rand02 | 24 | 0.50 | 0.50 | 0.00 | 0.00 | 0.21 | 0.94 | 0.28 | 0.37 | 0.32 | 0.39 | 0.00 | 0.00 | 0.06 |
| rand02 | 36 | 0.62 | 0.62 | 0.00 | 0.00 | 0.54 | 1.55 | 0.24 | 0.32 | 0.28 | 0.35 | 0.00 | 0.00 | 0.20 |
| rand02 | 48 | 0.83 | 0.83 | 0.00 | 0.00 | 0.67 | 2.67 | 0.29 | 0.37 | 0.30 | 0.39 | 0.00 | 0.00 | 0.17 |
| rand10 | 6 | 0.08 | 0.08 | 0.00 | 0.00 | 0.04 | 0.44 | 0.59 | 0.84 | 0.67 | 0.87 | 0.00 | 0.00 | 0.00 |
| rand10 | 12 | 0.62 | 0.58 | 0.00 | 0.04 | 0.08 | 1.11 | 0.29 | 0.42 | 0.31 | 0.44 | 0.00 | 0.00 | 0.01 |
| rand10 | 24 | 1.08 | 0.96 | 0.00 | 0.00 | 0.79 | 3.12 | 0.14 | 0.19 | 0.15 | 0.21 | 0.00 | 0.00 | 0.27 |
| rand10 | 36 | 1.38 | 1.00 | 0.00 | 0.00 | 1.00 | 5.76 | 0.13 | 0.19 | 0.14 | 0.20 | 0.00 | 0.00 | 0.44 |
| rand10 | 48 | 1.12 | 1.00 | 0.00 | 0.00 | 1.00 | 8.60 | 0.15 | 0.22 | 0.16 | 0.22 | 0.00 | 0.00 | 0.30 |
| rand10_hourly | 6 | 0.08 | 0.08 | 0.00 | 0.00 | 0.00 | 0.36 | 0.50 | 0.64 | 0.55 | 0.73 | 0.00 | 0.00 | 0.00 |
| rand10_hourly | 12 | 0.42 | 0.42 | 0.00 | 0.04 | 0.08 | 0.91 | 0.32 | 0.39 | 0.33 | 0.43 | 0.00 | 0.00 | 0.01 |
| rand10_hourly | 24 | 0.71 | 0.71 | 0.00 | 0.00 | 0.46 | 2.08 | 0.20 | 0.25 | 0.21 | 0.27 | 0.00 | 0.00 | 0.15 |
| rand10_hourly | 36 | 1.08 | 0.96 | 0.00 | 0.00 | 0.79 | 2.94 | 0.17 | 0.24 | 0.18 | 0.25 | 0.00 | 0.00 | 0.32 |
| rand10_hourly | 48 | 1.04 | 1.00 | 0.00 | 0.00 | 0.92 | 4.81 | 0.21 | 0.31 | 0.23 | 0.32 | 0.00 | 0.00 | 0.25 |
| rand10_noisy | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.27 | 0.78 | 1.04 | 0.82 | 1.10 | 0.00 | 0.00 | 0.00 |
| rand10_noisy | 12 | 0.38 | 0.38 | 0.00 | 0.08 | 0.00 | 0.87 | 0.40 | 0.48 | 0.43 | 0.55 | 0.00 | 0.00 | 0.00 |
| rand10_noisy | 24 | 0.71 | 0.67 | 0.00 | 0.00 | 0.46 | 1.91 | 0.19 | 0.24 | 0.21 | 0.26 | 0.00 | 0.00 | 0.16 |
| rand10_noisy | 36 | 0.92 | 0.92 | 0.00 | 0.00 | 0.67 | 2.35 | 0.18 | 0.26 | 0.20 | 0.27 | 0.00 | 0.00 | 0.26 |
| rand10_noisy | 48 | 0.92 | 0.88 | 0.00 | 0.00 | 0.83 | 3.80 | 0.21 | 0.33 | 0.22 | 0.34 | 0.00 | 0.00 | 0.21 |
| rand30_hourly | 6 | 0.38 | 0.38 | 0.00 | 0.00 | 0.08 | 0.77 | 0.35 | 0.51 | 0.43 | 0.56 | 0.00 | 0.00 | 0.00 |
| rand30_hourly | 12 | 0.96 | 0.88 | 0.00 | 0.17 | 0.12 | 2.12 | 0.19 | 0.25 | 0.19 | 0.26 | 0.00 | 0.01 | 0.02 |
| rand30_hourly | 24 | 1.21 | 1.00 | 0.00 | 0.00 | 0.92 | 4.61 | 0.12 | 0.17 | 0.13 | 0.17 | 0.00 | 0.00 | 0.33 |
| rand30_hourly | 36 | 1.62 | 1.00 | 0.00 | 0.00 | 1.00 | 6.70 | 0.12 | 0.17 | 0.13 | 0.17 | 0.00 | 0.00 | 0.45 |
| rand30_hourly | 48 | 1.33 | 1.00 | 0.00 | 0.00 | 1.00 | 12.88 | 0.14 | 0.20 | 0.15 | 0.20 | 0.00 | 0.00 | 0.30 |
| rows10 | 6 | 0.46 | 0.46 | 0.00 | 0.00 | 0.29 | 0.95 | 1.26 | 1.32 | 1.27 | 1.37 | 0.00 | 0.00 | 0.01 |
| rows10 | 12 | 0.92 | 0.92 | 0.00 | 0.00 | 0.25 | 1.31 | 0.48 | 0.46 | 0.50 | 0.51 | 0.00 | 0.00 | 0.02 |
| rows10 | 24 | 0.83 | 0.83 | 0.00 | 0.00 | 0.67 | 3.32 | 0.17 | 0.25 | 0.18 | 0.28 | 0.00 | 0.00 | 0.23 |
| rows10 | 36 | 1.00 | 0.88 | 0.00 | 0.00 | 0.83 | 6.21 | 0.17 | 0.22 | 0.19 | 0.23 | 0.00 | 0.00 | 0.38 |
| rows10 | 48 | 1.00 | 1.00 | 0.00 | 0.00 | 0.92 | 4.23 | 0.18 | 0.26 | 0.20 | 0.28 | 0.00 | 0.00 | 0.25 |

## Future-parameter prediction error (log units) vs the held-out experiment's own future-window fit (scoring only)

| setting | method | |err| c | |err| ℓ | |err| K | cov90 c | cov90 ℓ | cov90 K |
|---|---|---|---|---|---|---|---|
| full | kf_state | 0.068 | 0.124 | 0.082 | 0.000 | 0.000 | 0.000 |
| full | twin_param_all | 0.209 | 0.298 | 0.094 | 0.375 | 0.400 | 0.325 |
| full | twin_param_hier | 0.031 | 0.066 | 0.065 | 0.850 | 0.850 | 0.950 |
| full | twin_param_window | 0.105 | 0.255 | 0.099 | 0.450 | 0.300 | 0.250 |
| full | twin_pop_future | 0.031 | 0.064 | 0.077 | 0.850 | 0.850 | 0.875 |
| rand02 | kf_state | 0.068 | 0.124 | 0.082 | 0.000 | 0.000 | 0.000 |
| rand02 | twin_param_all | 0.391 | 0.454 | 0.350 | 0.942 | 0.975 | 0.642 |
| rand02 | twin_param_hier | 0.031 | 0.064 | 0.071 | 0.850 | 0.850 | 0.900 |
| rand02 | twin_param_window | 0.098 | 0.293 | 0.105 | 0.558 | 0.333 | 0.475 |
| rand02 | twin_pop_future | 0.031 | 0.064 | 0.077 | 0.850 | 0.850 | 0.875 |
| rand10 | kf_state | 0.068 | 0.124 | 0.082 | 0.000 | 0.000 | 0.000 |
| rand10 | twin_param_all | 0.274 | 0.332 | 0.302 | 0.858 | 0.950 | 0.508 |
| rand10 | twin_param_hier | 0.031 | 0.065 | 0.062 | 0.850 | 0.850 | 0.950 |
| rand10 | twin_param_window | 0.098 | 0.264 | 0.106 | 0.542 | 0.392 | 0.375 |
| rand10 | twin_pop_future | 0.031 | 0.064 | 0.077 | 0.850 | 0.850 | 0.875 |
| rand10_hourly | kf_state | 0.068 | 0.124 | 0.082 | 0.000 | 0.000 | 0.000 |
| rand10_hourly | twin_param_all | 0.298 | 0.292 | 0.226 | 0.867 | 0.992 | 0.550 |
| rand10_hourly | twin_param_hier | 0.031 | 0.065 | 0.065 | 0.850 | 0.850 | 0.942 |
| rand10_hourly | twin_param_window | 0.099 | 0.277 | 0.110 | 0.542 | 0.358 | 0.383 |
| rand10_hourly | twin_pop_future | 0.031 | 0.064 | 0.077 | 0.850 | 0.850 | 0.875 |
| rand10_noisy | kf_state | 0.068 | 0.124 | 0.082 | 0.000 | 0.000 | 0.000 |
| rand10_noisy | twin_param_all | 0.356 | 0.388 | 0.272 | 0.917 | 0.975 | 0.650 |
| rand10_noisy | twin_param_hier | 0.031 | 0.065 | 0.068 | 0.850 | 0.850 | 0.917 |
| rand10_noisy | twin_param_window | 0.100 | 0.284 | 0.107 | 0.533 | 0.358 | 0.442 |
| rand10_noisy | twin_pop_future | 0.031 | 0.064 | 0.077 | 0.850 | 0.850 | 0.875 |
| rand30_hourly | kf_state | 0.068 | 0.124 | 0.082 | 0.000 | 0.000 | 0.000 |
| rand30_hourly | twin_param_all | 0.237 | 0.245 | 0.200 | 0.808 | 0.867 | 0.475 |
| rand30_hourly | twin_param_hier | 0.031 | 0.064 | 0.061 | 0.850 | 0.850 | 0.950 |
| rand30_hourly | twin_param_window | 0.094 | 0.237 | 0.102 | 0.583 | 0.392 | 0.358 |
| rand30_hourly | twin_pop_future | 0.031 | 0.064 | 0.077 | 0.850 | 0.850 | 0.875 |
| rows10 | kf_state | 0.068 | 0.124 | 0.082 | 0.000 | 0.000 | 0.000 |
| rows10 | twin_param_all | 0.874 | 0.975 | 0.111 | 0.367 | 0.467 | 0.433 |
| rows10 | twin_param_hier | 0.031 | 0.064 | 0.066 | 0.850 | 0.850 | 0.908 |
| rows10 | twin_param_window | 0.101 | 0.295 | 0.103 | 0.533 | 0.375 | 0.325 |
| rows10 | twin_pop_future | 0.031 | 0.064 | 0.077 | 0.850 | 0.850 | 0.875 |

## Pre-registered promotion rule for `twin_param_hier`

| setting | folds with rank>0 at ≥½ origins | (a) | candidate | kf_state | exps better | every seed | (b) | adaptation claimed | Δ vs matched corrected baseline | better vs matched corrected baseline | Δ vs Phase 9 nested | better vs Phase 9 nested |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 8 | True | 323.5 | 330.7 | 4 | True | False | False | 13.4 | 0 | 5.4 | 1 |
| rand10 | 8 | True | 410.0 | 410.8 | 4 | True | False | False | 10.6 | 3 | 37.2 | 1 |
| rand02 | 4 | False | 510.5 | 506.6 | 2 | False | False | False | 75.6 | 0 | 96.0 | 0 |
| rows10 | 8 | True | 587.3 | 583.7 | 2 | False | False | False | 167.8 | 0 | 136.5 | 0 |
| rand10_noisy | 5 | False | 517.5 | 514.8 | 2 | False | False | False | 96.9 | 0 | 105.7 | 0 |
| rand10_hourly | 5 | False | 452.7 | 452.1 | 3 | False | False | False | 53.3 | 0 | 60.7 | 0 |
| rand30_hourly | 8 | True | 392.3 | 394.3 | 4 | True | False | False | 13.0 | 3 | 32.3 | 0 |

Criterion (b) holds in 0 setting(s); the nested correction on top of `twin_param_hier` is not run (pre-registered: needs ≥ 2).
