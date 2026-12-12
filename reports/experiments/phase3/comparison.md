# Phase 3 comparison (Track A, protocol v2)

Folds: [1, 2, 3, 4, 5, 6, 7, 8]. Primary metric: RMSE in cells mm⁻², averaged over horizons, then origins (6, 12, 24, 36, 48), then experiments with equal weight. Stochastic methods: mean over seeds within an experiment; 'SD over seeds' is the SD of the eight-fold mean across seeds.

## Overall

| method | seeds | RMSE | SD over seeds | SD over experiments | vs offline | better / worse than offline | MAE | rel. L2 | front error (µm) | coverage90 | width90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence | 1 | 659.6 | — | 72.0 | 333.9 | 0 / 8 | 409.4 | 0.419 | 200.9 | — | — |
| offline Fisher–KPP | 1 | 325.7 | — | 37.1 | 0.0 | 0 / 0 | 205.6 | 0.211 | 57.6 | — | — |
| offline + correction | 1 | 310.1 | — | 24.9 | -15.6 | 8 / 0 | 197.2 | 0.203 | 56.3 | — | — |
| reference twin (Phase 2 twin_param) | 3 | 355.3 | 2.1 | 34.3 | 29.6 | 1 / 7 | 228.7 | 0.230 | 73.9 | 0.655 | 486.8 |
| reference twin + correction | 1 | 347.5 | — | 32.8 | 21.8 | 1 / 7 | 225.4 | 0.225 | 71.5 | — | — |
| state EnKF (POD state, fixed parameters) | 3 | 610.9 | 47.6 | 39.8 | 285.2 | 0 / 8 | 518.1 | 0.399 | 232.9 | 0.685 | 1558.9 |
| state + parameter EnKF | 3 | 486.0 | 9.7 | 65.6 | 160.3 | 0 / 8 | 362.1 | 0.313 | 140.4 | 0.507 | 458.8 |
| improved twin (nested selection) | 3 | 335.2 | 8.8 | 27.1 | 9.5 | 1 / 7 | 222.9 | 0.218 | 57.0 | 0.918 | 1112.6 |
| improved twin + correction | 1 | 311.6 | — | 24.1 | -14.1 | 8 / 0 | 199.4 | 0.204 | 56.7 | — | — |

## Primary RMSE by held-out experiment (mean over seeds)

| experiment | geometry | persistence | offline Fisher–KPP | offline + correction | reference twin (Phase 2 twin_param) | reference twin + correction | state EnKF (POD state, fixed parameters) | state + parameter EnKF | improved twin (nested selection) | improved twin + correction |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | circular | 720.2 | 353.1 | 330.5 | 390.8 | 376.7 | 566.7 | 589.4 | 353.8 | 332.7 |
| 2 | circular | 707.2 | 336.4 | 326.1 | 354.0 | 346.8 | 574.4 | 434.0 | 342.8 | 326.1 |
| 3 | triangular | 621.8 | 303.0 | 298.2 | 342.4 | 331.5 | 633.7 | 493.2 | 312.9 | 299.3 |
| 4 | triangular | 621.7 | 302.1 | 295.9 | 343.3 | 341.6 | 644.7 | 486.4 | 319.4 | 298.4 |
| 5 | circular | 725.8 | 350.1 | 338.2 | 411.6 | 402.2 | 564.6 | 562.5 | 354.2 | 339.0 |
| 6 | circular | 741.5 | 388.4 | 333.4 | 368.0 | 364.0 | 596.4 | 496.7 | 381.8 | 333.1 |
| 7 | triangular | 569.0 | 290.3 | 286.2 | 304.7 | 302.1 | 663.1 | 413.3 | 311.5 | 288.8 |
| 8 | triangular | 569.3 | 282.0 | 272.4 | 327.4 | 315.1 | 643.6 | 412.1 | 305.2 | 275.0 |

## RMSE by forecast origin (frame index; mean over experiments)

| method | 6 | 12 | 24 | 36 | 48 |
|---|---|---|---|---|---|
| persistence | 767.9 | 744.7 | 673.2 | 599.4 | 512.7 |
| offline Fisher–KPP | 323.6 | 325.5 | 326.5 | 326.3 | 326.4 |
| offline + correction | 313.3 | 311.1 | 308.7 | 306.6 | 310.8 |
| reference twin (Phase 2 twin_param) | 404.0 | 366.9 | 354.7 | 331.6 | 319.1 |
| reference twin + correction | 377.9 | 350.9 | 356.3 | 332.0 | 320.4 |
| state EnKF (POD state, fixed parameters) | 787.1 | 735.8 | 623.5 | 499.9 | 408.2 |
| state + parameter EnKF | 551.6 | 571.5 | 471.4 | 456.5 | 378.8 |
| improved twin (nested selection) | 343.0 | 338.3 | 335.3 | 331.4 | 328.0 |
| improved twin + correction | 316.2 | 313.5 | 310.2 | 307.0 | 310.9 |

## RMSE by horizon (hours; mean over experiments, origins and seeds)

| method | (0, 1] | (1, 2] | (2, 4] | (4, 8] | (8, 12] | (12, 16] | (16, 24] |
|---|---|---|---|---|---|---|---|
| persistence | 188.9 | 295.9 | 376.2 | 531.0 | 727.6 | 926.9 | 1176.6 |
| offline Fisher–KPP | 167.5 | 228.3 | 263.1 | 306.7 | 344.5 | 374.9 | 417.1 |
| offline + correction | 172.5 | 228.9 | 260.0 | 297.2 | 328.6 | 351.5 | 382.4 |
| reference twin (Phase 2 twin_param) | 168.6 | 228.6 | 262.1 | 309.6 | 372.9 | 450.3 | 538.1 |
| reference twin + correction | 171.1 | 228.1 | 260.2 | 305.9 | 365.4 | 435.6 | 502.8 |
| state EnKF (POD state, fixed parameters) | 192.3 | 250.3 | 301.4 | 442.5 | 693.4 | 953.1 | 1181.6 |
| state + parameter EnKF | 208.4 | 268.7 | 313.7 | 401.6 | 531.0 | 656.8 | 810.0 |
| improved twin (nested selection) | 168.4 | 229.8 | 265.7 | 310.2 | 352.1 | 391.5 | 452.6 |
| improved twin + correction | 174.1 | 228.5 | 259.5 | 297.9 | 329.8 | 353.0 | 389.2 |

## Raw ensemble 90 % coverage by horizon

| method | (0, 1] | (1, 2] | (2, 4] | (4, 8] | (8, 12] | (12, 16] | (16, 24] |
|---|---|---|---|---|---|---|---|
| state EnKF (POD state, fixed parameters) | 0.876 | 0.870 | 0.856 | 0.705 | 0.562 | 0.548 | 0.579 |
| state + parameter EnKF | 0.805 | 0.728 | 0.665 | 0.555 | 0.459 | 0.413 | 0.353 |
| improved twin (nested selection) | 0.875 | 0.870 | 0.896 | 0.925 | 0.941 | 0.946 | 0.943 |
| reference twin (Phase 2 twin_param) | 0.835 | 0.771 | 0.738 | 0.688 | 0.634 | 0.587 | 0.568 |

## Twin settings selected on the inner folds

| experiment | selected | inner reference | inner selected | stage-1 runner-up | stage-2 additions tried / accepted |
|---|---|---|---|---|---|
| 1 | update_none | 350.8 | 322.1 | obs_x8 (330.2) | 7 / 0 |
| 2 | update_none | 354.6 | 323.8 | obs_x8 (333.8) | 6 / 0 |
| 3 | update_none | 349.8 | 326.8 | obs_x8 (330.9) | 5 / 0 |
| 4 | update_none | 356.3 | 326.1 | obs_x8 (329.6) | 9 / 0 |
| 5 | update_none | 347.1 | 321.9 | obs_x8 (332.6) | 6 / 0 |
| 6 | update_none+prior_x0.5 | 350.0 | 317.8 | obs_x8 (330.6) | 6 / 1 |
| 7 | update_none | 352.9 | 327.9 | obs_x4 (337.8) | 6 / 0 |
| 8 | update_none | 359.9 | 328.4 | obs_x8 (337.2) | 7 / 0 |
