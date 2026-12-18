# Phase 10 identifiability on the real MDCK experiments

Each fit uses one experiment's recorded frames only, from the recorded frame at the window start, with noise SD from second temporal differences. Front coordinates: c = 2√(Dr), ℓ = √(D/r).

## Growing windows: information and conditioning (median over 8 experiments)

| window | robust/naive sd (median) | corr(logD,logr) naive | corr(logD,logr) robust | corr(logc,logℓ) robust | cond φ (robust) | cond ψ (robust) | jacobian rank | informed rank (prior sd 0.5) | multistart spread |
|---|---|---|---|---|---|---|---|---|---|
| 0-12 | 9.24 | -0.56 | -0.52 | 0.59 | 69.92 | 36.15 | 3.00 | 3.00 | 0.00 |
| 0-24 | 14.27 | -0.76 | -0.78 | 0.68 | 99.18 | 52.92 | 3.00 | 3.00 | 0.00 |
| 0-48 | 19.25 | -0.88 | -0.86 | 0.77 | 88.51 | 49.29 | 3.00 | 3.00 | 0.00 |
| 0-76 | 24.24 | -0.93 | -0.82 | 0.79 | 78.77 | 50.19 | 3.00 | 3.00 | 0.00 |

## Growing windows: estimates (mean ± SD over experiments)

| window | logD | logr | logK | logc_psi | logℓ_psi | logK_psi |
|---|---|---|---|---|---|---|
| 0-12 | 6.75 ± 0.23 | -0.80 ± 0.20 | 7.77 ± 0.06 | 3.67 ± 0.09 | 3.77 ± 0.20 | 7.77 ± 0.06 |
| 0-24 | 6.92 ± 0.22 | -0.94 ± 0.20 | 7.76 ± 0.06 | 3.68 ± 0.06 | 3.93 ± 0.20 | 7.76 ± 0.06 |
| 0-48 | 7.09 ± 0.18 | -1.11 ± 0.14 | 7.75 ± 0.06 | 3.68 ± 0.05 | 4.10 ± 0.15 | 7.75 ± 0.06 |
| 0-76 | 7.19 ± 0.17 | -1.27 ± 0.12 | 7.81 ± 0.07 | 3.65 ± 0.04 | 4.23 ± 0.14 | 7.81 ± 0.07 |

## Drift across sliding 4-h windows (0–12, …, 60–76): constant-parameter test with robust SDs

| coordinate | range_median | last_minus_first_mean | chi2_df_median | experiments_p_below_0_01 | robust_sd_median |
|---|---|---|---|---|---|
| logD | 0.16 | 0.11 | 0.29 | 0 | 0.11 |
| logr | 0.52 | -0.55 | 9.38 | 8 | 0.07 |
| logK | 0.22 | 0.20 | 20.30 | 8 | 0.02 |
| logc_psi | 0.27 | -0.22 | 4.73 | 5 | 0.05 |
| logℓ_psi | 0.29 | 0.33 | 2.34 | 3 | 0.08 |
| logK_psi | 0.22 | 0.20 | 20.30 | 8 | 0.02 |

Per-experiment values in drift.csv. A constant parameter gives χ²/df ≈ 1.

## Hierarchical structure (0–76 window, 8 experiments)

| coordinate | between-experiment SD | median within-experiment robust SD | shrinkage to population | circular mean | triangular mean |
|---|---|---|---|---|---|
| logD | 0.170 | 0.128 | 0.364 | 7.103 | 7.284 |
| logr | 0.116 | 0.071 | 0.269 | -1.250 | -1.294 |
| logK | 0.069 | 0.019 | 0.073 | 7.871 | 7.758 |
| logc_psi | 0.044 | 0.036 | 0.401 | 3.620 | 3.688 |
| logℓ_psi | 0.139 | 0.099 | 0.337 | 4.177 | 4.289 |
| logK_psi | 0.069 | 0.019 | 0.073 | 7.871 | 7.758 |

## Moving-block bootstrap check (window [0, 24], 30 replicates, blocks of 4 frames)

| experiment | parameter | naive sd | robust sd | block-bootstrap sd |
|---|---|---|---|---|
| 1 | logD | 0.0118 | 0.1188 | 0.0815 |
| 1 | logr | 0.0078 | 0.0730 | 0.0388 |
| 1 | logK | 0.0015 | 0.0240 | 0.0048 |
| 1 | logc (front) | 0.0044 | 0.0488 | 0.0234 |
| 1 | logℓ (front) | 0.0090 | 0.0856 | 0.0594 |
| 1 | logK (front) | 0.0015 | 0.0240 | 0.0048 |
| 3 | logD | 0.0126 | 0.2154 | 0.0702 |
| 3 | logr | 0.0065 | 0.1169 | 0.0320 |
| 3 | logK | 0.0012 | 0.0404 | 0.0144 |
| 3 | logc (front) | 0.0041 | 0.0660 | 0.0210 |
| 3 | logℓ (front) | 0.0092 | 0.1602 | 0.0503 |
| 3 | logK (front) | 0.0012 | 0.0404 | 0.0144 |

## Profile likelihoods in front coordinates (median over experiments)

Δcost = ½Σr²/σ² above its minimum; 95 % intervals use Δ ≤ 1.92. 'Adjusted' rescales Δ by (naive/robust SD)², the information lost to residual correlation; inf = the interval leaves the ±1 grid.

| window | coordinate | max Δcost on ±1 | 95% width naive | 95% width adjusted |
|---|---|---|---|---|
| 0-24 | logK | 28789.813 | 0.000 | 0.061 |
| 0-24 | logc | 49075.890 | 0.001 | 0.200 |
| 0-24 | logℓ | 7029.013 | 0.004 | 0.502 |
| 0-76 | logK | 670543.631 | 0.000 | 0.018 |
| 0-76 | logc | 271181.332 | 0.000 | 0.065 |
| 0-76 | logℓ | 39368.961 | 0.001 | 0.366 |
