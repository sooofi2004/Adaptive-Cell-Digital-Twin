# Phase 10 synthetic parameter recovery

620 fits (main: 540, geometry: 24, exact_ic: 24, misspecified: 24, k_unidentifiable: 8). Errors are estimate − truth in log units; coverage of central 90 % intervals from the naive (independent-pixel) and cluster-robust covariances. 'Informed rank' counts prior-whitened directions where the robust information is at least the prior's (prior SD 0.5 in each log-parameter).

## Main grid by observation pattern

| pattern | n | bias logD | RMSE logD | bias logr | RMSE logr | bias logK | RMSE logK | cov90 naive D | cov90 robust D | cov90 naive r | cov90 robust r | cov90 naive K | cov90 robust K | informed rank (mean) | naive-information rank (mean) | corr(logD,logr) | corr(logc,logℓ) | cond φ / cond ψ (median) | multistart spread max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 108.00 | 0.33 | 0.53 | -0.22 | 0.33 | 0.03 | 0.04 | 0.06 | 0.31 | 0.07 | 0.31 | 0.08 | 0.31 | 3.00 | 3.00 | -0.52 | 0.16 | 1.85 | 0.00 |
| rand02 | 108.00 | 1.03 | 1.19 | -0.91 | 1.02 | 0.41 | 0.68 | 0.01 | 0.07 | 0.06 | 0.42 | 0.18 | 0.80 | 2.53 | 2.93 | -0.65 | -0.67 | 1.19 | 0.00 |
| rand10 | 108.00 | 0.89 | 1.07 | -0.75 | 0.85 | 0.25 | 0.30 | 0.00 | 0.14 | 0.06 | 0.38 | 0.02 | 0.61 | 2.73 | 2.99 | -0.67 | -0.61 | 1.41 | 0.00 |
| rand10_hourly | 108.00 | 0.94 | 1.13 | -0.83 | 0.93 | 0.30 | 0.37 | 0.03 | 0.18 | 0.06 | 0.39 | 0.05 | 0.72 | 2.67 | 2.94 | -0.62 | -0.62 | 1.32 | 0.00 |
| rows10 | 108.00 | 1.10 | 1.29 | -1.02 | 1.14 | 0.55 | 0.96 | 0.03 | 0.19 | 0.01 | 0.50 | 0.06 | 0.99 | 2.14 | 2.93 | -0.61 | -0.65 | 1.12 | 0.00 |

## Main grid by pattern and window

| pattern | window | n | bias logD | RMSE logD | bias logr | RMSE logr | bias logK | RMSE logK | cov90 naive D | cov90 robust D | cov90 naive r | cov90 robust r | cov90 naive K | cov90 robust K | informed rank (mean) | naive-information rank (mean) | corr(logD,logr) | corr(logc,logℓ) | cond φ / cond ψ (median) | multistart spread max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0-12 | 36.00 | 0.12 | 0.22 | -0.17 | 0.22 | 0.03 | 0.04 | 0.19 | 0.47 | 0.14 | 0.42 | 0.14 | 0.44 | 3.00 | 3.00 | -0.67 | -0.54 | 1.67 | 0.00 |
| full | 0-36 | 36.00 | 0.52 | 0.78 | -0.40 | 0.51 | 0.06 | 0.06 | 0.00 | 0.14 | 0.00 | 0.00 | 0.00 | 0.08 | 3.00 | 3.00 | -0.73 | 0.32 | 1.83 | 0.00 |
| full | 24-36 | 36.00 | 0.33 | 0.45 | -0.08 | 0.12 | 0.01 | 0.01 | 0.00 | 0.33 | 0.08 | 0.50 | 0.11 | 0.42 | 3.00 | 3.00 | -0.15 | 0.72 | 1.99 | 0.00 |
| rand02 | 0-12 | 36.00 | 0.73 | 0.85 | -1.03 | 1.11 | 0.69 | 1.07 | 0.03 | 0.22 | 0.03 | 0.67 | 0.33 | 1.00 | 2.00 | 2.81 | -0.65 | -0.89 | 0.84 | 0.00 |
| rand02 | 0-36 | 36.00 | 1.03 | 1.25 | -1.06 | 1.14 | 0.37 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.39 | 2.83 | 3.00 | -0.79 | -0.59 | 1.04 | 0.00 |
| rand02 | 24-36 | 36.00 | 1.34 | 1.40 | -0.64 | 0.75 | 0.17 | 0.28 | 0.00 | 0.00 | 0.17 | 0.58 | 0.19 | 1.00 | 2.75 | 2.97 | -0.51 | -0.54 | 1.89 | 0.00 |
| rand10 | 0-12 | 36.00 | 0.56 | 0.69 | -0.83 | 0.89 | 0.37 | 0.42 | 0.00 | 0.17 | 0.00 | 0.64 | 0.03 | 1.00 | 2.22 | 2.97 | -0.70 | -0.91 | 0.90 | 0.00 |
| rand10 | 0-36 | 36.00 | 0.92 | 1.16 | -0.91 | 1.00 | 0.27 | 0.28 | 0.00 | 0.25 | 0.00 | 0.00 | 0.00 | 0.17 | 3.00 | 3.00 | -0.82 | -0.45 | 1.30 | 0.00 |
| rand10 | 24-36 | 36.00 | 1.19 | 1.26 | -0.50 | 0.59 | 0.11 | 0.15 | 0.00 | 0.00 | 0.17 | 0.50 | 0.03 | 0.67 | 2.97 | 3.00 | -0.50 | -0.46 | 1.90 | 0.00 |
| rand10_hourly | 0-12 | 36.00 | 0.56 | 0.72 | -0.90 | 0.97 | 0.45 | 0.52 | 0.08 | 0.36 | 0.00 | 0.61 | 0.11 | 1.00 | 2.08 | 2.83 | -0.64 | -0.86 | 0.92 | 0.00 |
| rand10_hourly | 0-36 | 36.00 | 0.96 | 1.21 | -0.99 | 1.08 | 0.31 | 0.32 | 0.00 | 0.17 | 0.00 | 0.00 | 0.00 | 0.28 | 3.00 | 3.00 | -0.79 | -0.50 | 1.23 | 0.00 |
| rand10_hourly | 24-36 | 36.00 | 1.30 | 1.36 | -0.60 | 0.69 | 0.15 | 0.22 | 0.00 | 0.00 | 0.17 | 0.56 | 0.03 | 0.89 | 2.92 | 3.00 | -0.44 | -0.50 | 1.87 | 0.00 |
| rows10 | 0-12 | 36.00 | 1.00 | 1.19 | -0.95 | 1.05 | 0.71 | 1.13 | 0.00 | 0.25 | 0.00 | 0.67 | 0.08 | 1.00 | 2.00 | 2.86 | -0.57 | -0.81 | 0.88 | 0.00 |
| rows10 | 0-36 | 36.00 | 0.99 | 1.24 | -1.23 | 1.32 | 0.53 | 0.70 | 0.08 | 0.25 | 0.00 | 0.08 | 0.00 | 0.97 | 2.25 | 3.00 | -0.71 | -0.51 | 1.06 | 0.00 |
| rows10 | 24-36 | 36.00 | 1.32 | 1.43 | -0.89 | 1.02 | 0.42 | 0.99 | 0.00 | 0.06 | 0.03 | 0.75 | 0.11 | 1.00 | 2.17 | 2.92 | -0.55 | -0.63 | 1.73 | 0.00 |

## Main grid by observation noise

| noise | n | bias logD | RMSE logD | bias logr | RMSE logr | bias logK | RMSE logK | cov90 naive D | cov90 robust D | cov90 naive r | cov90 robust r | cov90 naive K | cov90 robust K | informed rank (mean) | naive-information rank (mean) | corr(logD,logr) | corr(logc,logℓ) | cond φ / cond ψ (median) | multistart spread max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| high | 180.00 | 0.85 | 1.07 | -0.75 | 0.90 | 0.31 | 0.55 | 0.06 | 0.21 | 0.07 | 0.41 | 0.16 | 0.71 | 2.60 | 2.94 | -0.61 | -0.45 | 1.45 | 0.00 |
| low | 180.00 | 0.86 | 1.08 | -0.74 | 0.89 | 0.31 | 0.58 | 0.01 | 0.16 | 0.04 | 0.39 | 0.03 | 0.66 | 2.62 | 2.97 | -0.62 | -0.50 | 1.44 | 0.00 |
| medium | 180.00 | 0.86 | 1.08 | -0.75 | 0.89 | 0.31 | 0.57 | 0.02 | 0.17 | 0.04 | 0.40 | 0.05 | 0.69 | 2.62 | 2.96 | -0.62 | -0.49 | 1.45 | 0.00 |

## Main grid by true parameter set

| params | n | bias logD | RMSE logD | bias logr | RMSE logr | bias logK | RMSE logK | cov90 naive D | cov90 robust D | cov90 naive r | cov90 robust r | cov90 naive K | cov90 robust K | informed rank (mean) | naive-information rank (mean) | corr(logD,logr) | corr(logc,logℓ) | cond φ / cond ψ (median) | multistart spread max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| diffusive | 180.00 | 0.37 | 0.51 | -0.42 | 0.53 | 0.49 | 0.88 | 0.04 | 0.41 | 0.15 | 0.68 | 0.20 | 0.87 | 2.54 | 2.88 | -0.44 | -0.65 | 0.86 | 0.00 |
| fast | 180.00 | 1.53 | 1.61 | -1.16 | 1.25 | 0.18 | 0.22 | 0.00 | 0.00 | 0.00 | 0.02 | 0.01 | 0.54 | 2.67 | 3.00 | -0.76 | -0.34 | 1.66 | 0.00 |
| typical | 180.00 | 0.67 | 0.77 | -0.66 | 0.76 | 0.26 | 0.37 | 0.04 | 0.12 | 0.01 | 0.50 | 0.02 | 0.65 | 2.62 | 2.99 | -0.65 | -0.45 | 1.32 | 0.00 |

## Exact initial state (no state error), medium noise

| pattern | window | n | bias logD | RMSE logD | bias logr | RMSE logr | bias logK | RMSE logK | cov90 naive D | cov90 robust D | cov90 naive r | cov90 robust r | cov90 naive K | cov90 robust K | informed rank (mean) | naive-information rank (mean) | corr(logD,logr) | corr(logc,logℓ) | cond φ / cond ψ (median) | multistart spread max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0-12 | 4.00 | -0.00 | 0.01 | -0.00 | 0.01 | -0.00 | 0.00 | 1.00 | 1.00 | 0.75 | 0.75 | 0.75 | 0.50 | 3.00 | 3.00 | -0.38 | 0.08 | 1.79 | 0.00 |
| full | 0-36 | 4.00 | 0.01 | 0.01 | 0.00 | 0.00 | -0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.75 | 0.75 | 0.75 | 3.00 | 3.00 | -0.64 | 0.68 | 1.88 | 0.00 |
| full | 24-36 | 4.00 | 0.02 | 0.02 | -0.00 | 0.01 | -0.00 | 0.00 | 0.75 | 1.00 | 0.75 | 0.75 | 1.00 | 1.00 | 3.00 | 3.00 | -0.36 | 0.91 | 1.99 | 0.00 |
| rand10 | 0-12 | 4.00 | 0.03 | 0.04 | -0.01 | 0.03 | 0.00 | 0.01 | 0.75 | 0.75 | 1.00 | 1.00 | 0.75 | 0.75 | 3.00 | 3.00 | -0.56 | -0.00 | 1.73 | 0.00 |
| rand10 | 0-36 | 4.00 | 0.01 | 0.02 | 0.00 | 0.01 | -0.00 | 0.00 | 0.75 | 0.75 | 0.75 | 0.75 | 1.00 | 1.00 | 3.00 | 3.00 | -0.75 | 0.71 | 1.88 | 0.00 |
| rand10 | 24-36 | 4.00 | 0.00 | 0.03 | -0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 3.00 | 3.00 | -0.29 | 0.93 | 1.98 | 0.00 |

## Initial geometries, window 0–36, medium noise

| geometry | pattern | n | bias logD | RMSE logD | bias logr | RMSE logr | bias logK | RMSE logK | cov90 naive D | cov90 robust D | cov90 naive r | cov90 robust r | cov90 naive K | cov90 robust K | informed rank (mean) | naive-information rank (mean) | corr(logD,logr) | corr(logc,logℓ) | cond φ / cond ψ (median) | multistart spread max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real_experiment_1_frame0 | full | 4.00 | 0.27 | 0.28 | -0.29 | 0.29 | 0.06 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 3.00 | 3.00 | -0.94 | 0.47 | 1.83 | 0.00 |
| real_experiment_1_frame0 | rand10 | 4.00 | 0.72 | 0.72 | -0.84 | 0.84 | 0.27 | 0.27 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 3.00 | 3.00 | -0.87 | -0.39 | 1.30 | 0.00 |
| real_experiment_3_frame0 | full | 4.00 | 0.37 | 0.37 | -0.38 | 0.38 | 0.08 | 0.08 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 3.00 | 3.00 | -0.97 | 0.41 | 1.42 | 0.00 |
| real_experiment_3_frame0 | rand10 | 4.00 | 0.84 | 0.84 | -1.11 | 1.12 | 0.38 | 0.39 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.75 | 2.75 | 3.00 | -0.89 | -0.73 | 1.09 | 0.00 |
| synthetic_circular | full | 4.00 | 1.14 | 1.14 | -0.13 | 0.13 | 0.06 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 3.00 | 3.00 | -0.81 | 0.96 | 1.69 | 0.00 |
| synthetic_circular | rand10 | 4.00 | 2.12 | 2.12 | -0.46 | 0.46 | 0.27 | 0.27 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 3.00 | 3.00 | -0.85 | 0.84 | 1.18 | 0.00 |

## Deliberately unidentifiable K (8 % of K, 2 h)

| pattern | window | n | bias logD | RMSE logD | bias logr | RMSE logr | bias logK | RMSE logK | cov90 naive D | cov90 robust D | cov90 naive r | cov90 robust r | cov90 naive K | cov90 robust K | informed rank (mean) | naive-information rank (mean) | corr(logD,logr) | corr(logc,logℓ) | cond φ / cond ψ (median) | multistart spread max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0-6 | 4.00 | 2.81 | 2.81 | -0.00 | 0.09 | 3.51 | 3.51 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 2.00 | 2.00 | -0.35 | -0.21 | 0.50 | 0.00 |
| rand10 | 0-6 | 4.00 | 2.81 | 2.81 | -6.49 | 6.52 | -1.79 | 1.79 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | -0.11 | -1.00 | 0.65 | 0.00 |

## Misspecified truth: r(t) falls 0.45 → 0.15 h⁻¹

| pattern | window | n | bias logD | RMSE logD | bias logr | RMSE logr | bias logK | RMSE logK | cov90 naive D | cov90 robust D | cov90 naive r | cov90 robust r | cov90 naive K | cov90 robust K | informed rank (mean) | naive-information rank (mean) | corr(logD,logr) | corr(logc,logℓ) | cond φ / cond ψ (median) | multistart spread max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0-12 | 4.00 | 0.07 | 0.07 | -0.15 | 0.15 | 0.04 | 0.05 | 0.00 | 0.75 | 0.00 | 0.00 | 0.00 | 0.00 | 3.00 | 3.00 | -0.87 | -0.63 | 1.76 | 0.00 |
| full | 24-36 | 4.00 | 0.17 | 0.17 | -0.03 | 0.03 | 0.01 | 0.01 | 0.00 | 0.25 | 0.25 | 0.75 | 0.00 | 0.25 | 3.00 | 3.00 | 0.06 | 0.79 | 1.99 | 0.00 |
| full | 48-60 | 4.00 | 0.15 | 0.16 | 0.02 | 0.02 | 0.00 | 0.00 | 0.00 | 0.25 | 0.50 | 0.75 | 0.25 | 0.75 | 3.00 | 3.00 | 0.31 | 0.82 | 2.00 | 0.00 |
| rand10 | 0-12 | 4.00 | 0.52 | 0.52 | -0.81 | 0.82 | 0.37 | 0.38 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 2.75 | 3.00 | -0.78 | -0.87 | 0.90 | 0.00 |
| rand10 | 24-36 | 4.00 | 0.97 | 0.98 | -0.39 | 0.41 | 0.06 | 0.06 | 0.00 | 0.00 | 0.00 | 0.50 | 0.00 | 0.50 | 3.00 | 3.00 | -0.52 | -0.22 | 1.94 | 0.00 |
| rand10 | 48-60 | 4.00 | 1.05 | 1.05 | -0.15 | 0.20 | 0.03 | 0.03 | 0.00 | 0.00 | 0.25 | 1.00 | 0.00 | 0.50 | 3.00 | 3.00 | -0.21 | -0.16 | 1.97 | 0.00 |

## Gated posterior (robust information, prior SD 0.5) against the truth

| pattern | |post err| logD | |post err| logr | |post err| logK | cov90 post D | cov90 post r | cov90 post K |
|---|---|---|---|---|---|---|
| full | 0.34 | 0.22 | 0.03 | 0.31 | 0.32 | 0.34 |
| rand02 | 0.82 | 0.52 | 0.20 | 0.19 | 0.52 | 0.95 |
| rand10 | 0.75 | 0.50 | 0.15 | 0.26 | 0.47 | 0.86 |
| rand10_hourly | 0.77 | 0.51 | 0.15 | 0.26 | 0.52 | 0.97 |
| rows10 | 0.71 | 0.53 | 0.26 | 0.36 | 0.61 | 0.86 |

## Amendment A1 check: robust + initial-state uncertainty (medium noise)

| pattern | n | cov90 total D | cov90 total r | cov90 total K | sd_IC D | sd_IC r | sd_IC K | cov90 post D | cov90 post r | cov90 post K | |post err| D | |post err| r | |post err| K | rank_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 36 | 0.42 | 0.44 | 0.47 | 0.05 | 0.04 | 0.01 | 0.39 | 0.42 | 0.50 | 0.33 | 0.22 | 0.03 | 3.00 |
| rand02 | 36 | 0.11 | 0.50 | 0.89 | 0.12 | 0.25 | 0.46 | 0.25 | 0.56 | 0.97 | 0.78 | 0.53 | 0.19 | 2.39 |
| rand10 | 36 | 0.14 | 0.47 | 0.75 | 0.08 | 0.21 | 0.33 | 0.28 | 0.56 | 1.00 | 0.73 | 0.48 | 0.14 | 2.61 |
| rand10_hourly | 36 | 0.19 | 0.44 | 0.83 | 0.09 | 0.24 | 0.41 | 0.25 | 0.58 | 0.97 | 0.76 | 0.48 | 0.17 | 2.56 |
| rows10 | 36 | 0.31 | 0.72 | 1.00 | 0.28 | 0.41 | 1.05 | 0.42 | 0.69 | 1.00 | 0.64 | 0.50 | 0.20 | 1.58 |
