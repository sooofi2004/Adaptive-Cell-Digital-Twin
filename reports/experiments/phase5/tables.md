# Phase 5 tables

Withheld experiments ['2', '7']. 'primary': protocol-v2 primary RMSE (origins 6–48, chained 4 h blocks). 'direct_hN': RMSE of a single operator call N frames ahead, mean over origins. 'rollout_48': mean RMSE of a 48-step rollout of single-frame calls from frame 6 (solver and persistence: their own 1–48 frame forecasts from frame 6). Seed SD is over training seeds.

## Model groups (mean over seeds)

| model | seeds | primary | primary SD | direct_h0 | direct_h0 SD | direct_h1 | direct_h1 SD | direct_h12 | direct_h12 SD | rollout_48 | rollout_48 SD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PI-DeepONet | 3 | 784.1 | 38.7 | 509.2 | 10.9 | 509.1 | 10.8 | 527.0 | 4.8 | 764.6 | 67.8 |
| data-only DeepONet | 3 | 609.3 | 46.0 | 474.8 | 11.2 | 477.0 | 11.1 | 481.1 | 10.4 | 786.9 | 36.3 |
| residual PI-DeepONet | 3 | 587.6 | 11.3 | 0.0 | 0.0 | 143.2 | 0.2 | 380.6 | 1.5 | 526.3 | 9.7 |
| residual data-only | 1 | 526.9 | — | 0.0 | — | 142.9 | — | 368.9 | — | 497.0 | — |

## Reference forecasters

| model | primary | direct_h1 | direct_h12 | rollout_48 | rollout_48_last |
|---|---|---|---|---|---|
| Fisher–KPP solver (pooled prior) | 311.9 | 134.7 | 264.4 | 272.3 | 356.0 |
| persistence | 638.1 | 143.4 | 397.9 | 552.2 | 948.6 |

## Every run

| run | primary | direct_h0 | direct_h1 | direct_h12 | rollout_48 | rollout_48_last | input_noise_response |
|---|---|---|---|---|---|---|---|
| pi_s0 | 821.1 | 516.9 | 516.3 | 526.3 | 705.1 | 948.5 | 67.1 |
| pi_s1 | 787.2 | 514.1 | 514.3 | 532.0 | 750.4 | 994.9 | 51.5 |
| pi_s2 | 744.0 | 496.7 | 496.7 | 522.6 | 838.4 | 1116.3 | 45.0 |
| data_s0 | 556.5 | 487.4 | 489.3 | 492.0 | 745.2 | 1014.6 | 40.3 |
| data_s1 | 630.3 | 470.8 | 473.6 | 479.8 | 804.1 | 1101.7 | 52.7 |
| data_s2 | 641.0 | 466.1 | 468.0 | 471.4 | 811.4 | 1120.0 | 55.2 |
| res_pi_s0 | 584.6 | 0.0 | 143.2 | 379.8 | 520.8 | 886.9 | 118.8 |
| res_pi_s1 | 578.1 | 0.0 | 143.1 | 379.8 | 520.6 | 879.7 | 114.4 |
| res_pi_s2 | 600.1 | 0.0 | 143.5 | 382.4 | 537.5 | 922.1 | 115.1 |
| res_data_s0 | 526.9 | 0.0 | 142.9 | 368.9 | 497.0 | 789.7 | 117.9 |
| pi_val_s0 | 817.5 | 510.9 | 511.5 | 525.2 | 761.4 | 796.7 | 64.1 |
| pi_val_s0:final_step | 807.4 | 513.4 | 513.8 | 523.3 | 760.9 | 1045.5 | 64.9 |
| res_pi_val_s0 | 584.2 | 0.0 | 143.2 | 380.7 | 524.6 | 890.4 | 116.0 |
| res_pi_val_s0:final_step | 606.2 | 0.0 | 143.6 | 386.3 | 539.2 | 918.8 | 114.4 |

## Parameter sensitivity against the solver (4 h ahead; correlation and norm ratio of finite-difference sensitivity fields, mean over 2 experiments × 2 origins)

| run | sens corr D | sens corr r | sens corr K | sens norm ratio D | sens norm ratio r | sens norm ratio K |
|---|---|---|---|---|---|---|
| pi_s0 | -0.01 | -0.36 | 0.69 | 0.28 | 3.89 | 0.99 |
| pi_s1 | 0.01 | -0.37 | 0.79 | 0.33 | 3.56 | 0.92 |
| pi_s2 | 0.01 | -0.37 | 0.76 | 0.09 | 4.91 | 1.00 |
| data_s0 | -0.04 | -0.07 | -0.44 | 0.16 | 0.03 | 0.01 |
| data_s1 | -0.01 | 0.26 | -0.32 | 0.11 | 0.11 | 0.03 |
| data_s2 | -0.03 | 0.20 | -0.33 | 0.15 | 0.04 | 0.02 |
| res_pi_s0 | -0.02 | -0.39 | 0.78 | 0.56 | 1.29 | 1.35 |
| res_pi_s1 | -0.02 | -0.19 | 0.58 | 0.73 | 1.12 | 1.31 |
| res_pi_s2 | -0.03 | -0.33 | 0.69 | 0.48 | 1.08 | 1.21 |
| res_data_s0 | 0.03 | -0.38 | -0.14 | 0.21 | 0.09 | 0.04 |
| pi_val_s0 | -0.04 | -0.36 | 0.77 | 0.34 | 4.21 | 0.90 |
| pi_val_s0:final_step | -0.04 | -0.36 | 0.77 | 0.34 | 4.26 | 0.89 |
| res_pi_val_s0 | -0.00 | -0.29 | 0.76 | 0.78 | 1.11 | 1.34 |
| res_pi_val_s0:final_step | -0.01 | -0.33 | 0.77 | 0.60 | 1.29 | 1.27 |

## Training records

| record | residual | w_pde | seconds | final data loss | final PDE loss | |∇ data| median | |∇ PDE| median | PDE/data gradient ratio | best val step | val RMSE best | val RMSE final |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fold_2_7 | False | 1.0000 | 990.5499 | 0.0137 | 0.0041 | — | — | — | — | — | — |
| fold_2_7_data_s1 | False | 0.0000 | 1101.3318 | 0.0109 | 0.0159 | 0.1074 | 0.0000 | 0.0000 | — | — | — |
| fold_2_7_data_s2 | False | 0.0000 | 1068.7919 | 0.0118 | 0.0141 | 0.1873 | 0.0000 | 0.0000 | — | — | — |
| fold_2_7_nopde | False | 0.0000 | 756.7761 | 0.0118 | 0.0213 | — | — | — | — | — | — |
| fold_2_7_nopde_v2 | False | 0.0000 | 668.8844 | 0.0118 | 0.0213 | — | — | — | — | — | — |
| fold_2_7_pi_s1 | False | 1.0000 | 1035.6637 | 0.0129 | 0.0038 | 0.1652 | 0.2256 | 1.3869 | — | — | — |
| fold_2_7_pi_s2 | False | 1.0000 | 1157.4060 | 0.0133 | 0.0042 | 0.1716 | 0.1731 | 1.2724 | — | — | — |
| fold_2_7_pi_val6_s0 | False | 1.0000 | 1026.1168 | 0.0146 | 0.0035 | 0.1374 | 0.1576 | 1.1349 | 9999.0000 | 605.5793 | 605.6876 |
| fold_2_7_res_data_s0 | True | 0.0000 | 1073.1562 | 0.0047 | 0.0918 | 0.0066 | 0.0000 | 0.0000 | — | — | — |
| fold_2_7_res_pi_s0 | True | 1.0000 | 984.0251 | 0.0049 | 0.0501 | 0.0137 | 0.1212 | 7.6377 | — | — | — |
| fold_2_7_res_pi_s1 | True | 1.0000 | 1081.9860 | 0.0042 | 0.0637 | 0.0174 | 0.1073 | 4.6037 | — | — | — |
| fold_2_7_res_pi_s2 | True | 1.0000 | 1063.6829 | 0.0061 | 0.0541 | 0.0231 | 0.1309 | 5.6406 | — | — | — |
| fold_2_7_res_pi_val6_s0 | True | 1.0000 | 1035.5271 | 0.0057 | 0.0507 | 0.0177 | 0.0981 | 5.9935 | 6000.0000 | 379.7026 | 391.4564 |
| fold_2_7_v2 | False | 1.0000 | 707.6415 | 0.0137 | 0.0041 | — | — | — | — | — | — |
