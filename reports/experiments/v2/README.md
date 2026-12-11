# Protocol v2 results (Track A)

Results in this folder use the corrected protocol introduced in
`reports/PHASE1_PROTOCOL_V2.md`. Files one level up are historical (pre-v2)
and are kept unchanged.

| File | Script | What changed from the historical file |
|---|---|---|
| `twin_fd_loo.json` | `run_digital_twin.py --out reports/experiments/v2/twin_fd_loo.json` | 29.2 µm grid (was 29.396 µm) |
| `twin_operator_loo.json` | `run_digital_twin.py --forecaster operator --checkpoint checkpoints/operator_fold_2_7_v2.pkl --out …` | both operator test experiments withheld from POD and noise level; operator retrained on the corrected grid |
| `twin_operator_loo_v1checkpoint.json` | as above with `--checkpoint checkpoints/operator_fold_2_7.pkl` | attribution run: historical operator under the v2 exclusion |
| `discrepancy_nested.json` | `evaluate_discrepancy.py` | nested inner selection of strategy and penalty; cross-fitted residuals |
| `conformal_twin.json` | `conformal_calibration.py` | experiment-level scores and quantiles; all scored pixels instead of a sample |
| `*_summary.csv`, `twin_per_fold.csv` | `summarize_protocol_v2.py` | tables comparing historical and v2 results |

The retrained operator's training record and evaluation are
`../operator_training_fold_2_7_v2.json` and `../operator_eval_fold_2_7_v2.json`
(the training and evaluation scripts write next to the historical files, with a
`_v2` tag).

Primary metric: for each held-out experiment, the mean over forecast origins
(frames 6, 12, 24, 36, 48) of the mean RMSE over the remaining horizons; folds
weighted equally.
