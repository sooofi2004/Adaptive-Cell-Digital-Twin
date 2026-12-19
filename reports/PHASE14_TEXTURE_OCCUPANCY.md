# Phase 14 — Image-texture occupancy phenotype

## Purpose

This phase adds a second forecasted image phenotype beside the existing invasion-front radius. It is intended to quantify how much of the valid bright-field field of view is classified as cell-like texture, and how that image-derived quantity changes over time.

It is deliberately named **texture occupancy**, not cell density. Bright-field texture alone does not identify cell count, cells per area, cells per volume, or a calibrated 3-D volume fraction.

## Observable

For frame (t), let (Omega) be the image interior after excluding the fixed 10-pixel border. For each registered threshold multiplier (k_j in {2.5, 3.0, 3.5}), let (M_{t,j}(x,y)) be the output of the existing local-texture classifier. The reported fraction is

[
p_t = rac{1}{J}sum_{j=1}^{J}
rac{1}{|Omega|}sum_{(x,y)inOmega} M_{t,j}(x,y).
]

The standard deviation across the (J) thresholds is reported separately as **threshold sensitivity**. It is not a sampling standard error, confidence interval, or calibrated measurement uncertainty.

This observable inherits the limits of the current bright-field texture classifier: illumination shifts, focus, debris, out-of-plane structures, and threshold choice may change the fraction without a proportional change in cell number.

## Forecast families

All predictions are bounded in ([0,1]).

1. **Persistence:** hold the last revealed texture-occupancy fraction constant.
2. **Logit-linear:** fit a linear trend to the logit-transformed revealed target prefix only.
3. **Functional delta:** transfer the mean same-condition training-spheroid change in logit occupancy from the target's current time to each future time, then anchor that change at the latest revealed target value.

The deployed app displays all three candidate paths and the method selected by inner leave-one-spheroid-out validation. The min/max across those candidates is a model-scenario envelope only; it is not a probabilistic prediction interval.

## Evaluation protocol

The evaluation script uses:

- the checksum-verified MV3 / collagen 2.4 mg/mL raw-image stratum;
- the existing series-level image-QC eligibility gate;
- outer leave-one-spheroid-out evaluation within each experimental condition;
- inner leave-one-spheroid-out selection among the three forecast families using outer-training spheroids only;
- chronological forecast origins from the frozen Phase 13 protocol;
- target future values exclusively for scoring, never for fitting or selection.

The output JSON contains method-level and condition-level RMSE summaries, per-spheroid records, model-selection counts, and the raw-series QC audit. The metrics are descriptive for this small cohort; they do not establish prospective generalization or justify promotion of the texture proxy to a physical density estimate.

## Front speed output

The app also reports the **interval-average apparent radial-front speed** implied by the predicted normalized core-radius trajectories:

[
ar v_{i} =
R_0,rac{hatho(t_{i+1})-hatho(t_i)}{t_{i+1}-t_i}.
]

The corresponding normalized rate omits (R_0) and has units h(^{-1}). The pixel rate has units px/h. This is the speed of the image-derived invasion boundary, not the migration speed of individual cells. A physical length/time unit requires a validated pixel-size calibration.

## Interpretation and limitations

- Texture occupancy is a second image phenotype, not a jointly coupled mechanistic density state.
- It must not be interpreted as cells/mm², cells/mm³, cell number, or physical tissue volume fraction.
- No validated nuclei/cell segmentation or cell-count ground truth is currently supplied by this dataset.
- No verified pixel-size calibration or experiment-batch metadata is available.
- Threshold sensitivity is a robustness diagnostic only.
- Any scenario envelope is descriptive and uncalibrated.
- This remains an in-vitro research tool, not a clinical predictor.

The model is not promoted automatically based on a point estimate. A small retrospective cohort cannot support claims of reliable physical density reconstruction or prospective forecasting.
