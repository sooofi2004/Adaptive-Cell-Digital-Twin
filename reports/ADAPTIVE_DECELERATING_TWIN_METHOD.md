# Adaptive decelerating-front Twin — method note

## Purpose and scope

This module provides a sequential, parameter-estimating front model for the Track B MV3 spheroid dataset. It uses the decelerating front law because this was the strongest previously validated Track B forecasting baseline. The candidate tests whether a held-out spheroid's revealed observations can improve its parameter estimates and forecasts beyond a same-condition population prior.

The observable is the image-derived connected-core radius in pixels. The model does not estimate cell density, biochemical concentrations, or physical velocities. The source images do not have a verified physical pixel calibration.

## Kinetic model

For a spheroid with initial core radius (R_0), the model is

[
R(t)=R_0+c	auleft(1-e^{-t/	au}ight),
qquad c>0,quad 	au>0.
]

In normalized coordinates,

[
ho(t)=rac{R(t)}{R_0}
=1+v_0	auleft(1-e^{-t/	au}ight),
qquad v_0=rac{c}{R_0}.
]

The estimated parameters are:

- (v_0): effective initial normalized expansion rate, in (h^{-1});
- (	au): effective deceleration time, in hours;
- (c=R_0v_0): derived image-space front rate, in px/h, not a physical velocity.

The asymptotic normalized expansion is (v_0	au). The threshold time (t_{10}), when (ho(t)=1.10), is derived:

[
t_{10}=-	aulogleft(1-rac{0.10}{v_0	au}ight)
]

only when (v_0	au>0.10). Otherwise the threshold is not reached by this model. A value beyond the observed horizon is marked right-censored.

## Population prior and individual update

For each outer held-out spheroid, the population prior is built from quality-controlled spheroids of the same experimental condition only. The held-out spheroid never contributes to its own prior.

The training spheroids are fit with the existing decelerating front estimator. Their two-dimensional log-parameter vectors are used to estimate a population mean and covariance. Because there are few independent spheroids per condition, the empirical covariance is shrunk toward its diagonal and parameter-variance floors are applied. The prior is not pooled across cell lines or matrix types.

At an observation origin (k), the twin refits the target's parameters using only frames (0,ldots,k) and the training-only population prior. This is a MAP/Laplace approximation, not an unrestricted claim of exact Bayesian inference. Re-running the fit after each newly revealed frame is equivalent to conditioning the same fixed prior on the accumulated revealed observations.

## Measurement model for normalized radii

The normalized observations share the measured initial radius:

[
y_i=rac{R_i}{R_0}.
]

Consequently, their errors are not independent even when the unnormalized frame measurements are independent. A first-order propagation approximation is used:

[
Sigma_y approx
operatorname{diag}left(rac{sigma_i^2}{R_0^2}ight)
+
rac{sigma_0^2}{R_0^2},yy^	op
+
sigma_{min}^2 I.
]

The second term represents the common uncertain denominator. The likelihood is whitened using a Cholesky factor of this covariance. The small final diagonal term is a declared residual/noise floor for numerical stability and unmodelled variation; it is not additional biological replication.

This approximation does not model every possible correlation in segmentation errors. In particular, temporally correlated image-processing errors and model discrepancy remain possible.

## Identifiability

The data-only Jacobian is evaluated separately from the prior residuals. Singular values, data-only rank, condition number, and approximate data-only parameter standard deviations are used to determine whether each parameter is supported by the observations.

Statuses mean:

- `DATA_IDENTIFIED`: the data-only information meets the registered rank and uncertainty checks;
- `PRIOR_SUPPORTED`: the data contribute information, but the prior materially regularizes the estimate;
- `UNIDENTIFIABLE`: data information is too weak or rank-deficient to justify an individual estimate.

A narrow posterior produced by a strong prior is not labelled data-identifiable.

## Sequential replay and forecasts

The replay stream reveals observations chronologically. At each registered origin the model estimates its current parameter posterior and predicts future normalized core radius, anchored at the latest observed radius. Future radii are not read during estimation.

Forecast intervals currently reflect local parameter-posterior uncertainty only. They are not calibrated predictive intervals: they do not contain a validated process-discrepancy component or an independent finite-sample calibration guarantee.

## Nested training-only selection of adaptive updates

The raw sequential fit initially overreacted to early target observations and
underperformed the population decelerating baseline. To control this, the final
evaluation selects two small hyperparameters inside each outer training fold:

- prior temperature: scales the population-prior covariance; values below one
  strengthen the training prior and reduce the movement caused by noisy target
  prefixes;
- adaptive forecast weight: blends the sequential posterior forecast with the
  same-condition population decelerating forecast.

For each outer held-out spheroid, every remaining training spheroid is used in
turn as an inner validation spheroid. Its own condition prior is fit using the
other inner-training spheroids only. The twin replays only the registered
chronologically revealed frames, and the inner validation forecast is scored
against its later frames. The mean spheroid-level inner RMSE chooses the prior
temperature and adaptive weight. The outer target is not passed to this
selection procedure.

The selected blend is

[
\hat\rho_{\mathrm{blend}}(t)
=\alpha\hat\rho_{\mathrm{sequential}}(t)
+(1-\alpha)\hat\rho_{\mathrm{population}}(t),
]

where \(\alpha\in[0,1]\) is selected in inner training-only validation.
If \(\alpha=0\), the population baseline is retained for forecasting while
the sequential parameter posterior remains available as a state/parameter
estimate. This is an intentional safeguard, not a failure of the digital-twin
state estimator.

## Validation

The matched raw-image benchmark is:

`python scripts/evaluate_adaptive_front.py --mode all --config configs/phase13_final_twin.yaml --out-dir reports/experiments/phase13`

It uses leave-one-spheroid-out outer validation, same-condition training priors, the same registered origins, and the same forecast horizons for the new model and the existing persistence/constant/diffusive/decelerating baselines.

Synthetic recovery uses independent training spheroids and a separate target spheroid with known generating parameters. The output reports parameter error, local-interval coverage, identifiability rates, and forecast RMSE.

Promotion is deliberately conservative: the candidate must improve the strongest baseline in spheroid-mean RMSE and have a paired spheroid-bootstrap 95% interval for the candidate-minus-baseline RMSE difference wholly below zero. Otherwise the better baseline remains the default forecaster.

## Limitations

- Current real-data sample size is small (15 usable spheroids overall, five per condition).
- Population covariance estimates within a condition are therefore noisy.
- A single decelerating front law cannot represent all biological transitions, especially disintegration.
- Parameter intervals are local approximations, not calibrated posterior or predictive guarantees.
- Edge-censored extent information is not used as a quantitative likelihood contribution in this core-front candidate.
- Parameter interpretation remains phenomenological and image-scale dependent.
