# MV3 online replay protocol

Frozen before evaluating new candidates. Match Phase 13 on the full hourly 4TU
series. Audit the archive and freeze eligibility from frames 0–4 only. Never
filter by later outcomes. Report any difference from the historical cohort.
Outer LOSO, same-condition training, origins 4/8/12/16 h, every integer horizon
to 25 h. Primary endpoint is the average across spheroids of each spheroid's
RMSE over all its forecasts, divided by its own initial connected radius.
Secondary analyses include leave-one-condition-out transfer with pooled training,
morphology, a frozen-parameter ablation and empirical 90% interval calibration.
No tuning on test outcomes. Fit normalizers from frame zero or training only.

The image event is the first of two consecutive hourly connected areas below
25% of initial area (Phase 16 denominator warning scale). Evaluate *incident*
events after hour 8 through hour 25 from that single origin once per spheroid.
Compare predicted and measured crossing times only for true positives.

Require at least 5% lower primary error than every strong comparator, a positive
lower 95% paired spheroid bootstrap bound against the best, a win after dropping
any one spheroid or origin, no increase above 0.02 R0 in any arm or at 1/3/6/12 h,
and empirical coverage of 85–95% with leakage tests passing. These are exploratory
engineering margins to reject small or unstable gains on 15 units, not clinical
thresholds. No automatic promotion. Keep the existing default pending replication.
