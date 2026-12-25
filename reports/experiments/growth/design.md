# Evaluation plan · projected spheroid growth

Recorded before computing errors for the new model. MV3 historical metrics are
known. We inspected raw example images (SAS 02B and FaDu 07B), plate metadata,
and whole-field radiomic features to choose a measurement. These are exploratory
retrospective tests. No confirmatory registration or new independent laboratory.

**Primary question.** Do previous images of the same spheroid improve on a
historical growth trajectory for a new well of the same line? Use the 60 wells
of plate 21 with zero recorded dose and zero heating time in S-BIAD2312
Long_Range.csv, days 0, 3, 5, 7, 10, 12, 14 and 17. Use the radius of a circle
with the area of the largest filled dark region at a fixed relative threshold
0.40, robust background and minimum after smoothing. Repeat at 0.35 and 0.45.
Keep every available well. Audit borders, geometry, threshold sensitivity and
duplicate frames. Do not select by future outcomes, shape or error. If data are
missing, document what could be obtained and how the analysis changed.

**Fixed comparison.** Fit a Gaussian trajectory over radii in pixels (equivalently,
initial size and successive interval velocities) to *other* wells of the same
line. Use 90% sample covariance as the shared signal, 10% diagonal plus 1 px²
as independent noise. Condition sequentially, with no tuning on held-out wells.
Hold out a whole plate column (six wells), one column at a time per line. Complete
reference trajectories represent an existing archive. This is not a forecast made
before comparable reference trajectories were available. Primary metric is mean
well RMSE in px at day 7 over days 10,12,14,17. Primary comparator is the
last observed radius plus mean training increment. Include unconditioned mean,
day-zero-only conditioning, last value, linear trend, a proportional profile
and a Gompertz fit to the prefix. Also check origins 5,10,12, group and horizon
results, errors of average radial change, paired column uncertainty, empirical
90% prediction intervals using only training columns, and transfer between lines.
Do not declare a win if the simpler methods are competitive. No independent
measurement of proliferation or true outline is available.

**MV3 continuity check.** Repeat the fixed Gaussian rule separately on the old
connected-core endpoint, keeping the prefix inclusion, 4/8/12/16 h origins,
through-hour-25 targets and within-condition leave-one-spheroid-out scheme of
3d1644f. Report mean within-spheroid RMSE / initial radius alongside historical
comparators, with separate arms. Do not pool scales, subjects or priors across
studies or change the default. Overlapping targets are correlated. Rate errors
compare observed boundary displacements, not individual cell migration.
