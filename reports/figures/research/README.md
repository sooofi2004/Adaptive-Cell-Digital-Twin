# Research figures

Written by `python scripts/generate_research_figures.py`; do not edit by hand.

## Figure 1: `fig1_mv3_forecasts`

![Figure 1](fig1_mv3_forecasts.png)

Default MV3 forecasts at the four registered origins. One spheroid per condition, chosen by rule: the median forecast error of its condition (Control S5, RMSE 0.088 R0; MMP inhibitor S5, RMSE 0.056 R0; TGF-β S2, RMSE 0.812 R0). The forecast is the mean decelerating-front law of the other same-condition spheroids, anchored at the last available radius; it has no calibrated interval, so none is drawn. Open circles were never available to the forecast. The front parameters come from complete series of the training spheroids only. Radius is the equivalent radius of the connected textured core in pixels (no µm calibration). In the TGF-β spheroid the forecast coincides with persistence and misses the later loss of the core. Forecasts recomputed from the radius table; largest difference from the registered errors 1.4e-04 R0.

Regenerate: `python scripts/generate_research_figures.py --only fig1`. Inputs: `reports/experiments/spheroid_radius_px.csv`, `reports/experiments/phase12/real_evaluation_rows.csv`.

## Figure 1 supplement: `fig1s_mv3_all_spheroids`

![Figure 1 supplement](fig1s_mv3_all_spheroids.png)

Forecasts from 8 h for all 15 usable spheroids (5 per condition); y-axes differ. Same forecast rule and symbols as Figure 1. In all five TGF-β spheroids the forecast is nearly flat: the training spheroids lose their core, so their fitted front speed is close to zero.

Regenerate: `python scripts/generate_research_figures.py --only fig1s`. Inputs: `reports/experiments/spheroid_radius_px.csv`, `reports/experiments/phase12/real_evaluation_rows.csv`.

## Figure 2: `fig2_forecast_comparison`

![Figure 2](fig2_forecast_comparison.png)

Registered Phase 12 forecasts, n = 15 spheroids (5 per condition); the spheroid is the unit. a, RMSE per spheroid and horizon, averaged over spheroids; bands are 95 % percentile bootstrap intervals over spheroids, shown for two methods. All four origins contribute up to 9 h; right of the grey line fewer origins remain (only the 4 h origin beyond 17 h), so the curve mixes horizon and origin. b, RMSE over all origins and horizons. Paired reduction of the default against persistence: 0.128 R0 (95 % interval 0.074 to 0.181); by condition 0.215 (control), 0.168 (MMP inhibitor) and -0.000 (TGF-β). Against the square-root front: 0.012 R0 (0.005 to 0.019). Intervals ignore multiple comparisons and any shared batch, whose identity is unknown.

Regenerate: `python scripts/generate_research_figures.py --only fig2`. Inputs: `reports/experiments/phase12/real_evaluation_rows.csv`.

## Figure 3: `fig3_parameter_trajectories`

![Figure 3](fig3_parameter_trajectories.png)

Decelerating-front parameters refitted on every growing prefix with the optional adaptive twin's estimator (y-axes differ; the default forecast engine does not update its parameters). a, b, same three spheroids as Figure 1. Intervals are local Gaussian approximations in log space under an assumed measurement SD of 2 % of R0, because the committed radius table has none; they are not calibrated. Identification is the estimator's data-only criterion; unidentified values are set mainly by the prior. c, all 15 usable spheroids: at 25 h 11 have an identified speed and 11 an identified deceleration time. For a shrinking core this law cannot fit, and its parameters have no biological reading.

Regenerate: `python scripts/generate_research_figures.py --only fig3`. Inputs: `reports/experiments/spheroid_radius_px.csv`, `reports/experiments/phase12/real_evaluation_rows.csv`.

## Figure 4: `fig4_phenotype_trajectories`

Not generated: needs scripts/evaluate_spatial_phenotypes.py output from the raw MV3 images.

## Figure 5: `fig5_phenotype_summary`

Not generated: needs scripts/evaluate_spatial_phenotypes.py output from the raw MV3 images.

## Figure 6: `fig6_oxygen_radii`

![Figure 6](fig6_oxygen_radii.png)

Zone radii of melanoma spheroids by oxygen scenario; n = 511 spheroid measurements (WM164 168, WM793b 219, WM983b 124; 1 to 15 per condition and day). Small symbols are spheroids, large symbols medians. Different spheroids are measured on different days (cross-sectional): lines join medians and are not trajectories. Scenarios share their early measurements. The workbooks list one experiment ID per cell line, so there is no replication at the experiment level and no test is made. Published processed measurements of Murphy et al., doi:10.1371/journal.pcbi.1010833, kept separate from the MV3 data.

Regenerate: `python scripts/generate_research_figures.py --only fig6`. Inputs: `data/external/oxygen_adaptation/raw/ExpOA_WM164.xlsx`, `data/external/oxygen_adaptation/raw/ExpOA_WM793b.xlsx`, `data/external/oxygen_adaptation/raw/ExpOA_WM983b.xlsx`.

## Figure 6 supplement: `fig6s_oxygen_fractions`

![Figure 6 supplement](fig6s_oxygen_fractions.png)

Mean 2-D cross-sectional area fractions derived from the radii of Figure 6 ((r/R)² differences; they sum to one); n = 511 spheroid measurements (WM164 168, WM793b 219, WM983b 124; 1 to 15 per condition and day). Geometric proxies, not cell fractions, viability or volume fractions. 'Outer rim' is the zone outside the growth-inhibited boundary. Different spheroids are measured on different days (cross-sectional): lines join medians and are not trajectories. Scenarios share their early measurements. The workbooks list one experiment ID per cell line, so there is no replication at the experiment level and no test is made. Published processed measurements of Murphy et al., doi:10.1371/journal.pcbi.1010833, kept separate from the MV3 data.

Regenerate: `python scripts/generate_research_figures.py --only fig6s`. Inputs: `data/external/oxygen_adaptation/raw/ExpOA_WM164.xlsx`, `data/external/oxygen_adaptation/raw/ExpOA_WM793b.xlsx`, `data/external/oxygen_adaptation/raw/ExpOA_WM983b.xlsx`.

## Figure 7: `fig7_track_a_operator`

![Figure 7](fig7_track_a_operator.png)

Track A (MDCK monolayer expansion, not cancer) from stored results; nothing was retrained. a, one line per held-out experiment (n = 8), blue bars are means (persistence 660, Fisher–KPP 326, corrected 310). b, points are three training seeds, each averaged over the only two held-out experiments; black bars are seed means (784, 609, 588); lines are the solver (312) and persistence (638) on the same two experiments. No learned operator reaches the solver it emulates, and with two test experiments no comparison in b can be called significant. Primary RMSE of protocol v2 (origins 6 to 48 frames).

Regenerate: `python scripts/generate_research_figures.py --only fig7`. Inputs: `reports/experiments/phase2/loo/per_fold_rmse.csv`, `reports/experiments/phase2/operator/per_fold_rmse.csv`, `reports/experiments/phase5/runs.csv`.
