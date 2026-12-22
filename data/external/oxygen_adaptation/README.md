# Published oxygen-zone melanoma spheroid measurements

This small reference dataset contains three processed Excel tables from the
supplementary data repository associated with:

Murphy et al., **Growth and adaptation mechanisms of tumour spheroids with
time-dependent oxygen availability**, *PLOS Computational Biology* (2023),
DOI: [10.1371/journal.pcbi.1010833](https://doi.org/10.1371/journal.pcbi.1010833).

The published article is distributed under CC BY 4.0. The source workbooks were
retrieved from the authors' public repository at the pinned upstream commit. The
upstream repository does not include a separate LICENSE file at that revision;
the article licence should not be assumed to independently settle every reuse
question for the workbook files. Confirm dataset reuse/redistribution terms with
the authors before incorporating these files into a separate public release.
The pinned commit is
`4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4`:

- [ExpOA_WM164.xlsx](https://github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation/blob/4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4/1Data/ExpOA_WM164.xlsx)
- [ExpOA_WM793b.xlsx](https://github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation/blob/4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4/1Data/ExpOA_WM793b.xlsx)
- [ExpOA_WM983b.xlsx](https://github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation/blob/4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4/1Data/ExpOA_WM983b.xlsx)

Condition-code mapping is transcribed from the matching upstream MATLAB analysis
scripts for [WM164](https://github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation/blob/4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4/2Code/1FirstAnalysisExperimentalData/WM164_01_loaddata_savematfiles_plots.m),
[WM793b](https://github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation/blob/4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4/2Code/1FirstAnalysisExperimentalData/WM793b_01_loaddata_savematfiles_plots.m),
and [WM983b](https://github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation/blob/4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4/2Code/1FirstAnalysisExperimentalData/WM983b_01_loaddata_savematfiles_plots.m).

These are processed radial measurements, not raw microscopy stacks. The
import pipeline preserves the source radii and derives cross-sectional 2-D
annular area ratios: necrotic core, growth-inhibited layer, and proliferative
rim. The pimonidazole-labelled band is derived only in workbook rows where both
PIM radii are supplied.

Some source workbooks/rows may omit the PIM inner radius. Such measurements are
marked unavailable and remain missing; the importer never infers or imputes the
missing boundary.

The ratios are geometrical area proxies only. They are not percentages of cells,
not direct viability measurements, and not 3-D volume fractions. Pimonidazole
measurements keep their assay-specific name; they are not silently relabelled
as an oxygen concentration or a calibrated hypoxic fraction.

Do not pool this cohort with the current MV3 bright-field cohort as though they
were the same experiment. The import summary is descriptive; source experiment,
replicate and filename metadata are preserved, and no longitudinal trajectory
is assumed until spheroid identity across days is explicitly audited.

## Import

From the repository root:

```bash
python scripts/import_oxygen_adaptation_data.py
```

This writes `data/processed/oxygen_adaptation_measurements.csv` and
`reports/experiments/phase16/oxygen_adaptation_import_summary.json`.
