# Does the selector outperform the strongest simple MV3 forecast?

**No consistent advantage was demonstrated.** The 15-spheroid comparison
favours the anchored group profile by 0.00057 R₀ on average. A separate
short field favours the selector. It comes from the same study. There is
still no estimate of performance on an independent study.

The forecast code was frozen at `04192f2`. These data had previously been
examined during development. The [additional checks](experiments/mv3_online/search/validation_plan.md)
were recorded in `78230b6` after the original results and field matching were
known, before scoring the short field. No predictor was refit to the test
outcomes. The original default and the original evaluation tables are unchanged.

## Primary comparison

Use one RMSE per spheroid over all 60 issues from hours 4, 8, 12 and 16.
Scale by each spheroid's initial radius R₀ before averaging across spheroids.
The comparator is the anchored mean profile, the lowest-error simple method
on the original same-condition evaluation. The previously reported 26.3%
reduction was relative to deceleration, a different comparison.

| Held-out spheroids | Selector | Profile | Profile minus selector |
|---|---:|---:|---:|
| Control (5) | 0.08367 | 0.10768 | +0.02401 |
| MMP inhibitor (5) | 0.06396 | 0.09142 | +0.02746 |
| TGF-β (5) | 0.49037 | 0.43718 | −0.05319 |
| All (15) | 0.21267 | 0.21210 | −0.00057 |

The full replay from the verified archive reproduced the previous LOSO and
LOCO tables for 900 forecasts each. The selector won on 7 of 15 spheroids.
Relative error was 0.27% higher. This is insufficient to establish either
superiority or equivalence.

| Original engineering criterion | Observed against the profile |
|---|---|
| At least 5% lower RMSE | 0.27% higher |
| Positive lower limit for paired gain | 95% bootstrap interval −0.03224 to +0.02547 R₀ |
| Win after omitting any spheroid | Win in 4 of 15 deletions |
| Win after omitting any forecast origin | Win in 2 of 4 deletions |
| At most 0.02 R₀ regression per arm | TGF-β regressed by 0.05319 |
| At most 0.02 R₀ regression at 1, 3, 6 and 12 hours ahead | Three hours regressed by 0.03484 |
| Coverage within 85–95% | 80.22% for nominal 90% bands |

Deletions remove scores and recompute RMSE, keeping the trained forecasts
fixed. Both bootstrap analyses use 10,000 resamples of paired whole-spheroid
scores, seed 42. A sensitivity check holding each arm at five spheroids
gave −0.02647 to +0.02054 R₀. Overlapping training folds and unknown batch
structure limit the interpretation of both intervals. Frames and repeated
target hours do not count as additional independent units.

The exploratory unseen-condition comparison favours the selector over the
profile (0.468 vs 0.620), but persistence (0.416) and damped area rate (0.388)
both have lower errors. Coverage is 71%. Holding out a condition reuses the
same source experiment.

[LOSO checks](experiments/mv3_online/search/loso_comparison.json) ·
[LOSO sensitivity](experiments/mv3_online/search/loso_sensitivity.csv) ·
[LOCO checks](experiments/mv3_online/search/loco_comparison.json) ·
[LOCO sensitivity](experiments/mv3_online/search/loco_sensitivity.csv)

## Additional field from the same release

The [4TU archive](https://doi.org/10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c)
from van der Net, Rahman et al. contains 40 TGF-β TIFFs in four ten-frame
sequences alongside the longer JPEG records. The short sequences were never
part of the fitted bank. We inspected field IDs and compared each frame with
all 390 training frames using grayscale thumbnail correlation. Three sequences
had matching field IDs and all ten images in each matched at r ≥ 0.99 despite
different filenames or compression. Treating them as new test data would
reuse training information.

The remaining S4 folder contained field s02, with maximum r = 0.867 and no
matching TGF-β field ID. Its first five frames passed the eligibility check.
The hourly spacing follows the release convention and consecutive frame indices.
The overlap screen is a provenance check and uses no forecast errors. Field
IDs and image similarity alone cannot prove specimen or batch independence.

For s02 only, train on the original cohort, select from the five same-condition
references, and score hours 5–9 from origin 4 and hour 9 from origin 8. The
six forecasts cover five unique target times in **one field**.

| Method | Short-field RMSE in R₀ |
|---|---:|
| Selector | 0.17215 |
| Persistence | 0.17795 |
| Deceleration | 0.17795 |
| Anchored profile | 0.21635 |

The selector reduced error by 20.43% against the profile on this field.
The hour-9 radius was 124.61 px. At hour 4 the selector predicted 158.55 px
for hour 9. After observing through hour 8 it revised the forecast to 130.39 px.
No inference across spheroids is possible here. No later frames were imputed.
This short-window result is excluded from all primary scores and intervals.

[Overlap audit](experiments/mv3_online/search/short_fields.csv) ·
[All six forecasts](experiments/mv3_online/search/short_scores.csv)

## Search for an independent study

A public data search covered DataCite, BioStudies, the BioImage Archive,
Zenodo, Figshare supplements and Europe PMC. Queries combined MV3, spheroid,
melanoma, invasion and collagen. No second accessible study with compatible
hourly image sequences through hour 25 and identifiable specimens was found.
The follow-up search used [Cellosaurus](https://www.cellosaurus.org/CVCL_W280)
aliases MV-3, MV 3 and CVCL_W280, checked article supplements and screened
additional records through OpenAlex and the archive file lists. A DOI
version or a re-encoded image from the same experiment cannot establish
independence. This search cannot rule out unpublished or unindexed data.

| Candidate | Reason it could not provide this evaluation |
|---|---|
| [4TU release](https://doi.org/10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c) | Same source. The additional matrix folders in the downloaded archive lack matching raw sequences. |
| [Beunk et al.](https://doi.org/10.1242/jcs.260207) | Collagen interface experiment. The paper directs readers to request data from the corresponding author. |
| [Platelet vesicle study](https://europepmc.org/articles/PMC11658145) | Invasion images were taken every 24 hours in a different matrix. |
| [Macrophage vesicle study](https://doi.org/10.1186/s12964-025-02571-8) | Daily spheroid measurements. The public accession concerns RNA sequencing. |
| [Adaptive therapy study](https://doi.org/10.1007/s44164-022-00040-x) | The data statement provides RNA sequencing and analysis macros. No matching hourly image series was identified. |
| [BioImage Archive S-BIAD1637](https://doi.org/10.6019/S-BIAD1637) | FaDu bright-field images with H1 outlines. Used for the [external mask audit](EXTERNAL_MASKS.md) only. |
| [S-BIAD2312](https://doi.org/10.6019/S-BIAD2312) | FaDu and SAS treatment-response images. Different cell lines. |
| [S-BIAD2331](https://doi.org/10.6019/S-BIAD2331) | Time-resolved breast cancer spheroids imaged by confocal microscopy. |
| [Zenodo 15045224](https://doi.org/10.5281/zenodo.15045224) | 4T1 breast cancer cells and SV80 fibroblasts. |

### Requesting additional data

The [Beunk study](https://europepmc.org/articles/PMC10753497) used a
collagen interface that differs from the reference matrix. Its data
availability statement permits requests. The availability of compatible
hourly data is unknown. A concise inquiry for the corresponding author is

> Could you share a repository link or access conditions for any existing
> raw bright-field time series of individual MV3 spheroids, including any
> conventional collagen controls? We are evaluating a frozen forecasting
> model and need identifiable specimens with hourly observations from hour
> 0 through 25. Acquisition times, pixel scale, specimen and batch IDs,
> condition labels, matrix metadata and permitted uses would help us check
> comparability. We would also welcome pointers to independent public
> datasets if your study only has endpoint images.

## Reproduce

After [preparing the archive and measurements](../docs/MV3_ONLINE.md), run

```bash
python scripts/evaluate_mv3_search.py
python scripts/check_mv3_short_fields.py
pytest -q tests/test_mv3_validation.py
```

See the [independent image input instructions](../docs/MV3_ONLINE.md#scoring-an-independent-cohort).
The loader rejected a renamed training series. In a separate software test
with control/S2 removed from the reference bank, reloading its 26 raw frames
reproduced all 60 LOSO rows. This checks the software only.
