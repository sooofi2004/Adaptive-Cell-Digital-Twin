# Additional checks on the frozen MV3 selector

Use revision 04192f2 and the existing [promotion rule](../../mv3_online/protocol.md).
The original LOSO and LOCO results are known. Compare the selector with the
anchored profile, the strongest simple comparator on LOSO. Recompute the paired
spheroid differences, repeat after omitting each spheroid from the scores and
after removing each origin, and check arms, leads 1/3/6/12 and coverage. Report
the original paired bootstrap plus a blocked-by-condition bootstrap as a
sensitivity check. These diagnostics do not establish external superiority.

## Additional short series

The archive has four ten-frame TIFF sequences in MV3_TGFbeta alongside
the JPEG training sequences. A preliminary check of filenames and downsampled
pixel correlations found three overlapping fields and a fourth field s02
without a matching field ID. No forecast errors or segmentation outcomes for
this additional field have been inspected at this point. Use only a distinct
field with no highly correlated frame (Pearson r >= 0.99 on 64 by 64 grayscale
thumbnails against any training frame), and apply the original eligibility at
hours 0–4. Do not select by later QC. Use the same hourly convention as the
4TU series. For any eligible unique field, issue at hours 4 and 8 only for
observed targets through hour 9, then settle on arrival. No padding or
extrapolated truth. Use all 15 original spheroids as the fit cohort and the
five original TGF-β spheroids for selection. Report per-field results separately
without confidence claims. The source experiment, short window and image
format differ from the requirements for independent validation. No pooling
with the 15-spheroid benchmark or change to the default.
