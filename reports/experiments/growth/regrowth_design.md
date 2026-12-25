# Secondary question · early signals of recorded spheroid regrowth

Exploratory extension specified after seeing the growth study, the published
abstract and aggregate label counts, before fitting the following models.
The endpoint is a recorded DaysofRelapse in the archive. It is not a patient
outcome. Use the fixed S-BIAD2312 Short_Range.csv. Exclude all of plate 21 to
separate the size experiment, 73 missing labels and two diagnosis-zero rows
without an event date. Require event dates of at least day 7. Train only on
20190315, evaluate only on 20190617. No balancing, threshold optimization,
pooling of test distributions or use of day 7 image features.

Use separate ridge-logistic regressions by line. Compare training prevalence,
a protocol-only model (dose, thermal category and interactions), and this model
updated with first-order intensity, variance, skewness, entropy and GLCM contrast
and correlation at day 0, plus changes from day 0 on days 3 and 5 as available.
Use training-only scaling, L2 strength one, fixed before scoring. Report day 5
Brier loss against protocol alone, paired plate bootstrap, ROC AUC, observed
versus predicted rates, and mean within-arm AUC among mixed-outcome arms.
If treatment groups account for the discrimination, say so. No inference on
causation, choice of therapy, clinical recurrence or a particular patient's risk.
