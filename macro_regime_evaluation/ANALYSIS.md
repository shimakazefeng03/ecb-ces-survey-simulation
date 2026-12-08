# Completed findings and remaining validation

## Matched survey experiments

On the historical common 2,940-row evaluation sample, the best accuracy among eight configurations was **63.74%** for persona + raw macro + up to three previous answers, using updated fixed indicator-specific lags without regime text. History was more informative than the tested regime descriptions. These are revised-snapshot retrospective comparisons.

The original probability-only prompt reached **76.11%** on a small 180-person pilot evaluation. A separate 1,440-person validation gave **60.00%** for the original prompt and **59.51%** with reasons (paired p=0.483). Reasons improved Brier (0.57344 to 0.56318), but did not improve accuracy or country-month distribution scores. These different cohorts must not be used to claim a 76% full-sample accuracy.

On the expanded 720-person seven-arm regime experiment, raw control achieved **60.56%** accuracy, current label **61.11%**, and twelve-month forecast **60.97%**. The primary twelve-month contrast adds only three correct answers; exact paired p=0.771 and respondent bootstrap 95% interval [-1.39, +2.22] percentage points. No regime comparison was significant. The 720 people are disjoint from the original 180-person regime panel, but were previously evaluated in other prompt experiments; this is not a completely untouched final holdout.

## Distribution and explanation fidelity

The 720-person control has mean country-month JSD **0.09337** and Wasserstein-2 **0.61394**. Current labels slightly improve JSD to **0.08959**; soft memberships slightly improve W2 to **0.60476**. Twelve-month forecast inputs worsen both distribution scores despite a small accuracy increase. No universal good/bad threshold or significance claim is attached to these small distribution differences.

For the historical best-accuracy configuration, the country-level average predicted/observed variance ratio is approximately **1.34**: probability distributions can remain overdispersed despite reasonable accuracy. The moments code includes population variance, skewness, excess kurtosis, modal ties and empirical quantiles; ordinal equal spacing is an explicit assumption. Uncertainty is limited by small country-month cells.

Full explanations are lexically distinct under the saved audit, while individual history-related factors repeat. The original 180-panel repeated-factor shares were about 13–20%; full 720-panel rates are about 24–29%. Resampling 180 people from the larger panel brings average repetition back to about 13–18%, so raw repeat percentages are sample-size sensitive. Lexical diversity does not establish faithful reasoning; repetition can be appropriate for identical histories. Participant quotations remain in the restricted companion packages.

## Economic-state forecasts

The six-month logistic regime forecast scored **89.15%** on 258 country-month outcomes (43 origins, September 2022–March 2026), versus **89.92%** persistence. The twelve-month forecast scored **77.03%** on 222 outcomes (37 origins, September 2022–September 2025), versus **83.33%** persistence. These are origin-frozen, model-defined macro-state labels, not survey responses, official business-cycle labels or independent time observations. Overlapping windows and horizons induce dependence. High overall accuracy does not establish transition-prediction skill.

## Final-report checks still pending

This contribution preserves completed results; it does not claim a new comprehensive leakage audit, HMM experiment, calibration experiment, cross-question/person temporal-correlation study, or professor-aligned EI implementation. Before final reporting, verify training timelines and regime label construction, inspect transition-specific performance, coordinate the EI reference-distribution/transformation definition, and clearly separate teammates' different targets, samples and calibration specifications. Fresh official forecasts remain a prospective extension, not a completed arm here.
