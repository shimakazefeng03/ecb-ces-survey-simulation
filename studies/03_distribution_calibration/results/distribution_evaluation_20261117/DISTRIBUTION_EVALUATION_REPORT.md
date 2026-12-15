# Distributional Evaluation of CES Predictions
17 November 2026

## Method
- Reused all eight frozen configurations on the same 2,940 respondent-waves (six countries, September 2022–September 2026). No new training, prompts, API calls, filtering, or macro merges.
- Averaged each respondent's five predicted probabilities within a group and compared them with the actual five-category shares for the same respondents.
- Calculated base-2 Jensen–Shannon divergence (JSD, 0–1, lower is better), KL(observed || predicted) in nats, category-share errors, and mean/variance differences. JSD is the squared SciPy Jensen–Shannon distance. No smoothing was required: all predicted group probabilities are positive.
- Primary temporal comparison: equally weighted mean JSD over 294 country-month groups; also reported pooled, country, and month distributions. Accuracy, Macro-F1, and Brier were recalculated as complementary individual metrics.

## Results
| Configuration | Accuracy | Pooled JSD | Mean country-month JSD |
|---|---:|---:|---:|
| Legacy: persona + raw macro | 50.24% | 0.00977 | 0.10909 |
| Legacy: persona + raw macro + regime | 49.05% | 0.01072 | 0.10969 |
| Legacy: persona + raw macro + history | 63.61% | 0.01161 | 0.09862 |
| Legacy: persona + raw macro + history + regime | 63.61% | 0.01308 | 0.10040 |
| Updated: persona + raw macro | 50.14% | 0.00992 | 0.10976 |
| Updated: persona + raw macro + regime | 48.91% | 0.01075 | 0.10950 |
| Updated: persona + raw macro + history | 63.74% | 0.01188 | 0.09910 |
| Updated: persona + raw macro + history + regime | 63.71% | 0.01290 | 0.10032 |

- Best individual accuracy remains **63.74%**, with updated lags, raw macro and history, without regime. Accuracy is unchanged because this is a new evaluation of existing predictions, not a new predictive model.
- Lowest mean country-month JSD: **Legacy: persona + raw macro + history**, 0.09862.
- History improves temporal distribution fit: under Legacy lags, mean country-month JSD falls from 0.10909 to 0.09862; under updated lags, it falls from 0.10976 to 0.09910. Country-month absolute mean-score error falls from approximately 0.23 to 0.19, and absolute pessimistic-share error from approximately 13.4–13.5 to 10.9–11.0 percentage points.
- The pooled winner differs: Legacy raw macro without history has the lowest pooled JSD (0.00977), whereas history configurations lead the country-month comparison. This shows why a single pooled distribution is insufficient.
- Legacy regime, no history: mean country-month JSD worsened by 0.00059; exploratory 95% CI for the change [-0.00025, 0.00138].
- Legacy regime, history: mean country-month JSD worsened by 0.00178; exploratory 95% CI for the change [0.00120, 0.00236].
- Updated regime, no history: mean country-month JSD improved by 0.00026; exploratory 95% CI for the change [-0.00098, 0.00043].
- Updated regime, history: mean country-month JSD worsened by 0.00122; exploratory 95% CI for the change [0.00066, 0.00180].

## Interpretation and limits
- Judge distributional gains separately from classification accuracy; a better aggregate distribution does not establish better predictions for particular individuals. Pooled errors can cancel across countries and months.
- Each country-month contains only 10 sampled respondents, making empirical category shares noisy; country summaries contain 490 rows and monthly summaries 60. These are unweighted fixed-sample comparisons, not population-representative CES estimates. No demographic subdivision is attempted here.
- Confidence intervals resample 49 whole months (4,000 paired draws, seed 20261117), keeping six countries together. They are exploratory, do not account for serial dependence across months or all repeated-respondent dependence, and are not adjusted for multiple comparisons.
- Means and variances treat categories as scores 1–5 for description; equal spacing is not established. JSD compares shares without imposing equal score spacing, but does not use category order.
- Existing retrospective revised-value/fixed-lag assumptions remain. There is no persona-only arm in this matched comparison, so it cannot isolate the incremental effect of raw macro relative to persona alone. The metric is JSD, not a claimed identification of the professor's unconfirmed “EI” measure.

## Next step
Use these results to select a pre-specified distributional evaluation protocol for new held-out data, then test prompt and fixed-regime changes; avoid tuning on this repeatedly examined sample.

## Reproducibility
Input: `results/legacy_lag_completion_20261107/all_eight_predictions.csv`.
Run: `python scripts/evaluate_distributions_20261117.py` with numpy, pandas, scipy, scikit-learn and matplotlib installed.
Details: `configuration_summary.csv`, `by_country.csv`, `by_month.csv`, `by_country_month.csv`, `pooled.csv`, `paired_contrasts.csv`, `quality_checks.csv`, and `manifest.json` in this report's directory.
Method references: [SciPy Jensen–Shannon distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html), [SciPy KL/entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html).
