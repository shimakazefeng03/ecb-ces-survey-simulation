# CES Distributional Evaluation — Short Report
17 November 2026

**Method.** Reused the saved five-category probabilities from eight LLM configurations on the same 2,940 respondent-waves across six countries (September 2022–September 2026). Compared average predicted probabilities with observed response shares, overall and by country/month. No new model training or API calls were made.

**Evaluation.** Used Jensen–Shannon divergence (JSD, base 2, 0–1; lower is better), with KL divergence, mean/variance differences and category-share errors as supporting measures. Primary temporal comparison averages JSD across 294 country-month groups.

| Lag specification | History | Regime | Accuracy | Mean country-month JSD |
|---|---|---|---:|---:|
| Legacy | No | No | 50.24% | 0.10909 |
| Legacy | No | Yes | 49.05% | 0.10969 |
| Legacy | Yes | No | 63.61% | 0.09862 |
| Legacy | Yes | Yes | 63.61% | 0.10040 |
| Updated | No | No | 50.14% | 0.10976 |
| Updated | No | Yes | 48.91% | 0.10950 |
| Updated | Yes | No | 63.74% | 0.09910 |
| Updated | Yes | Yes | 63.71% | 0.10032 |

**Findings.** Accuracy did not change: the highest remains 63.74% (updated lag, raw macro and history, no regime). History also improves country-month distribution fit. The lowest mean country-month JSD is 0.09862 (Legacy lag, raw macro and history, no regime). Adding regime worsens this measure with history; without history, changes are small and exploratory confidence intervals include zero.

**Aggregation matters.** Legacy raw macro without history has the best pooled JSD (0.00977), but not the best temporal fit. Pooled results can mask differences across countries and months.

**Limits and next step.** Each country-month has only 10 observations, so empirical distributions are noisy. Results are unweighted sample comparisons, not population estimates. The revised-data/fixed-lag limitation remains. Use a pre-specified distributional protocol on new held-out data before testing prompt or fixed-regime changes.
