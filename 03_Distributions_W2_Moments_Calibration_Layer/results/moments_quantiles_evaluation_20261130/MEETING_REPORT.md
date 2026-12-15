# CES Distribution Moments and Quantiles
30 November 2026

## New work
Completed mean, variance, skewness, excess kurtosis, mode-set and quantile diagnostics for all eight existing configurations. Predicted distributions average the five probabilities; observed distributions use actual answers for the same rows. Results cover 2,940 respondent-waves in six countries, September 2022–September 2026. No API calls, new models or changes to prior files.

## Country-level comparison
Each error is an equally weighted average across six countries (490 observations per country). Lower absolute error is better. Country-month details (n=10 per cell) are saved for diagnosis, not treated as precise population distributions.

| Configuration (all include persona) | Mean MAE | Variance MAE | Excess-kurtosis MAE | Q90 MAE |
|---|---:|---:|---:|---:|
| Legacy raw | 0.0820 | 0.2140 | 0.2970 | 0.167 |
| Legacy raw + regime | 0.0767 | 0.2279 | 0.3253 | 0.167 |
| Legacy raw + history | 0.0876 | 0.2473 | 0.3946 | 0.167 |
| Legacy raw + history + regime | 0.0905 | 0.2685 | 0.4413 | 0.167 |
| Updated raw | 0.0833 | 0.2168 | 0.3034 | 0.167 |
| Updated raw + regime | 0.0798 | 0.2266 | 0.3258 | 0.167 |
| Updated raw + history | 0.0885 | 0.2525 | 0.4044 | 0.167 |
| Updated raw + history + regime | 0.0875 | 0.2657 | 0.4367 | 0.167 |

## Highest-accuracy configuration
Focus: Updated: persona + raw macro + history. Individual accuracy remains 63.74%. Its predicted distributions are overdispersed on average: variance is higher in 6 of six countries, with average predicted/observed variance ratio 1.34. Mean-score MAE is 0.0885. This identifies a probability-shape issue but does not establish its cause or a universally best model.

| Country | Observed mean | Predicted mean | Observed variance | Predicted variance | Observed Q90 | Predicted Q90 |
|---|---:|---:|---:|---:|---:|---:|
| BE | 2.624 | 2.792 | 0.904 | 1.047 | 4 | 4 |
| DE | 2.757 | 2.817 | 0.723 | 1.012 | 4 | 4 |
| ES | 2.912 | 2.894 | 0.700 | 1.035 | 4 | 4 |
| FR | 2.596 | 2.768 | 0.722 | 1.031 | 3 | 4 |
| IT | 2.743 | 2.814 | 0.713 | 1.011 | 4 | 4 |
| NL | 2.790 | 2.832 | 0.868 | 1.010 | 4 | 4 |

## Methods and limits
- The highest-accuracy configuration is not best on every country-level moment error. All eight configurations have the same country-level Q90 MAE (1/6 of a score category), so this discrete quantile alone does not distinguish them.
- Mean and population variance are calculated directly from each five-point probability mass function. Excess kurtosis is the fourth central moment divided by variance squared, minus three; zero-variance cases remain missing and are flagged. No unsupported zero substitution is used.
- Quantiles are inverse-CDF categories at 10%, 25%, 50%, 75% and 90%, without interpolation. Mode sets retain all ties. Mode overlap means at least one most-probable category is shared; it is not individual accuracy. Modes and quantiles are distribution summaries, not moments.
- Means, variance, skewness and kurtosis assume equal spacing of codes 1–5; results are descriptive for an ordinal response. Discrete quantiles can jump a full category after small probability changes. No EI weighting or cross-metric composite is constructed.
- Results are unweighted fixed-sample comparisons and can be affected by repeated respondents and noisy empirical shares. The data and previous predictions have already been examined, so they are not an untouched test. Existing revised-value/fixed-lag limitations remain.
- Country MAE summarizes pooled country distributions; it answers a different question from average monthly errors, and should not replace the prior temporal W2 evaluation.

## Recommended next experiment
Use a pre-evaluation calibration period to test probability calibration or a narrowly revised uncertainty instruction, then assess accuracy, Brier, W2 and variance/quantile errors on a later fixed evaluation period. Do not change probabilities using the answers being evaluated. Fresh estimates, regime redesign, utility tests and EI are still pending.

## Meeting update
- Extended the eight-configuration evaluation to distributional moments, tied modes and the 10th, 25th, 50th, 75th and 90th percentiles, using all 2,940 frozen observations.
- For the highest-accuracy configuration, predicted variance exceeds observed variance in 6 of six countries; the average variance ratio is 1.34.
- In France, the predicted 90th-percentile category is 4 versus an observed category of 3. Mean predictions are also more optimistic than observed in France and Belgium.
- This is an evaluation extension, not a new predictive model: the best full-sample accuracy remains 63.74%.
- The next targeted experiment should address the diagnosed probability-shape errors on separate calibration/evaluation periods; EI remains deferred.

## Reproduce
Run `python scripts/evaluate_moments_quantiles_20261130.py` with the existing Wasserstein evaluation outputs available. All group diagnostics, summary, provenance and quality checks are saved in this report's directory.
