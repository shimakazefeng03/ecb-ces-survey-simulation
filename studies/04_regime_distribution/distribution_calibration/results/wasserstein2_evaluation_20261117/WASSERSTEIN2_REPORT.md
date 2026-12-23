# Wasserstein-2 Evaluation of CES Predictions
17 November 2026

## What was done
Reused all eight saved configurations and the same 2,940 respondent-waves. Within each group, averaged the five predicted probabilities and compared them with actual category shares for those same respondents. Reported pooled, country, month and country-month results. No data collection, fitting, filtering, API calls, or EI construction.

## Metric clarification
- KL is generally asymmetric: KL(P || Q) differs from KL(Q || P). Existing KL is observed-to-predicted, in nats. JSD and Wasserstein-2 are symmetric.
- The request to “use 2” is interpreted as Wasserstein order p=2, pending confirmation; it does not mean log base 2 or a request to add all moment metrics.
- Exact one-dimensional W2 = square root of the integral from 0 to 1 of squared differences between the observed and predicted quantile functions. Computed by intersecting their probability-mass intervals, without simulating answers.
- Codes 1–5 define the ordered support. W2 uses equal adjacent-category spacing, an explicit modeling convention; its range here is 0–4, not automatically 0–1. W2-squared is saved separately (range 0–16). W1 is included as a sensitivity measure, not mislabeled W2.
- Reported primary temporal statistic is the arithmetic mean of 294 country-month W2 distances, not the square root of the mean squared distance. Each cell has 10 respondents.

## Results
| Configuration | Accuracy | Pooled W2 | Mean country-month W2 |
|---|---:|---:|---:|
| Legacy: persona + raw macro | 50.24% | 0.35814 | 0.61884 |
| Legacy: persona + raw macro + regime | 49.05% | 0.37518 | 0.61977 |
| Legacy: persona + raw macro + history | 63.61% | 0.36641 | 0.59054 |
| Legacy: persona + raw macro + history + regime | 63.61% | 0.38236 | 0.59441 |
| Updated: persona + raw macro | 50.14% | 0.36136 | 0.62184 |
| Updated: persona + raw macro + regime | 48.91% | 0.37641 | 0.61949 |
| Updated: persona + raw macro + history | 63.74% | 0.36878 | 0.59170 |
| Updated: persona + raw macro + history + regime | 63.71% | 0.38145 | 0.59422 |

- Best country-month W2: **Legacy: persona + raw macro + history** (0.59054).
- Best pooled W2: **Legacy: persona + raw macro** (0.35814). Pooled and temporal rankings answer different questions.
- Accuracy is unchanged; the highest remains 63.74%. A new evaluation metric does not change the predictions.
- Legacy: add regime, no history: W2 change +0.00093 (negative means improved distribution fit).
- Legacy: add regime, history: W2 change +0.00386 (negative means improved distribution fit).
- Updated: add regime, no history: W2 change -0.00235 (negative means improved distribution fit).
- Updated: add regime, history: W2 change +0.00253 (negative means improved distribution fit).

## Limitations and next step
These are descriptive, unweighted fixed-sample results, not population estimates or significance claims. Country-month empirical distributions are noisy (n=10), whereas pooled differences can cancel. No persona-only arm is present, so raw macro's incremental value cannot be isolated. Prior revised-snapshot/fixed-lag limitations remain. EI and further moments/quantiles are deferred. Confirm the intended meaning of “2” with the TA, then use pre-specified metrics on new held-out data for future model changes.

## Verification and reproduction
Verified W2 symmetry, identity, maximum-distance and partial-mass examples; cross-checked W1 with SciPy and W2-squared against independent linear-programming transport solutions for all eight pooled distributions and 12 random examples. Recomputed all accuracies and verified source files are unchanged.
Run `python scripts/evaluate_wasserstein2_20261117.py` after the previous distribution-evaluation outputs exist. Detailed results and provenance are saved alongside this report.

References: [Peyré and Cuturi, Computational Optimal Transport](https://arxiv.org/abs/1803.00567); [SciPy's Wasserstein function computes W1](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html).
