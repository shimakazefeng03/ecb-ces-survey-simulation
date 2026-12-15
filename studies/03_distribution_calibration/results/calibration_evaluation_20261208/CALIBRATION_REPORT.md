# Calibration Layer for CES Distribution Evaluation
8 December 2026

## What was done
Added a post-hoc calibration layer that maps each saved LLM probability vector p1–p5 to calibrated q1–q5. Every
calibrator is fitted only on earlier survey months and scored on later months it never saw. All eight frozen
configurations are calibrated; the focus is **Updated: persona + raw macro + history** (best individual accuracy). No API calls; the
source predictions are unchanged.

## Design
- **Fixed split (primary):** fit on 2022-09–2024-08 (24 months, 1,440 rows per configuration), evaluate on 2024-09–2026-09 (25 months, 1,500 rows).
- **Expanding window (robustness):** for each evaluation month t, refit on all months before t (at least 12).
- Calibrators, all fitted by maximum likelihood (log loss) on individual answers:
  - `temperature`: q ∝ p^(1/T), 1 parameter (sharpness only).
  - `temp+class_bias`: q ∝ exp(a·log p + b_k), 5 parameters; class intercepts make average calibrated shares match calibration-period shares.
  - `temp+class_bias_by_country`: as above plus L2-shrunk country×class shifts.
  - `mnlogit_stacker`: multinomial logit on log p1–p5 + country dummies (L2, C=1, pre-specified).
  - `reference_country_climatology`: not a calibrator; every respondent gets their country's calibration-period answer shares. It shows what a model with no individual information achieves on distribution metrics.
- Metrics reuse the exact functions of the existing JSD/W2/moments scripts. Groups in the evaluation period: country (250 rows) and country-month (10 rows).

## Results — focus configuration
**Fixed split, evaluation months only**

| Method | Accuracy | Brier | Pooled W2 | Mean country W2 | Mean country-month W2 | Country mean MAE | Country variance MAE | Variance ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 64.07% | 0.5416 | 0.3785 | 0.3890 | 0.5804 | 0.0961 | 0.2803 | 1.42 |
| temperature | 64.07% | 0.4893 | 0.3083 | 0.3403 | 0.5111 | 0.0715 | 0.1368 | 0.82 |
| temp+class_bias | 66.20% | 0.4728 | 0.2870 | 0.3053 | 0.5121 | 0.0824 | 0.0631 | 0.99 |
| temp+class_bias_by_country | 65.87% | 0.4729 | 0.2807 | 0.3047 | 0.5080 | 0.0788 | 0.0323 | 0.98 |
| mnlogit_stacker | 66.20% | 0.4702 | 0.2649 | 0.2908 | 0.5069 | 0.0702 | 0.0346 | 1.01 |
| reference_country_climatology | 52.80% | 0.6432 | 0.2734 | 0.3767 | 0.5857 | 0.1043 | 0.1400 | 1.20 |

**Expanding window, evaluation months only**

| Method | Accuracy | Brier | Pooled W2 | Mean country W2 | Mean country-month W2 | Country mean MAE | Country variance MAE | Variance ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 64.07% | 0.5416 | 0.3785 | 0.3890 | 0.5804 | 0.0961 | 0.2803 | 1.42 |
| temperature | 64.07% | 0.4894 | 0.3157 | 0.3433 | 0.5110 | 0.0713 | 0.1440 | 0.81 |
| temp+class_bias | 66.20% | 0.4705 | 0.2478 | 0.2827 | 0.5053 | 0.0614 | 0.0631 | 0.99 |
| temp+class_bias_by_country | 66.00% | 0.4702 | 0.2440 | 0.2626 | 0.5014 | 0.0595 | 0.0324 | 0.97 |
| mnlogit_stacker | 66.00% | 0.4668 | 0.2240 | 0.2435 | 0.5004 | 0.0502 | 0.0305 | 0.99 |
| reference_country_climatology | 52.80% | 0.6408 | 0.2144 | 0.3052 | 0.5750 | 0.0737 | 0.0935 | 1.14 |

Paired month bootstrap (fixed split, 25 evaluation months, 4,000 draws):

| Method | Δ country-month W2 vs raw | 95% CI (month bootstrap) | Months improved |
|---|---:|---:|---:|
| temperature | -0.0693 | [-0.0918, -0.0448] | 88% |
| temp+class_bias | -0.0683 | [-0.0893, -0.0460] | 92% |
| temp+class_bias_by_country | -0.0724 | [-0.0930, -0.0500] | 92% |
| mnlogit_stacker | -0.0735 | [-0.0931, -0.0525] | 92% |
| reference_country_climatology | +0.0053 | [-0.0121, +0.0241] | 44% |

Noise floor: if the `temp+class_bias` probabilities were exactly right, sampling only 10 answers per cell would still give a
mean country-month W2 of about 0.502 (95% 0.482–0.519). Calibrated values are at this floor, so further
country-month gains cannot be detected with 10 respondents per cell; country-level W2 (250 rows) is the more informative comparison.

## Mean country-month W2, all configurations (fixed split)
| Configuration | raw | temperature | temp+class_bias | temp+class_bias_by_country | mnlogit_stacker | reference_country_climatology |
|---|---:|---:|---:|---:|---:|---:|
| Updated: persona + raw macro + history | 0.5804 | 0.5111 | 0.5121 | 0.5080 | 0.5069 | 0.5857 |
| Updated: persona + raw macro + history + regime | 0.5851 | 0.5107 | 0.5165 | 0.5125 | 0.5116 | 0.5857 |
| Legacy: persona + raw macro | 0.6098 | 0.5882 | 0.5745 | 0.5776 | 0.5712 | 0.5857 |
| Legacy: persona + raw macro + history + regime | 0.5854 | 0.5075 | 0.5112 | 0.5073 | 0.5040 | 0.5857 |
| Legacy: persona + raw macro + regime | 0.6067 | 0.5850 | 0.5699 | 0.5756 | 0.5751 | 0.5857 |
| Updated: persona + raw macro | 0.6131 | 0.5904 | 0.5773 | 0.5797 | 0.5734 | 0.5857 |
| Updated: persona + raw macro + regime | 0.6063 | 0.5847 | 0.5713 | 0.5762 | 0.5721 | 0.5857 |
| Legacy: persona + raw macro + history | 0.5793 | 0.5105 | 0.5124 | 0.5072 | 0.5048 | 0.5857 |

## Interpretation
- The raw LLM probabilities are under-confident and too flat: fitted temperature T = 0.53 (< 1 means sharpen), and predicted variance is about 1.4× observed, with too little mass on 3 and too much on 4–5.
- Calibration fitted on earlier months removes most of this in later months: the variance ratio moves to about 1.0, country variance error falls sharply, and W2 falls at pooled, country and country-month level. Brier and log loss improve too, and accuracy rises slightly.
- Before calibration, the focus configuration is no better than the constant country-climatology reference on pooled or country-month W2. After calibration it beats that reference at country and country-month level; on pooled W2 the two are close. Individual-level information therefore adds distributional value only once probabilities are calibrated.
- History arms remain clearly best after calibration; adding the regime still makes no consistent difference.
- A positive mean bias remains in some countries (see `focus_country_before_after.csv`); a stationary calibrator cannot remove a country shift that drifts over time.

## Limits
- One fixed sample, unweighted; 10 rows per country-month. The data have been examined before, so this is not an untouched test.
- Calibration assumes the LLM error pattern of the calibration months persists; refitting monthly (expanding window) helps.
- Calibrator parameters are model- and prompt-specific: refit when the model, prompt or inputs change.

## Reproduce
Run the three original evaluation scripts, then `python scripts/calibrate_distributions_20261208.py`. Outputs are in `results/calibration_evaluation_20261208/`.
