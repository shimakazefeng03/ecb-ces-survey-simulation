# Baselines and correlation

Lead: **Rui Ma**.

- [Static persona baseline](static_baseline/): original six-country baseline notebook and documentation.
- `notebooks/rolling_baseline.ipynb`: original monthly rolling-baseline source.
- `notebooks/macro_vs_c3110_regressions.ipynb`: individual-level macro association diagnostic.

The static evaluation uses 1,200 respondent-waves. The regression includes 1,089,680 respondent-waves and 468 country-month clusters; its R-squared change is in-sample association, not out-of-sample forecasting or a causal effect.

Original saved outputs remain in the private Drive snapshot. Notebook output stripping removes row previews from publication. Original input locations must be configured before recomputation. Repeated-person and cross-question dependence need matched observations; no arbitrary cross-person pairing is justified.

Calibration implementation by Rui Ma is located with the distribution evaluation in [Part 04](../04_regime_distribution/distribution_calibration/).
