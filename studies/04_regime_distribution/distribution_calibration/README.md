# Distribution evaluation and probability calibration

This study evaluates the same eight frozen CES `c3110` configurations using individual accuracy, Brier, JSD, Wasserstein distances and distribution moments, then fits probability calibrators using earlier survey months.
Source: Rui Ma’s `w2moments_with_calibration_layer` contribution. Published aggregates are preserved; private prediction rows must be restored locally before recomputation.

## Start here

- [Notebook](distribution_calibration.ipynb): open it from this folder or the repository root; the default reads included aggregate summaries. Set `RUN_RECOMPUTE=True` only after restoring authorized private rows.
- [Calibration report](results/calibration_evaluation_20261208/CALIBRATION_REPORT.md): design, fixed-split and expanding-window results.
- [Fixed-split summary](results/calibration_evaluation_20261208/fixed_split_summary.csv).
- [Expanding-window summary](results/calibration_evaluation_20261208/expanding_window_summary.csv).
- [Original runtime versions](ORIGINAL_RUNTIME_VERSIONS.txt): use these when comparing refits with published numbers. Numerical refits can differ slightly.

## Layout

```text
scripts/                          Evaluation and calibration source code
results/calibration_evaluation_20261208/
                                  Calibrated summaries, parameters and figures
results/distribution_evaluation_20261117/
results/wasserstein2_evaluation_20261117/
results/moments_quantiles_evaluation_20261130/
                                  Earlier evaluation layers
results/legacy_lag_completion_20261107/
                                  Aggregate summary only; restore private frozen predictions locally before refitting
```

## Run locally

From the repository root:

```sh
cd studies/04_regime_distribution/distribution_calibration
python -m pip install -r requirements.txt
python scripts/evaluate_distributions_20261117.py
python scripts/evaluate_wasserstein2_20261117.py
python scripts/evaluate_moments_quantiles_20261130.py
python scripts/calibrate_distributions_20261208.py
```

These scripts recompute local outputs; no LLM API key is required. For original dependency pins, read `ORIGINAL_RUNTIME_VERSIONS.txt` before creating the environment.

## Interpretation

Fixed calibration uses September 2022–August 2024; evaluation uses September 2024–September 2026 (1,500 rows per configuration). Compare calibrated results with raw predictions on those same rows, rather than with full-period accuracy on 2,940 rows.
These are retrospective, unweighted results on previously examined data, not an untouched final test. Calibration of questionnaire probabilities does not validate macro regime forecasting or resolve historical vintage availability.

See [data access](../../../docs/DATA_ACCESS.md) and the [study index](../README.md).
