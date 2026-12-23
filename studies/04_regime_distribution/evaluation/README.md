# Matched distribution evaluation

`evaluate_subgroups.py` computes individual accuracy, Brier, JSD, forward KL, ordinal W1/W2, moments and tail-share errors for identical saved records. It reports pooled, country, month, country-month, age, income and intersection results with paired month-block intervals.

`verify_cached_results.py` independently recomputes pooled metrics using the standard library. It accepts `--root /path/to/authorized/workspace` and does not make API calls.

```sh
export ECB_CES_WORKSPACE=/absolute/path/to/authorized/ECB_testing_dataset
python -m pip install -r studies/04_regime_distribution/evaluation/requirements.txt
python studies/04_regime_distribution/evaluation/verify_cached_results.py --root "$ECB_CES_WORKSPACE"
python studies/04_regime_distribution/evaluation/evaluate_subgroups.py --output-dir /absolute/path/to/new/results
```

Both require private cached questionnaire probabilities. Never commit those records. Intervals condition on saved predictions and do not account for retrospective model selection or refitting calibration.
