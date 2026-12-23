# Regime, calibration and distribution evaluation

Lead: **Yuxin Jin**, including initial personal-history integration. **Rui Ma** implemented the distribution calibration layer; its authorship is preserved here.

| Entry | Purpose |
|---|---|
| [Distribution and calibration](distribution_calibration/) | JSD, forward KL, W1/W2, moments and probability calibration |
| [Legacy regime forecasts](legacy_regime_forecasts/) | Original KMeans/logistic/ridge pipeline and exploratory 180-person representation study |
| [720-person representation study](regime_representation_720/) | Expanded seven-arm current-regime comparison |
| `scripts/regime_followup_20261215/` | Persistence comparisons, transition diagnostics and follow-up experiments |
| `scripts/hmm_questionnaire_20261215/` | Paired current KMeans-initialized HMM questionnaire descriptions |
| `scripts/independent_hmm_20261215/` | Independently initialized HMM macro forecasts; no KMeans training initialization |
| [Matched evaluation](evaluation/) | Demographic/country-month metrics and independent cached-result checks |

Current questionnaire HMM descriptions and independent macro HMM forecasts are separate experiments. Macro-state accuracy is not questionnaire accuracy. Preserve the sample sizes and date splits in each result.

## Original data/cache workspace

The December 15 scripts read historical input/cache layouts from `ECB_CES_WORKSPACE`. Code and calibration imports resolve inside this repository, while data and results resolve in the selected workspace.

```sh
export ECB_CES_WORKSPACE=/absolute/path/to/authorized/ECB_testing_dataset
python studies/04_regime_distribution/scripts/independent_hmm_20261215/verify.py
python studies/04_regime_distribution/evaluation/verify_cached_results.py --root "$ECB_CES_WORKSPACE"
```

Install the requirement files in the relevant script package. The verification commands require restored cached artifacts. Training and inference are separate commands; do not treat layout validation as evidence that either was rerun. The full historical input/cache paths are recorded in private source manifests. The original frozen-prediction CSV is deliberately absent from the public calibration package; obtain authorized inputs before refitting. Existing aggregate result tables can be viewed without those rows.

For original KMeans notebooks, start in the respective study folder. Their default `RUN_PRIVATE=False` reads published aggregates only. The independent HMM currently has no completed downstream questionnaire-input test.
