# Six-country macro, regime and survey-distribution experiments

Completed experiments on CES question **c3110**, the expected change in household finances over the next twelve months, for BE, DE, ES, FR, IT and NL. This contribution provides source code, clean notebooks, aggregate results and reproduction instructions. It does not alter the repository's existing experiments.

## Start here

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r macro_regime_evaluation/requirements.txt
python macro_regime_evaluation/scripts/check_published_results.py
python -m jupyterlab macro_regime_evaluation
```

Open `00_Results_Overview.ipynb` for public results. It needs no survey microdata and makes no API calls. See [ANALYSIS.md](ANALYSIS.md) for findings and [DATA_ACCESS.md](DATA_ACCESS.md) for private-data recomputation.

| Study | Purpose | Evaluation sample |
|---|---|---|
| [01 Eight configurations](studies/01_Eight_Configurations_Reference/) | Legacy/updated lags × history × regime | Same 2,940 respondent-waves, eight configurations |
| [02 Prompt/reasons](studies/02_Prompt_Reasons_1440_Validation/) | Original prompt versus evidence-grounded reasons | 180-row pilot evaluation and separate 1,440-respondent validation |
| [03 Distributions/moments](studies/03_Distributions_W2_Moments/) | JSD, directional KL, Wasserstein-2, moments and quantiles | Existing eight-configuration predictions |
| [04 Regime/reasons/forecasts](studies/04_Regime_Subgroups_Reasons_Forecasts/) | Seven representations, subgroup shifts, explanation audit; economic forecasts | 180-person panel; 258 six-month / 222 twelve-month regime backtests |
| [05 Regime validation](studies/05_Regime_720_Validation/) | Expanded seven-arm comparison and paired uncertainty | 720 respondents, 5,040 predictions |

## Definitions and boundaries

- Individual accuracy compares each respondent's highest-probability answer with their observed answer; it is not distribution accuracy.
- The observed distribution is the five observed answer proportions. The predicted distribution is the average five-category probability vector. Country-month scores are averaged equally, without survey weights.
- Base-2 JSD ranges from 0 to 1; lower is better. KL is directional. Wasserstein-2 uses equally spaced answer codes 1–5; lower is better. Brier is the sum across five categories, averaged over individuals (range 0–2).
- Economic-regime prediction accuracy is a different task from survey-answer accuracy. Forecast targets are future lag-aligned macro-information profiles, classified using the origin-frozen scaler/centroids.
- Current regimes use three-cluster K-means and a 36-month rolling window. Forecasts use direct multinomial logistic regression for 6/12 months, with current standardised levels, three-month standardised changes and country indicators. Ridge separately forecasts numerical profiles. There is no completed HMM comparison in this contribution.
- The forecast training code considers historical origins in the preceding 36 months and retains only pairs whose target cutoff precedes the forecast origin; the effective number of eligible pairs differs by horizon and date. This is not a three-month training window.
- Revised macro values with fixed lags remain retrospective approximations. LLM explanations are stated justifications, not causal respondent motives or verified internal reasoning.

No conversation history, chat exports, editorial assistant commentary, credentials, raw API logs or respondent-level records are published. Scientific prompt strings and historical model names remain because they are necessary for reproduction.
