# ECB CES survey simulation

Research on predicting individual Consumer Expectations Survey answers and preserving their distributions. Code is grouped into four contribution areas; shared model and data utilities remain in `scripts/`.

| Part | Lead | Code and scope |
|---|---|---|
| [01 Macro indicators](studies/01_macro_indicators/) | Kun Chen | Indicator selection, monthly/quarterly integration, raw/processed macro experiments |
| [02 Baselines and correlation](studies/02_baselines_correlation/) | Rui Ma | Static/rolling baselines and macro–answer association diagnostics |
| [03 History windows and EI](studies/03_history_windows_ei/) | Yang Feng | Personal-history window experiments; EI definition remains open |
| [04 Regime and distribution](studies/04_regime_distribution/) | Yuxin Jin | History integration, regime representations/forecasts, HMM comparisons and distribution evaluation |

Rui Ma implemented the calibration layer included in Part 04. The factorial macro/history comparisons use integrated inputs from Kun Chen and Yuxin Jin. Folder leads describe the division of work, not exclusive authorship.

## Start here

- [Study index](studies/README.md): entry points, samples and execution requirements.
- [Data access](docs/DATA_ACCESS.md): official sources and local private-input restoration.
- [Code provenance](docs/CODE_PROVENANCE.json): original files and source hashes.
- [Drive inventory](docs/DRIVE_AUDIT.md): download coverage and remaining verification limits.
- [Directory migration](docs/MIGRATION.md): old-to-new paths.
- [Key results](reports/KEY_RESULTS.md): the separate 660-record adaptation study; its sample must not be mixed with six-country experiments.
- [Contributing](docs/CONTRIBUTING.md).

```text
studies/01_macro_indicators/       Kun Chen: macro inputs and tests
studies/02_baselines_correlation/  Rui Ma: baselines and correlation
studies/03_history_windows_ei/     Yang Feng: history windows and EI
studies/04_regime_distribution/    Yuxin Jin: regimes and distributions
scripts/                         Shared DeepSeek, Qwen and data utilities
experiments/ces_mps/              Separate adaptation experiments
reports/                         Selected aggregate results
sources/                         Official download links and checksums
docs/                            Access, contribution and migration documentation
tools/                           Repository validation
```

Run `python tools/verify_layout.py` to check code syntax, notebook outputs, local documentation links and publication boundaries. It makes no model/API calls. Module README files distinguish viewing included aggregates from recomputation requiring private inputs. Historical notebook paths and model names are retained where needed for reproduction; raw Drive downloads stay outside this public repository.

This paper uses data from the ECB Consumer Expectations Survey. Source: ECB Consumer Expectations Survey.
