# Directory migration

| Previous path | New path |
|---|---|
| `six_country_static_baseline/` | `studies/02_baselines_correlation/static_baseline/` |
| `history_window/` | `studies/03_history_windows_ei/history_window/` |
| `studies/03_distribution_calibration/` in the earlier cleanup branch | `studies/04_regime_distribution/distribution_calibration/` |
| `macro_regime_evaluation/studies/01_Eight_Configurations_Reference/` | `studies/01_macro_indicators/factorial_comparison/` |
| `macro_regime_evaluation/studies/04_Regime_Subgroups_Reasons_Forecasts/` | `studies/04_regime_distribution/legacy_regime_forecasts/` |
| `macro_regime_evaluation/studies/05_Regime_720_Validation/` | `studies/04_regime_distribution/regime_representation_720/` |
| Root `CONTRIBUTING.md` and `DATA_ACCESS.md` | `docs/CONTRIBUTING.md` and `docs/DATA_ACCESS.md` |

Shared root scripts and the separate CES MPS/adaptation experiment retain their paths. Original Drive file names and pre-edit hashes appear in `CODE_PROVENANCE.json`. New notebooks have saved outputs removed; scientific calculations are preserved; package-root discovery is updated and private-row recomputation in the calibration notebook is gated behind `RUN_RECOMPUTE=False` by default. December 15 script imports use repository-local code and an explicit private workspace for data/cache paths.

This branch starts from upstream main and does not include the earlier branch's respondent-level frozen prediction CSV in its commit history. It provides an updated four-part layout for review alongside earlier open contributions.
