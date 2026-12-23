# Study entry points

| Part | Main entries | Evidence and limits |
|---|---|---|
| [Macro indicators](01_macro_indicators/) | Two original notebooks; `factorial_comparison/` | Six-country raw/processed macro inputs; factorial results use 2,940 respondent-waves |
| [Baselines and correlation](02_baselines_correlation/) | `static_baseline/`; rolling and regression notebooks | Static baseline uses 1,200 rows; macro regression is an in-sample association diagnostic |
| [History windows and EI](03_history_windows_ei/) | `history_window/`; `ei/` | Main matched history comparison uses 459 rows; full cohort has 1,200; no verified EI implementation supplied |
| [Regime and distribution](04_regime_distribution/) | Calibration notebook; legacy regime notebooks; three HMM/follow-up script packages; matched subgroup evaluator | Separate 2,940/1,500 questionnaire, 180/720 representation and 258/222 macro endpoint samples |

Start notebooks from their own directory unless their README explicitly supports repository-root discovery. New notebook outputs are stripped; this does not mean the original saved runs were empty. Read source hashes and retain separate local outputs when repeating an experiment.
