# Research studies

Each folder keeps one study's notebook, instructions, scripts and saved results together.
The shared DeepSeek/Qwen pipeline remains in [`../scripts/`](../scripts/), with selected results in [`../reports/`](../reports/).

| Study | Main entry | Results |
|---|---|---|
| [01 · Static persona baseline](01_static_baseline/) | [Notebook](01_static_baseline/six_country_static_baseline.ipynb) | Summary in the study README |
| [02 · Respondent history windows](02_history_window/) | [Notebook](02_history_window/six_country_history_window.ipynb) | Summary in the study README; local aggregates in `results/` |
| [03 · Distribution and calibration](03_distribution_calibration/) | [Notebook](03_distribution_calibration/distribution_calibration.ipynb) | [Calibration report](03_distribution_calibration/results/calibration_evaluation_20261208/CALIBRATION_REPORT.md) and saved tables |

See [data access](../docs/DATA_ACCESS.md) before running a study that needs CES inputs or API credentials.
Distribution calibration reuses saved predictions and makes no LLM calls.

## Path migration

| Previous location | Current location |
|---|---|
| `six_country_static_baseline/` | `studies/01_static_baseline/` |
| `history_window/` | `studies/02_history_window/` |
| `03_Distributions_W2_Moments_Calibration_Layer/` | `studies/03_distribution_calibration/` |
| `DATA_ACCESS.md` | `docs/DATA_ACCESS.md` |
| `CONTRIBUTING.md` | `docs/CONTRIBUTING.md` |

The published result tables are retained. Python bytecode caches are excluded.

When updating an existing checkout, move any ignored local `data/`, `.env` and answer-cache files from the old study folder to its new location. Git moves the tracked code and results only.
