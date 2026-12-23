# 01 Eight Configurations Reference

Open [01_Eight_Configurations_Reference.ipynb](01_Eight_Configurations_Reference.ipynb). Default execution reviews published aggregates without API calls or private records.

For exact row-level recomputation, obtain `01_Eight_Configurations_Reference.zip` from the existing team `code_notebook` Drive folder and merge its package contents here **without replacing the repository notebook or scripts**. Verify the restored paths against `private_artifact_inventory.json`, then enable `RUN_PRIVATE` in the notebook. Keep restored inputs and caches untracked. See [data access](../../../docs/DATA_ACCESS.md).

The scripts preserve scientific prompts, model settings, score definitions and forecast logic. Python editorial comments were removed and API-key loading was changed to the `ANTHROPIC_API_KEY` environment variable. Do not commit credentials. No new inference was performed for this contribution.

`published_results/` contains aggregate results only; subgroup cells smaller than 30 are excluded from the public extract. Complete private outputs remain available to authorised teammates.

## Historical experiment producers

The source-only `experiments/` tree preserves the original lag/calendar and inference producers, including updated-lag, no-history and legacy-completion arms. This is provided for method inspection and controlled extension. Its entry points require original full-project prepared configs, data manifests, baseline outputs, the two completed macro workbooks and the CES guide at the relative paths specified in the code; those additional artifacts are not all in the compact 01 companion ZIP. Use the supplied cached-prediction notebook for exact score reproduction. Install `anthropic` and `pypdf` only when extending the historical producers. Code/input manifest checks refer to the original archived files, so use those archived source bytes for hash-level forensic reproduction; do not disable original provenance checks to force a new run.
