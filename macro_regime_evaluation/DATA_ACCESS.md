# Data access and reproducibility

This repository is public. Respondent-level CES traits, current labels, answer histories, model requests, responses and explanation text are intentionally excluded. Official access to CES microdata does not by itself establish permission to republish derived participant records here.

## Team companion packages

Authorised collaborators can obtain the existing English packages from the team's [code_notebook folder](https://drive.google.com/drive/folders/1IWZp-Xc1ncNbEf322krXURTNTYDoP2y2). Access remains governed by the existing Drive permissions. Each study uses its identically named ZIP. Do not upload the ZIP or extracted records to GitHub.

1. Extract the matching ZIP to a temporary directory.
2. Merge its contents into the corresponding `studies/<study>/` directory, skipping the repository notebook and source scripts. Preserve the internal relative paths.
3. Verify private CSV/JSON/JSONL hashes with `private_artifact_inventory.json` (the inventory covers the packaged artifacts, including its documented English rendering).
4. Open the study notebook and enable `RUN_PRIVATE` to rescore the completed cache. New API calls are not required.
5. Review `git status` before committing. Only source code, curated aggregate results and documentation belong in this contribution.

The 720-row package has one documented one-token English rendering in a reason; the original text is preserved in escaped form within the private package. Numeric scores are unchanged.

## Reproduction boundaries

Public-only execution reviews and validates aggregate tables; it cannot independently reconstruct participant-level predictions. Exact metrics require the frozen participant-level caches. Regenerating responses requires model access, billable API calls and the same prompts; API model availability and outputs may change. Code records the historical model ID `claude-haiku-5-5`; no future availability is assumed.

For new inference, set `ANTHROPIC_API_KEY` locally without writing it into a notebook. API runners require an explicit `--run-api` flag. Use a separate copied study directory for new experiments so frozen requests and caches remain unchanged.

Frozen macro information is revised snapshots aligned using fixed indicator-specific lags; it is not a historical first-release-vintage reconstruction. No historical archive data collection is part of this contribution.
