# Contribution validation — December 8, 2026

- All six notebooks executed successfully in public aggregate-review mode using a fresh environment. No API calls were enabled, and execution outputs were not saved in the committed notebooks.
- The public checker verified 54 result-artifact hashes, aggregate-only table schemas, the 1,440/720-person sample counts, paired accuracy differences and exact binomial p-values, and economic-forecast sample counts and persistence comparisons.
- In an isolated local directory with authorised cached inputs, the published distribution, Wasserstein-2 and moments scripts were rerun. All three configuration-summary tables matched the archived results within `rtol=1e-10`, `atol=1e-10`.
- Python sources compile. New files were scanned for credential patterns, local home-directory paths, non-English text and saved notebook outputs. No such content is included.
- Ignore rules were checked against representative respondent-label and API-cache paths. The public tree contains neither respondent-level records nor raw model response text.

The historical producer scripts are source references and were syntax-checked; their complete original preprocessing/inference workflow was not rerun for this contribution. This verification does not replace the requested comprehensive private-data leakage, regime-transition or HMM comparison audit.

Core validation runtime: Python 3.13, NumPy 2.3.5, pandas 2.2.3, SciPy 1.18.1, scikit-learn 1.9.1. Original experiment environment records are retained separately in the study directories where available.
