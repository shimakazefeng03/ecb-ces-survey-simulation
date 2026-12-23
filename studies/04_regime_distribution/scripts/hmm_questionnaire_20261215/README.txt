Set ECB_CES_WORKSPACE to the authorized original data/cache workspace before running.

HMM current regime → CES questionnaire paired replacement

Run from the original project root. Inputs remain unchanged.
Results: results/hmm_questionnaire_20261215/

Two isolated Python 3.12 environments were used; exact versions are recorded in
hmm_environment.json and calibration_environment.json / requirements files.
The calibration environment matches the independently audited teammate versions.

1. HMM environment: python studies/04_regime_distribution/scripts/hmm_questionnaire_20261215/experiment.py prepare
   Fits 98 past-only HMMs (two alignments × 49 origins); checks future perturbations;
   verifies reconstructed KMeans descriptions; freezes assignments/API payloads.
2. HMM environment: python studies/04_regime_distribution/scripts/hmm_questionnaire_20261215/experiment.py infer --concurrency 16
   Makes paid API calls only for changed descriptions, for BOTH paired conditions.
   Requires the existing local ANTHROPIC_API_KEY or ~/.config/ecb-ces/anthropic_api_key.
   No credential is copied into the outputs. Successful payload hashes are cached.
   Re-run inference to retry any failed requests; no successful responses are overwritten.
3. Calibration environment: python studies/04_regime_distribution/scripts/hmm_questionnaire_20261215/evaluate.py
   Refits six original calibration/reference methods in fixed and expanding designs.
   Cached calibration predictions assume unchanged all_predictions.csv and code.
   Remove calibration_cache ONLY when intentionally rerunning with changed inputs.
4. Calibration environment: python studies/04_regime_distribution/scripts/hmm_questionnaire_20261215/verify.py
   Independently checks forward filtering, fixed split and expanding label perturbations.
5. Calibration environment: python studies/04_regime_distribution/scripts/hmm_questionnaire_20261215/report.py
   Produces bilingual-field CSV tables, Chinese TXT/HTML report and a ZIP package.

The ZIP contains new results and scripts, not the original project dependencies,
macro source files or teammate calibration source package. Source manifests identify
the inputs needed for reproduction. No upstream files are modified or published.

Main comparison: HMM vs __kmeans on matched rows, not HMM vs historical KMeans alone.
Unchanged API payloads share the original frozen response; changed payloads use fresh
responses for both KMeans and HMM. This limits API run drift without rerunning identical
inputs. Raw and calibrated metrics use different explicitly labeled evaluation periods.

The HMM input is a CURRENT filtered state profile, not a 6/12-month future state forecast.
The questionnaire target is current c3110, a question about 12-month financial expectations.
This retrospective sample has been examined before; top method scores are exploratory.
