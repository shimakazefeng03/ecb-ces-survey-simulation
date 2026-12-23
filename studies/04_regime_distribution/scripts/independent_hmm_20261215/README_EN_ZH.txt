Set ECB_CES_WORKSPACE to the authorized original data/cache workspace before running.

Independent HMM macro forecasts
独立HMM宏观预测

Run from the original project root, using the pinned requirements and Python3.12:
1. python studies/04_regime_distribution/scripts/independent_hmm_20261215/train_forecast.py
2. python studies/04_regime_distribution/scripts/independent_hmm_20261215/verify.py
3. python studies/04_regime_distribution/scripts/independent_hmm_20261215/mapping_sensitivity.py
4. python studies/04_regime_distribution/scripts/independent_hmm_20261215/evaluate.py

Training uses only the macro context file. No KMeans centers, labels or calls are
used for fitting. All parameter groups are initialized manually, init_params='',
and every fit runs with the library KMeans constructor patched to raise.
Ten fixed starts are selected only by training likelihood, for49 rolling origins.
Six independent country sequences each have36 monthly observations, followed by
current-origin filtering. The origin observation is excluded from parameter fitting.

Primary evaluation: six-/twelve-month8D observable predictive log density and
standardized point RMSE, versus historical Gaussian and random-walk baselines.
Native state scores are agreement with model-derived proxies, not observed latent
truth. Their definitions differ from the original KMeans target.

The evaluate.py common_target function is a SEPARATE secondary evaluation. It reads
preserved KMeans centers only after independent training, to compare exactly the
same target as earlier Logistic and HMM forecasts. This comparison does not make
the training KMeans-based, but its accuracy still refers to a KMeans-defined target.
mapping_sensitivity.py checks whether finite-draw region integration changes classes.

Outputs are separate in results/independent_hmm_20261215/ and original results stay
preserved. Cached fits assume the same code and inputs; use a new output directory
for a changed modeling protocol. Native and common-target results cannot be ranked
as interchangeable accuracies. This is retrospective analysis, not an untouched test.

本次仅重新训练宏观HMM，未调用LLM，也未重算问卷accuracy。
训练完全独立于KMeans；共同目标对照只在独立评价阶段读取旧中心。
主要评价直接使用未来可观察宏观数据，潜在状态代理一致率不是真实经济状态准确率。
