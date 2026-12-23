import os
"""Independent checks of endpoint probabilities, densities, and scale boundaries."""
from pathlib import Path
import importlib.util,json
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from scipy.special import logsumexp
CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve();OUT=ROOT/'results/independent_hmm_20261215'

def main():
 ledger=pd.read_csv(OUT/'forecast_ledger.csv');checks=[];density_errors=[];power_errors=[]
 def check(name,ok,detail=''):checks.append(dict(check=name,passed=bool(ok),detail=detail));assert ok,name
 fits={p.stem:json.loads(p.read_text()) for p in (OUT/'fits').glob('*.json')}
 source=pd.read_csv(ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/macro_context_by_country_month.csv')
 source=source[source.alignment.eq('indicator_fixed_days')].set_index(['country','survey_period'])
 for r in ledger.itertuples():
  f=fits[r.survey_period];i=f['countries'].index(r.country);A=np.array(f['transition']);a=np.array(f['current_filtered'][i]);p=a.copy()
  for _ in range(r.horizon_months):p=p@A
  display=np.array([getattr(r,'p'+str(f['state_display_mapping'][str(k)])) for k in range(3)])
  power_errors.append(float(np.max(np.abs(p-display))))
  if not r.target_observed:continue
  z=(source.loc[(r.country,r.forecast_target_month),f['features']].to_numpy(float)-np.array(f['scaler_mean'][i]))/np.array(f['scaler_std'][i])
  mu=np.array(f['means']);var=np.array(f['variances'])
  terms=np.array([multivariate_normal.logpdf(z,mean=mu[k],cov=np.diag(var[k])) for k in range(3)])
  score=float(logsumexp(np.log(np.maximum(p,1e-300))+terms));density_errors.append(abs(score-r.hmm_log_density))
 check('all588_forecast_mixtures_equal_repeated_transition_recursion',max(power_errors)<1e-12,str(max(power_errors)))
 check('all480_observable_densities_equal_scipy_full_formula',max(density_errors)<1e-9,str(max(density_errors)))
 check('all_probabilities_normalized',np.allclose(ledger[['p1','p2','p3']].sum(1),1))
 check('no_clustering_constructor_calls_in_all49_fits',all(f['forbidden_clustering_calls']==0 for f in fits.values()))
 check('all49_models_have10_valid_random_starts',all(len(f['attempts'])==10 and all('error' not in a for a in f['attempts']) for f in fits.values()))
 audit=pd.read_csv(OUT/'fit_audit.csv')
 check('all_selected_models_stopped_before150_iteration_limit',audit.selected_iterations.lt(150).all())
 # State permutations leave observable predictive density unchanged.
 f=fits['2024-06'];perm=np.array([2,0,1]);a=np.array(f['current_filtered'][0]);A=np.array(f['transition']);mu=np.array(f['means']);v=np.array(f['variances'])
 p=a@np.linalg.matrix_power(A,12);pp=a[perm]@np.linalg.matrix_power(A[perm][:,perm],12)
 x=np.array(f['current_z'][0]);lp=np.array([multivariate_normal.logpdf(x,mu[k],np.diag(v[k])) for k in range(3)])
 check('observable_density_invariant_to_latent_state_permutation',abs(logsumexp(np.log(np.maximum(p,1e-300))+lp)-logsumexp(np.log(np.maximum(pp,1e-300))+lp[perm]))<1e-12)
 pd.DataFrame(checks).to_csv(OUT/'independent_checks.csv',index=False)
 print('Independent verification:',len(checks),'checks passed;',max(density_errors),'maximum density discrepancy',flush=True)

if __name__=='__main__':main()
