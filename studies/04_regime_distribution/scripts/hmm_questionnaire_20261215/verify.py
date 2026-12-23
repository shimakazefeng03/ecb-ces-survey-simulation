import os
"""Independent forward-filter and calibration leakage checks, without API calls."""
from pathlib import Path
import hashlib, importlib.util, json
import numpy as np
import pandas as pd
from scipy.special import logsumexp

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve();OUT=ROOT/'results/hmm_questionnaire_20261215'
FS=['hicp','deposit_rate','unemployment','food_hicp','energy_index','nominal_gdp','government_debt','household_income']
CS=['BE','DE','ES','FR','IT','NL'];PC=[f'p{k}' for k in range(1,6)]

def main():
 checks=[]
 def check(name,ok,detail=''):checks.append(dict(check=name,passed=bool(ok),detail=detail));assert ok,(name,detail)
 raw=pd.read_csv(ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/macro_context_by_country_month.csv')
 states=pd.read_csv(OUT/'current_hmm_states.csv').set_index(['alignment','survey_period','country'])
 errors=[]
 for file in sorted((OUT/'fits').glob('*.json')):
  p=json.loads(file.read_text())['fit'];t=pd.Period(p['survey_period'],freq='M');r=raw[raw.alignment.eq(p['alignment'])]
  means=np.array(p['means']);var=np.array(p['variances']);trans=np.log(np.maximum(p['transition'],1e-300));start=np.log(np.maximum(p['start'],1e-300))
  for i,c in enumerate(CS):
   a=r[r.country.eq(c)&r.survey_period.between(str(t-36),str(t))].sort_values('survey_period')[FS].to_numpy(float)
   assert len(a)==37
   z=(a-np.array(p['scaler_mean'][i]))/np.array(p['scaler_std'][i])
   em=-.5*(np.log(2*np.pi*var)[None,:,:]+(z[:,None,:]-means[None,:,:])**2/var[None,:,:]).sum(2)
   loga=start+em[0];loga-=logsumexp(loga)
   for obs in em[1:]:loga=obs+logsumexp(loga[:,None]+trans,axis=0);loga-=logsumexp(loga)
   manual=np.exp(loga);saved=states.loc[(p['alignment'],str(t),c)]
   ordered=np.array([saved['filtered_p'+str(p['state_display_mapping'][str(k)])] for k in range(3)])
   errors.append(float(np.max(np.abs(manual-ordered))))
  check('fit_window:'+file.stem,p['train_end']<p['survey_period'] and p['independent_sequence_lengths']==[36]*6 and not p['current_month_in_scaler_fit'])
 check('all588_posteriors_equal_manual_forward_filter',max(errors)<1e-10,f'maximum absolute discrepancy {max(errors):.3g}')
 d=pd.read_csv(OUT/'all_predictions.csv');path=CODE_ROOT/'studies/04_regime_distribution/distribution_calibration/scripts/calibrate_distributions_20261208.py'
 spec=importlib.util.spec_from_file_location('verified_calibration',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 changed=d.copy();changed.loc[changed.survey_period>='2024-09','c3110']=1+changed.loc[changed.survey_period>='2024-09','c3110']%5
 for method in [lambda:m.VectorBias(False),m.Stacker]:
  a,_=m.calibrate_fixed(d,method);b,_=m.calibrate_fixed(changed,method)
  check('fixed_future_label_perturbation:'+method().name,np.array_equal(a[PC].to_numpy(),b[PC].to_numpy()))
  # An expanding fit at month t must ignore labels at t and later.
  t='2025-03';x=d[d.condition.eq('indicator_lag_raw_history_regime__hmm')];xx=x.copy();xx.loc[xx.survey_period>=t,'c3110']=1+xx.loc[xx.survey_period>=t,'c3110']%5
  def at(g):
   tr=g[g.survey_period<t];te=g[g.survey_period==t]
   return method().fit(tr[PC].to_numpy(),tr.c3110.to_numpy(),tr.country.to_numpy()).predict(te[PC].to_numpy(),te.country.to_numpy())
  check('expanding_current_and_future_label_perturbation:'+method().name,np.array_equal(at(x),at(xx)))
 for method in ['kmeans','hmm']:
  g=d[d.representation.eq(method)];check('all_four_cells2940:'+method,g.groupby('original_condition').size().eq(2940).all())
 pd.DataFrame(checks).to_csv(OUT/'independent_checks.csv',index=False)
 provenance=[]
 for p in [Path(__file__),Path(__file__).with_name('evaluate.py'),path,ROOT/'results/legacy_lag_completion_20261107/all_eight_predictions.csv']:
  provenance.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 (OUT/'evaluation_source_manifest.json').write_text(json.dumps(provenance,indent=2))
 print('Independent checks:',len(checks),'all passed; max filtering error',max(errors),flush=True)

if __name__=='__main__':main()
