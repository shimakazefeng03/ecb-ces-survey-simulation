import os
"""Standalone Gaussian HMM: no KMeans initialization, labels, or file reads.

Fits the previous36 months, six independent countries, and filters through origin.
State agreement uses explicitly model-derived proxies, not observed latent truth.
Primary model-independent evaluation scores future observable macro vectors.
"""
from pathlib import Path
import hashlib,json,logging,warnings,inspect
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from hmmlearn.hmm import GaussianHMM

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve();OUT=ROOT/'results/independent_hmm_20261215'
SOURCE=ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/macro_context_by_country_month.csv'
CS=['BE','DE','ES','FR','IT','NL']
FS=['hicp','deposit_rate','unemployment','food_hicp','energy_index','nominal_gdp','government_debt','household_income']
SEEDS=[42,1729,2026,7,13,29,101,307,997,20261215]
logging.getLogger('hmmlearn').setLevel(logging.ERROR)

def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,default=str))
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()
def log_emission(x,means,var):
 x=np.atleast_2d(x)
 return -.5*(np.log(2*np.pi*var)[None,:,:]+(x[:,None,:]-means[None,:,:])**2/var[None,:,:]).sum(2)
def forward(x,means,var,start,trans):
 em=log_emission(x,means,var);loga=np.log(np.maximum(start,1e-300))+em[0];loga-=logsumexp(loga)
 lt=np.log(np.maximum(trans,1e-300));out=[np.exp(loga)]
 for row in em[1:]:
  loga=row+logsumexp(loga[:,None]+lt,axis=0);loga-=logsumexp(loga);out.append(np.exp(loga))
 return np.array(out)
def next_filter(alpha,x,means,var,trans):
 p=alpha@trans;v=np.log(np.maximum(p,1e-300))+log_emission(x,means,var)[0]
 return np.exp(v-logsumexp(v))
def gaussian_score(x,mean,var):return float(-.5*np.sum(np.log(2*np.pi*var)+(x-mean)**2/var))

def fit_origin(raw,t):
 tr=raw[raw.survey_period.between(str(t-36),str(t-1))].sort_values(['country','survey_period'])
 now=raw[raw.survey_period.eq(str(t))].set_index('country').reindex(CS)
 assert len(tr)==216 and tr.groupby('country').size().eq(36).all()
 assert tr[FS].notna().all().all() and now[FS].notna().all().all()
 assert tr.survey_cutoff_date.max()<now.survey_cutoff_date.min()
 for f in FS:assert (now[f+'_assumed_ready_date']<now.survey_cutoff_date).all()
 mus=[];sds=[];zs=[];curr=[]
 for c in CS:
  a=tr[tr.country.eq(c)][FS].to_numpy(float);mu=a.mean(0);sd=a.std(0);sd[sd<1e-10]=1
  mus.append(mu);sds.append(sd);zs.append((a-mu)/sd);curr.append((now.loc[c,FS].to_numpy(float)-mu)/sd)
 z=np.vstack(zs);attempts=[];candidates=[];guard_calls=[]
 def forbidden(*args,**kwargs):guard_calls.append(True);raise AssertionError('Forbidden KMeans initialization was called')
 # hmmlearn imports sklearn internally, but no clustering call is permitted here.
 with patch('hmmlearn.hmm.cluster.KMeans',side_effect=forbidden):
  for seed in SEEDS:
   rng=np.random.default_rng(seed);indices=rng.choice(len(z),size=3,replace=False)
   means=z[indices]+rng.normal(size=(3,len(FS)))*.05
   covars=np.tile(np.maximum(z.var(0),.05),(3,1))
   m=GaussianHMM(n_components=3,covariance_type='diag',n_iter=150,tol=1e-4,
    min_covar=.01,transmat_prior=1.1,startprob_prior=1.1,random_state=seed,init_params='',params='stmc')
   m.means_=means.copy();m.covars_=covars.copy()
   m.startprob_=rng.dirichlet(np.ones(3));m.transmat_=rng.dirichlet(np.ones(3),size=3)
   try:
    with warnings.catch_warnings():warnings.simplefilter('ignore');m.fit(z,lengths=[36]*6)
    ll=m.score(z,lengths=[36]*6);var=np.diagonal(m.covars_,axis1=1,axis2=2)
    assert np.isfinite(ll) and np.isfinite(var).all() and (var>0).all()
    hist=list(m.monitor_.history);gain=hist[-1]-hist[-2] if len(hist)>1 else np.nan
    attempts.append(dict(seed=seed,training_log_likelihood=float(ll),iterations=m.monitor_.iter,last_gain=gain,
       stopped_before_limit=m.monitor_.iter<150,initial_observation_indices=indices.tolist()))
    candidates.append((ll,seed,m))
   except (ValueError,FloatingPointError,AssertionError) as ex:
    attempts.append(dict(seed=seed,error=type(ex).__name__))
 assert not guard_calls and candidates
 ll,seed,m=max(candidates,key=lambda a:a[0]);var=np.diagonal(m.covars_,axis1=1,axis2=2)
 order=sorted(range(3),key=lambda k:tuple(m.means_[k,[0,2,1]]));mapping={k:i+1 for i,k in enumerate(order)}
 filtered=[];filter_errors=[]
 for i,c in enumerate(CS):
  seq=np.vstack([zs[i],curr[i]]);a=forward(seq,m.means_,var,m.startprob_,m.transmat_)[-1]
  filter_errors.append(float(np.max(np.abs(a-m.predict_proba(seq)[-1]))));filtered.append(a.tolist())
 increments=np.vstack([np.diff(z,axis=0) for z in zs]);incvar=np.maximum(increments.var(0),.01)
 return dict(survey_period=str(t),train_start=str(t-36),train_end=str(t-1),
  countries=CS,features=FS,scaler_mean=np.array(mus).tolist(),scaler_std=np.array(sds).tolist(),
  training_sequence_lengths=[36]*6,init_params='',parameter_initialization='random training rows plus jitter; pooled diagonal variance; random Dirichlet starts/transitions',
  selected_seed=seed,training_log_likelihood=float(ll),attempts=attempts,means=m.means_.tolist(),variances=var.tolist(),
  start=m.startprob_.tolist(),transition=m.transmat_.tolist(),state_display_mapping=mapping,
  current_filtered=filtered,current_z=np.array(curr).tolist(),historical_mean=z.mean(0).tolist(),historical_var=np.maximum(z.var(0),.01).tolist(),
  random_walk_increment_var=incvar.tolist(),max_manual_filter_error=max(filter_errors),forbidden_clustering_calls=len(guard_calls),
  scaler_uses_current_month=False,fit_uses_future_observations=False,last_filter_observation=str(t))

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 raw=pd.read_csv(SOURCE);raw=raw[raw.alignment.eq('indicator_fixed_days')].copy()
 protocol=dict(training='previous36 months; country-specific zscore;6 independent sequences;8 features',
  initialization='All four parameter groups manually supplied; init_params empty; library KMeans patched to raise during every fit',
  seeds=SEEDS,selection='highest training likelihood only; fixed algorithm; no outcome-based tuning',
  current='forward filtering through origin; no future observations',horizons=[6,12],
  primary_evaluation='log density and standardized point error for observable8D macro vector',
  native_proxy_evaluation=['origin-frozen future forward-filter MAP state','origin-frozen future equal-prior emission MAP profile'],
  proxy_warning='These labels are derived from the fitted HMM, not independent observed true regimes. Compare only to baselines using that same proxy.',
  baselines=['unchanged current state for native proxies','last observed vector for point error','Gaussian random walk with past-only increment variance','historical diagonal Gaussian'],
  limitations=['Revised macro snapshots and assumed fixed publication lags','Retrospective previously examined periods','Local regime definitions change with origin','Overlapping horizons and short evaluation span'],
  model='GaussianHMM3 diagonal; n_iter150;tol1e-4;priors1.1;min_covar.01',API_calls=0)
 save(OUT/'protocol.json',protocol)
 fits=[]
 for s in sorted(raw.survey_period.unique()):
  if s<'2022-09':continue
  path=OUT/'fits'/f'{s}.json'
  if path.exists():f=json.loads(path.read_text())
  else:f=fit_origin(raw,pd.Period(s,freq='M'));save(path,f)
  fits.append(f);print('Independent fit',s,'seed',f['selected_seed'],flush=True)
 ledger=[];states=[];audits=[];numeric=[]
 lookup=raw.set_index(['country','survey_period'])
 for f in fits:
  t=pd.Period(f['survey_period'],freq='M');means=np.array(f['means']);var=np.array(f['variances']);trans=np.array(f['transition']);mapping={int(k):v for k,v in f['state_display_mapping'].items()}
  for i,c in enumerate(CS):
   alpha=np.array(f['current_filtered'][i]);current=np.array(f['current_z'][i]);mu=np.array(f['scaler_mean'][i]);sd=np.array(f['scaler_std'][i]);state=int(alpha.argmax())
   emcur=int(log_emission(current,means,var)[0].argmax())
   parts=[]
   for name in ['hicp','unemployment','deposit_rate']:
    z=means[state,FS.index(name)];level='relatively high' if z>.35 else 'relatively low' if z<-.35 else 'near its recent norm';parts.append(name.replace('_',' ')+': '+level)
   states.append(dict(country=c,survey_period=str(t),state=mapping[state],description='Macro profile based on the previous36 months: '+'; '.join(parts),
     **{f'p{mapping[k]}':float(alpha[k]) for k in range(3)}))
   for h in [6,12]:
    future=alpha@np.linalg.matrix_power(trans,h);future/=future.sum();pred=int(future.argmax());zmean=future@means
    observed=(c,str(t+h)) in lookup.index and bool(lookup.loc[(c,str(t+h)),'context_complete'])
    base=dict(country=c,survey_period=str(t),forecast_target_month=str(t+h),horizon_months=h,target_observed=observed,
       current_state=mapping[state],current_emission_profile=mapping[emcur],predicted_state=mapping[pred],**{f'p{mapping[k]}':float(future[k]) for k in range(3)})
    for j,name in enumerate(FS):base['forecast_'+name]=float(zmean[j]*sd[j]+mu[j])
    if observed:
     target=(lookup.loc[(c,str(t+h)),FS].to_numpy(float)-mu)/sd
     at=alpha.copy()
     for tt in pd.period_range(t+1,t+h,freq='M'):
      v=(lookup.loc[(c,str(tt)),FS].to_numpy(float)-mu)/sd;at=next_filter(at,v,means,var,trans)
     profile=int(log_emission(target,means,var)[0].argmax());proxy=int(at.argmax())
     loglik=float(logsumexp(np.log(np.maximum(future,1e-300))+log_emission(target,means,var)[0]))
     base.update(filtered_proxy_state=mapping[proxy],emission_proxy_state=mapping[profile],
       hmm_log_density=loglik,historical_gaussian_log_density=gaussian_score(target,np.array(f['historical_mean']),np.array(f['historical_var'])),
       random_walk_log_density=gaussian_score(target,current,h*np.array(f['random_walk_increment_var'])),
       hmm_standardized_squared_error=float(np.mean((zmean-target)**2)),persistence_standardized_squared_error=float(np.mean((current-target)**2)),
       historical_mean_standardized_squared_error=float(np.mean((np.array(f['historical_mean'])-target)**2)))
     for j,name in enumerate(FS):numeric.append(dict(country=c,survey_period=str(t),horizon_months=h,feature=name,
       actual=float(target[j]*sd[j]+mu[j]),predicted=float(zmean[j]*sd[j]+mu[j]),persistence=float(current[j]*sd[j]+mu[j]),
       hmm_z_error=float(zmean[j]-target[j]),persistence_z_error=float(current[j]-target[j])))
    ledger.append(base)
  selected=next(a for a in f['attempts'] if a['seed']==f['selected_seed'])
  audits.append(dict(survey_period=str(t),train_start=f['train_start'],train_end=f['train_end'],selected_seed=f['selected_seed'],
    training_log_likelihood=f['training_log_likelihood'],selected_iterations=selected['iterations'],selected_last_gain=selected['last_gain'],
    valid_initializations=sum('error' not in a for a in f['attempts']),forbidden_clustering_calls=f['forbidden_clustering_calls'],
    max_manual_filter_error=f['max_manual_filter_error'],training_rows=216,training_sequences=6))
 pd.DataFrame(ledger).to_csv(OUT/'forecast_ledger.csv',index=False)
 pd.DataFrame(states).to_csv(OUT/'current_states.csv',index=False)
 pd.DataFrame(audits).to_csv(OUT/'fit_audit.csv',index=False);pd.DataFrame(numeric).to_csv(OUT/'numeric_forecasts.csv',index=False)
 checks=[]
 def check(name,ok,detail=''):checks.append(dict(check=name,passed=bool(ok),detail=detail));assert ok,name
 check('all49_origins_fitted',len(fits)==49)
 check('no_KMeans_calls_any_fit',all(f['forbidden_clustering_calls']==0 for f in fits))
 check('no_default_parameter_initialization',all(f['init_params']=='' for f in fits))
 check('all_manual_filters_equal_library',max(f['max_manual_filter_error'] for f in fits)<1e-10)
 # Refit a fixed origin with arbitrary future mutations; compare all fitted outputs.
 t=pd.Period('2024-06',freq='M');changed=raw.copy();changed.loc[changed.survey_period>str(t),FS]=1e12
 a=fit_origin(raw,t);b=fit_origin(changed,t)
 check('future_macro_perturbation_leaves_fit_and_current_filter_unchanged',digest(a)==digest(b))
 check('training_ends_before_origin',all(f['train_end']<f['survey_period'] for f in fits))
 scored=pd.DataFrame(ledger).query('target_observed')
 check('same258_and222_observed_endpoints',scored.groupby('horizon_months').size().to_dict()=={6:258,12:222})
 pd.DataFrame(checks).to_csv(OUT/'checks.csv',index=False)
 save(OUT/'source_manifest.json',[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [SOURCE,Path(__file__)]])
 save(OUT/'library_initialization_source_audit.json',dict(source=inspect.getsource(GaussianHMM._init),init_params='',explicit_attributes=['startprob_','transmat_','means_','covars_']))
 print('Independent forecasts and checks complete',flush=True)

if __name__=='__main__':main()
