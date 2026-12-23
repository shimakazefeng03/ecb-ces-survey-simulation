import os
"""Score paired HMM replacements and refit the pre-existing calibration methods."""
from pathlib import Path
import hashlib, importlib.util, json
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import binomtest, wasserstein_distance

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve()
OUT=ROOT/'results/hmm_questionnaire_20261215'
PC=[f'p{k}' for k in range(1,6)]
PACKAGE=CODE_ROOT/'studies/04_regime_distribution/distribution_calibration'

def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str))
def readlines(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def score(g):
 p=g[PC].to_numpy(float);y=g.c3110.to_numpy(int);assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
 return dict(n=len(g),accuracy=float((p.argmax(1)+1==y).mean()),brier=float(((p-np.eye(5)[y-1])**2).sum(1).mean()),
   log_loss=float(-np.log(np.clip(p[np.arange(len(y)),y-1],1e-12,1)).mean()))

def build():
 old=pd.read_csv(ROOT/'results/legacy_lag_completion_20261107/all_eight_predictions.csv')
 co=pd.read_csv(ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/paired_evaluation_cohort.csv')
 ass=pd.read_csv(OUT/'assignments.csv');states=pd.read_csv(OUT/'current_hmm_states.csv')
 rawanswers=readlines(OUT/'answers.jsonl');answers={r['payload_hash']:r for r in rawanswers if r.get('probs') is not None and not r.get('error')}
 req=readlines(OUT/'requests.jsonl');assert {r['payload_hash'] for r in req}<=answers.keys(),'Incomplete inference'
 oldidx=old.set_index(['condition','row_id']);new=[]
 for a in ass.to_dict('records'):
  original=oldidx.loc[(a['original_condition'],a['row_id'])]
  for method in ['kmeans','hmm']:
   if a['prompt_changed']:
    resp=answers[a[method+'_payload_hash']];v=np.array([float(resp['probs'][str(k)]) for k in range(1,6)]);v=v/v.sum()
    source='fresh_paired'
   else:v=original[PC].to_numpy(float);source='original_shared_identical_payload'
   new.append(dict(condition=a['original_condition']+'__'+method,original_condition=a['original_condition'],representation=method,
    row_id=a['row_id'],country=original.country,survey_period=original.survey_period,c3110=original.c3110,
    source=source,alignment=a['alignment'],prompt_changed=a['prompt_changed'],**dict(zip(PC,v))))
 combined=pd.concat([old.assign(original_condition=old.condition,representation='historical',source='frozen_original'),pd.DataFrame(new)],ignore_index=True)
 combined=combined.merge(co[['row_id','c3110_history1_value']],on='row_id',validate='many_to_one')
 combined['answer_changed_from_previous']=np.where(combined.c3110_history1_value.notna(),
    np.where(combined.c3110!=combined.c3110_history1_value,'changed','stable'),'no_previous_answer')
 mapping=ass[['original_condition','alignment']].drop_duplicates().set_index('original_condition').alignment.to_dict()
 combined['alignment']=combined.original_condition.map(mapping).fillna(combined.alignment)
 combined=combined.merge(states[['alignment','country','survey_period','hmm_changed_since_prior_context','kmeans_changed_since_prior_context']],
   on=['alignment','country','survey_period'],how='left',validate='many_to_one')
 combined.to_csv(OUT/'all_predictions.csv',index=False)
 checks=[]
 def check(name,ok):checks.append(dict(check=name,passed=bool(ok)));assert ok,name
 check('sixteen_conditions_each2940',combined.groupby('condition').size().eq(2940).all() and combined.condition.nunique()==16)
 check('all_probabilities_finite_normalized',np.isfinite(combined[PC].to_numpy()).all() and np.allclose(combined[PC].sum(1),1))
 check('all_unique_payloads_complete',len(answers)==len(req))
 check('all_returned_models_exact_requested',all(r['model']=='claude-haiku-5-5' for r in answers.values()))
 check('identical_prompt_pairs_have_identical_probs',all(np.array_equal(g[g.representation=='kmeans'][PC].to_numpy(),g[g.representation=='hmm'][PC].to_numpy()) for _,g in combined[(combined.representation!='historical')&(~combined.prompt_changed.fillna(True))].groupby('original_condition')))
 for m in json.loads((OUT/'source_manifest.json').read_text()):check('source_unchanged:'+m['path'],hashlib.sha256((ROOT/m['path']).read_bytes()).hexdigest()==m['sha256'])
 pd.DataFrame(checks).to_csv(OUT/'quality_checks.csv',index=False)
 usage=dict(unique_successful_calls=len(answers),total_attempts=len(rawanswers),input_tokens=sum(r['in_tok'] for r in rawanswers if 'in_tok' in r),output_tokens=sum(r['out_tok'] for r in rawanswers if 'out_tok' in r),probability_sums_min=min(r['raw_probability_sum'] for r in answers.values()),probability_sums_max=max(r['raw_probability_sum'] for r in answers.values()))
 dump(OUT/'usage.json',usage)
 return combined

def tables(d,prefix):
 rows=[]
 for split,g in [('all49',d),('evaluation25',d[d.survey_period>='2024-09'])]:
  for cond,gg in g.groupby('condition'):rows.append(dict(split=split,condition=cond,**score(gg)))
 pd.DataFrame(rows).to_csv(OUT/(prefix+'_summary.csv'),index=False)
 for cols,name in [(['country'],'country'),(['survey_period'],'month'),(['answer_changed_from_previous'],'answer_transitions'),(['hmm_changed_since_prior_context'],'hmm_transitions'),(['kmeans_changed_since_prior_context'],'kmeans_transitions')]:
  rows=[]
  for key,g in d.groupby(['condition']+cols,dropna=False):
   rows.append(dict(zip(['condition']+cols,key),**score(g)))
  pd.DataFrame(rows).to_csv(OUT/(prefix+'_'+name+'.csv'),index=False)

def paired(d,design='raw'):
 # Month-block bootstrap preserves common macro shocks across all countries/persons.
 rng=np.random.default_rng(20261215);rows=[]
 splits=[('all49',d),('evaluation25',d[d.survey_period>='2024-09'])] if design=='raw' else [('evaluation25',d)]
 for split,data in splits:
  for arm,g in data[data.condition.str.contains('__')].groupby('original_condition'):
   k=g[g.representation=='kmeans'].set_index('row_id');h=g[g.representation=='hmm'].set_index('row_id').loc[k.index]
   assert np.array_equal(k.c3110.to_numpy(),h.c3110.to_numpy())
   y=k.c3110.to_numpy(int);kp=k[PC].to_numpy();hp=h[PC].to_numpy();kc=kp.argmax(1)+1==y;hc=hp.argmax(1)+1==y
   wins=int((hc&~kc).sum());losses=int((kc&~hc).sum());a=hc.astype(float)-kc
   bb=((hp-np.eye(5)[y-1])**2).sum(1)-((kp-np.eye(5)[y-1])**2).sum(1)
   blocks=pd.DataFrame(dict(month=k.survey_period.to_numpy(),acc=a,brier=bb)).groupby('month')[['acc','brier']].agg(['sum','count'])
   idx=rng.integers(len(blocks),size=(4000,len(blocks)));sums=blocks[('acc','sum')].to_numpy();ns=blocks[('acc','count')].to_numpy()
   boot=sums[idx].sum(1)/ns[idx].sum(1);low,high=np.quantile(boot,[.025,.975])
   rows.append(dict(design=design,split=split,condition=arm,n=len(k),kmeans_accuracy=float(kc.mean()),hmm_accuracy=float(hc.mean()),delta_accuracy_pp=float(a.mean()*100),
    month_bootstrap_low_pp=float(low*100),month_bootstrap_high_pp=float(high*100),hmm_wins=wins,hmm_losses=losses,
    mcnemar_exact_p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,brier_delta_hmm_minus_kmeans=float(bb.mean())))
 result=pd.DataFrame(rows)
 # Holm correction within each four-arm family. Calibrators remain exploratory.
 for _,g in result.groupby('split'):
  ids=g.sort_values('mcnemar_exact_p').index;adjusted=np.maximum.accumulate([min(1,result.loc[i,'mcnemar_exact_p']*(len(ids)-j)) for j,i in enumerate(ids)])
  result.loc[ids,'holm_p_four_arms']=adjusted
 result.to_csv(OUT/('paired_'+design+'.csv'),index=False)
 return result

def distribution(d):
 rows=[]
 for key,g in d.groupby(['design','method','condition']):
  p=np.bincount(g.c3110.to_numpy(int),minlength=6)[1:]/len(g);q=g[PC].to_numpy().mean(0);q/=q.sum();mid=(p+q)/2;x=np.arange(1.,6.)
  def moments(v):
   mu=(v*x).sum();var=(v*(x-mu)**2).sum()
   return np.array([mu,var,(v*(x-mu)**3).sum()/var**1.5 if var>0 else np.nan,(v*(x-mu)**4).sum()/var**2-3 if var>0 else np.nan])
  diff=moments(q)-moments(p)
  rows.append(dict(zip(['design','method','condition'],key),**score(g),pooled_jsd=float(.5*(rel_entr(p,mid).sum()+rel_entr(q,mid).sum())),
   pooled_kl_obs_pred=float(rel_entr(p,np.clip(q,1e-12,1)).sum()),pooled_wasserstein1=float(wasserstein_distance(x,x,p,q)),
   mean_error=diff[0],variance_error=diff[1],skewness_error=diff[2],excess_kurtosis_error=diff[3]))
 pd.DataFrame(rows).to_csv(OUT/'calibrated_distribution_metrics.csv',index=False)

def calibrate(d):
 spec=importlib.util.spec_from_file_location('frozen_calibration',PACKAGE/'scripts/calibrate_distributions_20261208.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 # Refit all 16 cells in the SAME environment to avoid library-version differences.
 summaries=[];preds=[];params=[]
 for method in m.METHODS:
  name=method().name;dest=OUT/'calibration_cache'/f'{name}.csv';dest.parent.mkdir(exist_ok=True)
  if dest.exists():res=pd.read_csv(dest)
  else:
   f,par=m.calibrate_fixed(d,method);e=m.calibrate_expanding(d,method);params.extend(par)
   res=pd.concat([f.assign(design='fixed',method=name),e.assign(design='expanding',method=name)],ignore_index=True);res.to_csv(dest,index=False)
   dump(OUT/'calibration_cache'/f'{name}_fixed_parameters.json',par)
  preds.append(res)
  for key,g in res.groupby(['design','condition']):summaries.append(dict(design=key[0],condition=key[1],method=name,**score(g)))
  for design in ['fixed','expanding']:paired(res[res.design==design],design+'_'+name.replace('+','_'))
  print('Calibrated',name,flush=True)
 allpred=pd.concat(preds,ignore_index=True);allpred.to_csv(OUT/'calibrated_predictions.csv',index=False)
 pd.DataFrame(summaries).to_csv(OUT/'calibrated_summary.csv',index=False);distribution(allpred)
 audits=[]
 for design in ['fixed','expanding']:
  for month in sorted(d[d.survey_period>='2024-09'].survey_period.unique()):
   cutoff='2024-09' if design=='fixed' else month;tr=d[d.survey_period<cutoff]
   assert tr.survey_period.max()<month
   audits.append(dict(design=design,evaluation_month=month,fit_last=tr.survey_period.max(),fit_rows_per_condition=int(len(tr)/16)))
 pd.DataFrame(audits).to_csv(OUT/'calibration_training_audit.csv',index=False)

def main():
 d=build();tables(d,'raw');paired(d);print('Raw paired evaluation complete',flush=True);calibrate(d)
 print('ALL EVALUATIONS COMPLETE',flush=True)

if __name__=='__main__':main()
