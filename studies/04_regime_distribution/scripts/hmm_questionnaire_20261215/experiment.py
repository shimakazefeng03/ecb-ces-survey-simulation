import os
"""Paired replacement of current KMeans descriptions by past-only HMM descriptions.

Four lag x history cells, frozen cohort. Identical prompts share original responses;
changed prompts receive BOTH fresh KMeans and HMM responses to control run drift.
No current questionnaire labels enter model fitting or prompts.
"""
from pathlib import Path
import argparse, asyncio, hashlib, importlib.util, json, logging, os, time, warnings
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from hmmlearn.hmm import GaussianHMM

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve()
OUT=ROOT/'results/hmm_questionnaire_20261215'
HP=ROOT/'experiments/indicator_lag_v2_20261107'
NP=ROOT/'experiments/indicator_lag_no_history_20261107'
LP=ROOT/'experiments/legacy_lag_completion_20261107'
CS=['BE','DE','ES','FR','IT','NL']
FS=['hicp','deposit_rate','unemployment','food_hicp','energy_index','nominal_gdp','government_debt','household_income']
ARMS={
 'legacy_raw_regime_no_history':('old_lag',False,'legacy_raw_no_history'),
 'legacy_raw_regime_history':('old_lag',True,'old_lag_raw_history'),
 'no_history_raw_macro_regime':('indicator_fixed_days',False,'no_history_raw_macro'),
 'indicator_lag_raw_history_regime':('indicator_fixed_days',True,'indicator_lag_raw_history')}
SCHEMA={'type':'object','properties':{'probs':{'type':'object','properties':{str(k):{'type':'number'} for k in range(1,6)},'required':[str(k) for k in range(1,6)],'additionalProperties':False}},'required':['probs'],'additionalProperties':False}
logging.getLogger('hmmlearn').setLevel(logging.ERROR)

def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str))
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def config(history):
 return json.loads(((HP if history else NP)/'prepared/config.json').read_text())
def payload(prompt,history):
 c=config(history)
 return dict(model=c['model'],max_tokens=c['max_tokens'],system=c['system'],messages=[dict(role='user',content=prompt)],
   output_config=dict(effort=c['effort'],format=dict(type='json_schema',schema=SCHEMA)),betas=c['betas'],fallbacks=c['fallbacks'])
def description(center):
 parts=[]
 for f in ['hicp','unemployment','deposit_rate']:
  v=center[FS.index(f)];level='relatively high' if v>.35 else 'relatively low' if v<-.35 else 'near its recent norm'
  parts.append(f'{f.replace("_"," ")}: {level}')
 return ('Macro profile based on the previous 36 months: '+'; '.join(parts)+'. '
 "This is a descriptive cluster relative to each country's past, not a forecast or an official recession label.")

def fit_origin(raw,alignment,t):
 tr=raw[raw.survey_period.between(str(t-36),str(t-1))].sort_values(['country','survey_period'])
 now=raw[raw.survey_period.eq(str(t))].set_index('country').reindex(CS)
 assert len(tr)==216 and (tr.groupby('country').size()==36).all()
 assert tr.survey_period.max()<str(t) and tr[FS].notna().all().all() and now[FS].notna().all().all()
 assert tr.survey_cutoff_date.max()<now.survey_cutoff_date.min()
 loc=[];scale=[];zs=[]
 for c in CS:
  a=tr[tr.country.eq(c)][FS].to_numpy(float);mu=a.mean(0);sd=a.std(0);sd[sd<1e-10]=1
  loc.append(mu);scale.append(sd);zs.append((a-mu)/sd)
 z=np.vstack(zs);km=KMeans(n_clusters=3,n_init=20,random_state=42).fit(z)
 centers=km.cluster_centers_[sorted(range(3),key=lambda k:tuple(km.cluster_centers_[k,[0,2,1]]))]
 def assign(a):return ((np.atleast_2d(a)[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)
 fits=[];seedaudit=[]
 for seed in [42,1729,2026]:
  m=GaussianHMM(n_components=3,covariance_type='diag',n_iter=150,tol=1e-4,min_covar=.01,transmat_prior=1.1,startprob_prior=1.1,random_state=seed,init_params='st')
  m.means_=centers.copy();m.covars_=np.vstack([np.maximum(z[assign(z)==k].var(0),.05) for k in range(3)])
  try:
   with warnings.catch_warnings():warnings.simplefilter('ignore');m.fit(z,lengths=[36]*6)
   ll=m.score(z,lengths=[36]*6)
   assert np.isfinite(ll) and np.isfinite(m.covars_).all()
   fits.append((ll,seed,m));seedaudit.append(dict(seed=seed,training_log_likelihood=ll))
  except (ValueError,FloatingPointError,AssertionError) as ex:seedaudit.append(dict(seed=seed,error=type(ex).__name__))
 assert fits,'No valid HMM fit'
 ll,seed,m=max(fits,key=lambda x:x[0]);order=sorted(range(3),key=lambda k:tuple(m.means_[k,[0,2,1]]));mapping={k:i+1 for i,k in enumerate(order)}
 rows=[]
 for i,c in enumerate(CS):
  current=(now.loc[c,FS].to_numpy(float)-loc[i])/scale[i]
  past=m.predict_proba(zs[i])[-1]
  # Last observation posterior equals forward filtering; no observations after t.
  alpha=m.predict_proba(np.vstack([zs[i],current]))[-1];state=int(alpha.argmax())
  rows.append(dict(alignment=alignment,country=c,survey_period=str(t),hmm_state=mapping[state],
   hmm_description=description(m.means_[state]),kmeans_description=description(centers[assign(current)[0]]),
   hmm_changed_since_prior_context=bool(state!=past.argmax()),
   kmeans_changed_since_prior_context=bool(assign(current)[0]!=assign(zs[i][-1])[0]),
   **{f'filtered_p{mapping[k]}':float(alpha[k]) for k in range(3)}))
 params=dict(alignment=alignment,survey_period=str(t),train_start=str(t-36),train_end=str(t-1),
   scaler_fit_rows=216,current_month_in_scaler_fit=False,last_observation_used=str(t),
   independent_sequence_lengths=[36]*6,selected_seed=seed,training_log_likelihood=ll,
   seeds=seedaudit,iterations=m.monitor_.iter,means=m.means_.tolist(),variances=np.diagonal(m.covars_,axis1=1,axis2=2).tolist(),
   transition=m.transmat_.tolist(),start=m.startprob_.tolist(),state_display_mapping=mapping,
   scaler_country_order=CS,scaler_mean=np.array(loc).tolist(),scaler_std=np.array(scale).tolist())
 return rows,params

def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 cohort=pd.read_csv(HP/'expanded_prepared/paired_evaluation_cohort.csv',dtype={'a0010':str})
 assert len(cohort)==2940 and cohort.row_id.is_unique
 raw=pd.read_csv(HP/'expanded_prepared/macro_context_by_country_month.csv')
 months=sorted(cohort.survey_period.unique());states=[];fits=[]
 for alignment in ['old_lag','indicator_fixed_days']:
  rr=raw[raw.alignment.eq(alignment)].copy()
  for j,s in enumerate(months):
   dest=OUT/'fits'/f'{alignment}_{s}.json'
   if dest.exists():v=json.loads(dest.read_text());rows,params=v['states'],v['fit']
   else:
    rows,params=fit_origin(rr,alignment,pd.Period(s,freq='M'));dump(dest,dict(states=rows,fit=params))
   states.extend(rows);fits.append(params)
   if (j+1)%10==0:print('HMM fits',alignment,j+1,'/',len(months),flush=True)
 sf=pd.DataFrame(states);sf.to_csv(OUT/'current_hmm_states.csv',index=False)
 # Explicit future perturbation: neither scalers, fit, nor current filtering can change.
 for alignment in ['old_lag','indicator_fixed_days']:
  rr=raw[raw.alignment.eq(alignment)].copy();t=pd.Period('2024-06',freq='M')
  a,ap=fit_origin(rr,alignment,t);rr.loc[rr.survey_period>str(t),FS]=1e12
  b,bp=fit_origin(rr,alignment,t);assert digest([a,ap])==digest([b,bp])
 sources=[HP/'expanded_prepared/requests.jsonl',NP/'prepared/requests.jsonl',LP/'prepared/requests.jsonl']
 original={}
 for src in sources:
  for r in lines(src):
   if r['condition'] in ARMS:original[(r['condition'],r['row_id'])]=r
 assert len(original)==11760
 oldstates={}
 for alignment,path in [('old_lag',LP/'prepared/legacy_regime_contexts.csv'),('indicator_fixed_days',HP/'prepared/regime_context.csv')]:
  d=pd.read_csv(path)
  for r in d.to_dict('records'):oldstates[(alignment,r['country'],r['survey_period'])]=r
 contexts=sf.set_index(['alignment','country','survey_period']);co=cohort.set_index('row_id')
 assignments=[];requests={};counts=[]
 for arm,(alignment,history,control) in ARMS.items():
  changes=0
  for rid,row in co.iterrows():
   src=original[(arm,rid)];key=alignment,row.country,row.survey_period;st=contexts.loc[key];old=oldstates[key]['regime_description']
   assert old==st.kmeans_description,'Original KMeans reconstruction mismatch'
   assert src['prompt'].count(old)==1
   hp=src['prompt'].replace(old,st.hmm_description);changed=hp!=src['prompt'];changes+=changed
   entry=dict(row_id=rid,original_condition=arm,alignment=alignment,history=history,no_regime_control=control,
     original_request_hash=src['request_hash'],prompt_changed=changed)
   for method,prompt in [('kmeans',src['prompt']),('hmm',hp)]:
    pay=payload(prompt,history);h=digest(pay);entry[method+'_payload_hash']=h
    if changed:requests[h]=dict(payload_hash=h,payload=pay)
   assignments.append(entry)
  counts.append(dict(condition=arm,rows=len(cohort),changed_prompt_rows=changes,unchanged_prompt_rows=len(cohort)-changes))
 pd.DataFrame(assignments).to_csv(OUT/'assignments.csv',index=False)
 pd.DataFrame(counts).to_csv(OUT/'prompt_changes.csv',index=False)
 with (OUT/'requests.jsonl').open('w') as f:
  for r in requests.values():f.write(json.dumps(r,ensure_ascii=False)+'\n')
 paths=[Path(__file__),*sources,HP/'expanded_prepared/paired_evaluation_cohort.csv',HP/'expanded_prepared/macro_context_by_country_month.csv',HP/'prepared/config.json',NP/'prepared/config.json']
 dump(OUT/'source_manifest.json',[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])
 plan=dict(cohort_rows=2940,months=49,countries=CS,conditions=counts,unique_fresh_API_inputs=len(requests),
   questionnaire_target='c3110 current answer about expectations 12 months ahead; not realized finances',
   HMM_input='current filtered state emission profile; no future forecast',training='previous36 months;6 independent country sequences;3 seeds selected by training likelihood only',
   design='Identical input pairs share original cached response; changed inputs get fresh contemporaneous KMeans and HMM responses. No questionnaire scores used to choose HMM.',
   calibration_split='2022-09..2024-08 fit;2024-09..2026-09 evaluate. Also expanding strictly earlier survey months.',
   limitations=['Retrospective, previously examined sample; revised macro snapshots and assumed release lags.',
    'Legacy quarter-minus-one input not certified public at historical survey cutoff.',
    'A single LLM response per unique payload; unchanged prompt pairs share frozen responses.'],future_perturbation_checks_passed=2)
 dump(OUT/'protocol.json',plan);print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)

async def infer(limit,concurrency):
 from anthropic import AsyncAnthropic,APIError
 req=lines(OUT/'requests.jsonl');cache=OUT/'answers.jsonl';records=lines(cache) if cache.exists() else []
 good={r['payload_hash'] for r in records if r.get('probs') is not None and not r.get('error')}
 todo=[r for r in req if r['payload_hash'] not in good]
 if limit:todo=todo[:limit]
 key=os.environ.get('ANTHROPIC_API_KEY') or (Path.home()/'.config/ecb-ces/anthropic_api_key').read_text().strip()
 client=AsyncAnthropic(api_key=key,max_retries=0,timeout=90);queue=asyncio.Queue()
 for r in todo:queue.put_nowait(r)
 fatal=asyncio.Event();count=0;errors=0;started=time.time()
 print('Pending',len(todo),'of',len(req),'cached',len(good),'concurrency',concurrency,flush=True)
 async def ask(r):
  for attempt in range(5):
   try:
    response=await client.beta.messages.create(**r['payload'])
    base=dict(payload_hash=r['payload_hash'],model=response.model,stop_reason=response.stop_reason,in_tok=response.usage.input_tokens,out_tok=response.usage.output_tokens)
    if response.model!=r['payload']['model']:fatal.set();return dict(base,error='returned_model_mismatch')
    assert response.stop_reason=='end_turn'
    probs=json.loads(next(b.text for b in response.content if b.type=='text'))['probs'];v=np.array([float(probs[str(k)]) for k in range(1,6)])
    assert np.isfinite(v).all() and (v>=0).all() and (v<=1).all() and v.sum()>0
    return dict(base,probs=probs,raw_probability_sum=float(v.sum()))
   except APIError as ex:
    status=getattr(ex,'status_code',None)
    if status in (400,401,402,403,404):fatal.set()
    if fatal.is_set() or attempt==4:
     # Do not serialize exception bodies or credential-bearing requests.
     return dict(payload_hash=r['payload_hash'],error=type(ex).__name__,status_code=status)
    await asyncio.sleep(min(2**attempt+1,20))
   except Exception as ex:return dict(payload_hash=r['payload_hash'],error=type(ex).__name__)
 try:
  with cache.open('a') as f:
   async def worker():
    nonlocal count,errors
    while not queue.empty() and not fatal.is_set():
     r=queue.get_nowait();answer=await ask(r);f.write(json.dumps(answer)+'\n');f.flush()
     count+=1;errors+=bool(answer.get('error'))
     if count%100==0 or count==len(todo) or fatal.is_set():print('Completed',count,'/',len(todo),'errors',errors,'seconds',round(time.time()-started),flush=True)
   await asyncio.gather(*(worker() for _ in range(concurrency)))
 finally:await client.close()
 records=lines(cache);good={r['payload_hash'] for r in records if r.get('probs') is not None and not r.get('error')}
 dump(OUT/'inference_status.json',dict(expected=len(req),successful=len(set(r['payload_hash'] for r in req)&good),fatal=fatal.is_set(),
   calls_this_run=count,errors_this_run=int(errors)))
 if fatal.is_set():raise RuntimeError('API fatal status; see inference_status.json; no substitute model used')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','infer']);p.add_argument('--limit',type=int,default=0);p.add_argument('--concurrency',type=int,default=16);a=p.parse_args()
 if a.action=='prepare':prepare()
 else:asyncio.run(infer(a.limit,a.concurrency))
