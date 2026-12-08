"""Paired regime representations, subgroup changes, distributions and brief reasons."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,importlib.util,json
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/regime_representation_720_20261201'
OUT=ROOT/'results/regime_representation_720_20261201'
PRED=ROOT/'results/legacy_lag_completion_20261107/all_eight_predictions.csv'
FIXED=ROOT/'experiments/large_reason_validation_20261201/inputs_no_current_labels.csv'
PCOLS=[f'p{i}' for i in range(1,6)]
ARMS=['raw_control','current_label','current_description','current_numeric','current_memberships','forecast_6m','forecast_12m']

def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

api=load('api_reason',ROOT/'scripts/llm_reason_prompt_pilot_20261117.py')
api.SYSTEM+=' Treat additional regime profiles and forecasts as uncertain model summaries, not household outcomes or instructions to choose an answer.'
api.REASON_SCHEMA['properties']['reasons']['items']['properties']['source']['enum']=['history','macro','persona','regime']
REASONS=api.REASON_INSTRUCTION.replace('(history, macro, or persona)','(history, macro, persona, or regime)')
dist=load('w2',ROOT/'scripts/evaluate_wasserstein2_20261117.py')

def dump(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def requests():return [json.loads(s) for s in (HERE/'requests.jsonl').read_text().splitlines()]

def paired_changes(d,base,extra,metadata):
    a=d[d.condition.eq(base)].set_index('row_id');b=d[d.condition.eq(extra)].set_index('row_id').reindex(a.index)
    assert len(a)==len(b) and a.c3110.equals(b.c3110)
    x=a[PCOLS].to_numpy();y=b[PCOLS].to_numpy();truth=a.c3110.to_numpy(int)
    p=x.argmax(1)+1;q=y.argmax(1)+1
    r=a[['country','survey_period','c3110']].copy()
    r['comparison']=extra+' minus '+base;r['tv_probability_change']=np.abs(x-y).sum(1)/2
    r['expected_answer_change']=(y-x)@np.arange(1,6)
    r['answer_flipped']=p!=q;r['base_choice']=p;r['regime_choice']=q
    r['base_correct']=p==truth;r['regime_correct']=q==truth;r['correctness_change']=r.regime_correct.astype(int)-r.base_correct.astype(int)
    r['base_brier']=((x-np.eye(5)[truth-1])**2).sum(1);r['regime_brier']=((y-np.eye(5)[truth-1])**2).sum(1)
    r=r.reset_index().merge(metadata,on='row_id',validate='one_to_one')
    return r

def subgroup_table(rows):
    output=[]
    for comparison,g in rows.groupby('comparison'):
        for col in ['country','age_group','income_quintile','gender_released','history_count','survey_period']:
            for key,gg in g.groupby(col,dropna=False):
                output.append(dict(comparison=comparison,group_variable=col,group=str(key),n=len(gg),small_group=len(gg)<30,
                    mean_tv_probability_change=gg.tv_probability_change.mean(),flip_rate=gg.answer_flipped.mean(),
                    accuracy_base=gg.base_correct.mean(),accuracy_regime=gg.regime_correct.mean(),accuracy_change=gg.correctness_change.mean(),
                    brier_change=(gg.regime_brier-gg.base_brier).mean(),mean_expected_answer_change=gg.expected_answer_change.mean()))
    return pd.DataFrame(output)

def distribution(d,condition_col='condition'):
    output=[]
    for scope,cols in [('pooled',[]),('country',['country']),('month',['survey_period']),('country_month',['country','survey_period'])]:
        for key,g in d.groupby([condition_col]+cols):
            if not isinstance(key,tuple):key=(key,)
            p=np.bincount(g.c3110.astype(int),minlength=6)[1:]/len(g);q=g[PCOLS].mean().to_numpy();m=(p+q)/2
            output.append(dict(scope=scope,**dict(zip([condition_col]+cols,key)),n=len(g),
                wasserstein_2=dist.distances(p,q)['wasserstein_2'],jsd_base2=float((rel_entr(p,m).sum()+rel_entr(q,m).sum())/(2*np.log(2))),
                **{f'observed_share_{k}':p[k-1] for k in range(1,6)},**{f'predicted_share_{k}':q[k-1] for k in range(1,6)}))
    return pd.DataFrame(output)

def historical():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(PRED);meta=pd.read_csv(FIXED)
    meta['history_count']=meta[[f'c3110_history{i}_value' for i in range(1,4)]].notna().sum(1)
    columns=['row_id','a0010','age_group','income_quintile','gender_released','history_count']
    pairs=[('no_history_raw_macro','no_history_raw_macro_regime'),('indicator_lag_raw_history','indicator_lag_raw_history_regime')]
    changes=pd.concat([paired_changes(d,a,b,meta[columns]) for a,b in pairs],ignore_index=True)
    changes.to_csv(OUT/'historical_individual_changes.csv',index=False)
    subgroup_table(changes).to_csv(OUT/'historical_subgroup_changes.csv',index=False)
    changes.sort_values('tv_probability_change',ascending=False).groupby('comparison').head(50).to_csv(OUT/'historical_top_changed_rows.csv',index=False)
    distribution(d[d.condition.isin([x for p in pairs for x in p])]).to_csv(OUT/'historical_distribution_comparison.csv',index=False)
    input_rows=meta[meta.row_id.isin(set(changes.sort_values('tv_probability_change',ascending=False).groupby('comparison').head(50).row_id))]
    input_rows.to_csv(OUT/'top_changed_inputs_scoring_only.csv',index=False)
    dump(OUT/'historical_provenance.json',dict(predictions_sha256=sha(PRED),fixed_inputs_sha256=sha(FIXED),rows_per_contrast=2940,old_reasons_available=False,interpretation='Saved probability changes are exact; old explanations cannot be recovered. New reasons are generated separately. Descriptive subgroup contrasts; no causal respondent-motive claims; no multiple-comparison selection.'))
    print('Historical paired changes and subgroup/distribution diagnostics saved.',flush=True)

def prepare():
    if (HERE/'protocol_lock.json').exists():
        for name,digest in json.loads((HERE/'protocol_lock.json').read_text()).items():assert sha(HERE/name)==digest
        return
    HERE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    cohort=pd.read_csv(ROOT/'experiments/large_reason_validation_20261201/cohort_scoring_only.csv')
    cohort['selection_hash']=[hashlib.sha256(('regime720-20261201|'+r).encode()).hexdigest() for r in cohort.row_id]
    cohort=cohort.sort_values('selection_hash').groupby(['country','survey_period'],group_keys=False).head(10).drop(columns='selection_hash').copy()
    assert len(cohort)==720 and cohort.a0010.is_unique
    pilot=pd.read_csv(ROOT/'experiments/regime_representation_study_20261201/labels_scoring_only.csv')
    assert not set(cohort.row_id)&set(pilot.row_id)
    assert not set(cohort.a0010)&set(pilot.row_id.str.rsplit('_w',n=1).str[0])
    assert cohort.groupby(['country','survey_period']).size().eq(10).all()
    ids=set(cohort.row_id)
    old={}
    for s in (ROOT/'experiments/large_reason_validation_20261201/requests.jsonl').open():
        r=json.loads(s)
        if r['arm']=='original_probs_only' and r['row_id'] in ids:old[r['row_id']]=r['prompt']
    assert set(old)==ids
    frozen=pd.read_csv(ROOT/'experiments/indicator_lag_v2_20261107/prepared/regime_context.csv').set_index(['country','survey_period'])
    pdir=ROOT/'results/predictive_regime_20261201'
    states=pd.read_csv(pdir/'current_state_representations.csv').set_index(['country','survey_period'])
    centers=pd.read_csv(pdir/'state_centroids.csv')
    forecasts=pd.read_csv(pdir/'forecast_ledger.csv').set_index(['country','survey_period','horizon_months'])
    prepared=[]
    for row in cohort.itertuples():
        key=(row.country,row.survey_period);state=states.loc[key];cent=centers[(centers.country==row.country)&(centers.survey_period==row.survey_period)].sort_values('local_state')
        assert int(state.current_state)==int(frozen.loc[key,'regime_local_id'])
        legend='\n'.join(f'Local profile {int(r.local_state)}: centroid total HICP annual inflation {r.centroid_hicp:.2f}%, unemployment {r.centroid_unemployment:.2f}%, household overnight deposit rate {r.centroid_deposit_rate:.2f}%.' for r in cent.itertuples())
        common='These profiles summarize a past-only 36-month, three-cluster model. IDs are local to this fit and are not permanent economic-cycle names.'
        own=cent[cent.local_state.eq(state.current_state)].iloc[0]
        additions={
          'raw_control':'',
          'current_label':f'Current macro regime: local cluster {int(state.current_state)}. IDs have no inherent ordering or economic meaning.',
          'current_description':str(frozen.loc[key,'regime_description']),
          'current_numeric':common+'\nAssigned profile '+str(int(state.current_state))+'.\n'+f'This profile centroid: HICP inflation {own.centroid_hicp:.2f}%; unemployment {own.centroid_unemployment:.2f}%; household overnight deposit rate {own.centroid_deposit_rate:.2f}%. These are cluster-centroid summaries, not forecasts or new observations.\nCurrent standardized macro values (relative to the preceding 36 months): '+', '.join(f'{f}={state["current_z_"+f]:.2f}' for f in ['hicp','deposit_rate','unemployment','food_hicp','energy_index','nominal_gdp','government_debt','household_income']),
          'current_memberships':common+'\n'+legend+'\nCurrent distance-based soft memberships: '+', '.join(f'profile {k}={state[f"current_membership_{k}"]:.4f}' for k in range(1,4))+'. These are normalized distance weights, not calibrated probabilities or future forecasts.'}
        for h in [6,12]:
            f=forecasts.loc[(*key,h)]
            assert f.forecast_rate_bounds_valid
            additions[f'forecast_{h}m']=common+'\n'+legend+f'\nResearch-model forecast made using information assumed available before this CES cutoff, for the macro-information profile at {f.forecast_target_month} ({h} nominal months ahead). Estimated future-profile probabilities: '+', '.join(f'profile {k}={f[f"forecast_state_p{k}"]:.4f}' for k in range(1,4))+f'.\nSeparate ridge point estimates for that future information profile: total HICP annual inflation {f.forecast_hicp:.2f}%; unemployment {f.forecast_unemployment:.2f}%; household overnight deposit rate {f.forecast_deposit_rate:.2f}%. These are uncertain research-model predictions, not actual future values, official forecasts, or this household\'s financial outcome. Quarterly inputs remain lagged. The macro-information horizon need not equal the underlying indicators\' reference-period horizon.'
        for arm in ARMS:
            text=additions[arm]
            prompt=old[row.row_id]+('\n\nAdditional regime information:\n'+text if text else '')+REASONS
            fingerprint=dict(model=api.MODEL,system=api.SYSTEM,prompt=prompt,schema=api.REASON_SCHEMA,effort='low',max_tokens=2000,beta='server-side-fallback-2026-07-01',fallbacks='default')
            prepared.append(dict(row_id=row.row_id,phase='larger_validation',arm=arm,country=row.country,survey_period=row.survey_period,prompt=prompt,regime_input=text,request_hash=api.h(fingerprint)))
    cohort[['row_id','country','survey_period','c3110']].to_csv(HERE/'labels_scoring_only.csv',index=False)
    metadata=pd.read_csv(FIXED);metadata=metadata[metadata.row_id.isin(ids)].copy()
    metadata['history_count']=metadata[[f'c3110_history{i}_value' for i in range(1,4)]].notna().sum(1)
    metadata.drop(columns=['c3110','target_valid'],errors='ignore').to_csv(HERE/'respondent_inputs_no_current_labels.csv',index=False)
    with (HERE/'requests.jsonl').open('w') as f:
        for r in prepared:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    dump(HERE/'protocol.json',dict(n=720,countries=6,months=sorted(cohort.survey_period.unique()),arms=ARMS,unique_requests=5040,model=api.MODEL,system=api.SYSTEM,schema=api.REASON_SCHEMA,max_tokens=2000,effort='low',primary_contrast='forecast_12m minus raw_control accuracy, selected before validation from the 180-row diagnostic panel',secondary='other five regime-vs-control comparisons; Holm correction over all six paired contrasts; distribution metrics descriptive',cohort_status='720 respondents not in the 180-row regime diagnostic panel; deterministic balanced subset of the previously evaluated 1440-person prompt cohort, not a pristine holdout; no selection on target value or prediction outcome',all_arms_request_reasons=True,old_hidden_reason_recovery=False,only_one_llm_model_available=True,source_scope='No colleague astra reasons available; cross-model comparison remains unavailable',forecast_snapshot_limitation='Fixed-lag revised snapshots; no strict historical-vintage claim',representation_caveat='Different representations convey different information/token amounts; label-only is deliberately opaque, not a pure formatting test',sources={str(p.relative_to(ROOT)):sha(p) for p in [FIXED,pdir/'forecast_ledger.csv',pdir/'current_state_representations.csv',pdir/'state_centroids.csv']}))
    dump(HERE/'protocol_lock.json',{n:sha(HERE/n) for n in ['requests.jsonl','protocol.json','labels_scoring_only.csv','respondent_inputs_no_current_labels.csv']})
    print('Frozen 720-row paired validation x seven reason-bearing arms = 5040 requests.',flush=True)

def cache():
    p=HERE/'answers.jsonl';rows=[json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []
    return rows,{(r['row_id'],r['request_hash']):r for r in rows if r.get('parsed') and not r.get('error')}

def run(workers,limit):
    key=__import__('os').environ['ANTHROPIC_API_KEY'].strip();_,good=cache()
    todo=[r for r in requests() if (r['row_id'],r['request_hash']) not in good]
    if limit:todo=todo[:limit]
    for start in range(0,len(todo),workers):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:res=list(pool.map(lambda r:api.request_one(r,key),todo[start:start+workers]))
        with (HERE/'answers.jsonl').open('a') as f:
            for r in res:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        _,good=cache();errors=[{k:r[k] for k in ['error','status_code','message'] if k in r} for r in res if r.get('error')]
        dump(OUT/'status.json',dict(expected=5040,successful=len(good),missing=5040-len(good),last_errors=errors))
        if start%(workers*4)==0 or start+workers>=len(todo):print('Successful',len(good),'/5040; batch errors',len(errors),flush=True)
        if any(r.get('status_code') in [400,401,402,403,404] or r.get('message')=='returned_model_mismatch' for r in res):raise RuntimeError('Stopped on API configuration/authentication/model error; see redacted status.')

def score():
    attempts,good=cache();labels=pd.read_csv(HERE/'labels_scoring_only.csv').set_index('row_id');rows=[];reasonrows=[]
    for r in requests():
        rec=good.get((r['row_id'],r['request_hash']))
        if rec is None:continue
        p=np.array([rec['parsed']['probs'][str(k)] for k in range(1,6)]);p=p/p.sum()
        rows.append(dict(row_id=r['row_id'],country=r['country'],survey_period=r['survey_period'],condition=r['arm'],c3110=int(labels.loc[r['row_id'],'c3110']),**{f'p{k}':p[k-1] for k in range(1,6)},reasons_json=json.dumps(rec['parsed']['reasons'],ensure_ascii=False),uncertainty=rec['parsed']['uncertainty']))
        for i,f in enumerate(rec['parsed']['reasons']):
            reasonrows.append(dict(row_id=r['row_id'],country=r['country'],survey_period=r['survey_period'],arm=r['arm'],**f,exact_quote_match=rec['evidence_exact_matches'][i],quote_in_regime_section=bool(f['evidence'] and f['evidence'] in r['regime_input'])))
    if not rows:return
    d=pd.DataFrame(rows);d.to_csv(OUT/'predictions_and_reasons.csv',index=False)
    reasons=pd.DataFrame(reasonrows);reasons.to_csv(OUT/'reason_summaries.csv',index=False)
    if len(d)!=5040:print('Incomplete; final scores withheld:',len(d),flush=True);return
    assert d.groupby('row_id').condition.nunique().eq(7).all()
    distribution(d).to_csv(OUT/'representation_distributions.csv',index=False)
    dg=distribution(d);cm=dg[dg.scope.eq('country_month')]
    metrics=[]
    for arm,g in d.groupby('condition'):
        p=g[PCOLS].to_numpy();y=g.c3110.to_numpy();group=cm[cm.condition.eq(arm)]
        metrics.append(dict(arm=arm,n=len(g),accuracy=float(np.mean(p.argmax(1)+1==y)),macro_f1=float(f1_score(y,p.argmax(1)+1,labels=range(1,6),average='macro',zero_division=0)),brier=float(np.mean(np.sum((p-np.eye(5)[y-1])**2,axis=1))),mean_country_month_w2=group.wasserstein_2.mean(),mean_country_month_jsd=group.jsd_base2.mean()))
    summary=pd.DataFrame(metrics);summary.to_csv(OUT/'representation_metrics.csv',index=False)
    meta=pd.read_csv(HERE/'respondent_inputs_no_current_labels.csv');cols=['row_id','a0010','age_group','income_quintile','gender_released','history_count']
    changes=pd.concat([paired_changes(d,'raw_control',arm,meta[cols]) for arm in ARMS if arm!='raw_control'],ignore_index=True)
    changes.to_csv(OUT/'representation_individual_changes.csv',index=False);subgroup_table(changes).to_csv(OUT/'representation_subgroup_changes.csv',index=False)
    contrasts=[]
    for comparison,g in changes.groupby('comparison'):
        wins=int(g.correctness_change.eq(1).sum());loss=int(g.correctness_change.eq(-1).sum())
        contrasts.append(dict(comparison=comparison,n=len(g),accuracy_change=g.correctness_change.mean(),flip_rate=g.answer_flipped.mean(),mean_tv_probability_change=g.tv_probability_change.mean(),wins=wins,losses=loss,paired_exact_p=binomtest(wins,wins+loss,.5).pvalue if wins+loss else 1.))
    pd.DataFrame(contrasts).to_csv(OUT/'paired_representation_contrasts.csv',index=False)
    reasons.groupby(['arm','source']).agg(factors=('row_id','size'),respondents=('row_id','nunique'),exact_quote_rate=('exact_quote_match','mean'),regime_section_quote_rate=('quote_in_regime_section','mean')).reset_index().to_csv(OUT/'reason_source_audit.csv',index=False)
    top=changes.sort_values('tv_probability_change',ascending=False).groupby('comparison').head(10)
    example=top.copy()
    lookup=d.set_index(['row_id','condition'])
    example['base_reasons']=[lookup.loc[(r.row_id,'raw_control'),'reasons_json'] for r in example.itertuples()]
    example['added_regime_reasons']=[lookup.loc[(r.row_id,r.comparison.split(' minus ')[0]),'reasons_json'] for r in example.itertuples()]
    example.to_csv(OUT/'top_changed_with_new_reasons.csv',index=False)
    pd.DataFrame([dict(check='complete_720x7_panel',passed=len(d)==5040),dict(check='unique_row_arm',passed=not d.duplicated(['row_id','condition']).any()),dict(check='same_expected_model',passed=all(r['model']==api.MODEL for r in good.values())),dict(check='protocol_hashes_unchanged',passed=all(sha(HERE/n)==h for n,h in json.loads((HERE/'protocol_lock.json').read_text()).items()))]).to_csv(OUT/'quality_checks.csv',index=False)
    dump(OUT/'usage.json',dict(attempts=len(attempts),successful_unique=len(good),input_tokens=sum(r.get('usage',{}).get('input_tokens',0) for r in attempts if r.get('usage')),output_tokens=sum(r.get('usage',{}).get('output_tokens',0) for r in attempts if r.get('usage'))))
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-api',action='store_true');p.add_argument('--workers',type=int,default=16);p.add_argument('--limit',type=int,default=0);p.add_argument('--historical-only',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if not a.historical_only:
        prepare()
        if a.run_api:run(a.workers,a.limit)
        score()
