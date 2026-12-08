"""Complete the three missing Legacy-lag cells on the frozen 2,940-row cohort."""
from pathlib import Path
import argparse,asyncio,importlib.util,json,os,time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
HP=ROOT/'experiments/indicator_lag_v2_20261107'
NP=ROOT/'experiments/indicator_lag_no_history_20261107'
OUT=ROOT/'results/legacy_lag_completion_20261107'
PREP=HERE/'prepared'
spec=importlib.util.spec_from_file_location('existing_no_history',NP/'run_no_history.py')
n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)
e=n.e
CONDITIONS=['legacy_raw_no_history','legacy_raw_regime_no_history','legacy_raw_regime_history']
HCFG=json.loads((HP/'prepared/config.json').read_text())
NCFG=json.loads((NP/'prepared/config.json').read_text())
CONFIGS={c:dict(HCFG if c=='legacy_raw_regime_history' else NCFG,
    alignment='legacy_M2_Q1',lag_days=None,reference_lags={'monthly':2,'quarterly':1},
    regime_source='Refitted on Legacy-lag macro contexts, previous36 months only',
    design='Legacy completion; same2940 rows/eight indicators; no claim of historical public availability')
    for c in CONDITIONS}

def prepare():
    PREP.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    cohort=pd.read_csv(HP/'expanded_prepared/paired_evaluation_cohort.csv',dtype={'a0010':str})
    contexts=pd.read_csv(HP/'expanded_prepared/macro_context_by_country_month.csv')
    contexts=contexts[contexts.alignment=='old_lag'].copy()
    assert len(cohort)==2940 and cohort.row_id.is_unique
    states,centers,scalers,diag=e.p.build_regimes(contexts,windows=(36,),scalers=('zscore',))
    for name,frame in [('legacy_macro_contexts',contexts),('legacy_regime_contexts',states),
        ('legacy_centroids',centers),('legacy_scalers',scalers),('legacy_eligibility',diag)]:
        e.csv(frame,PREP/(name+'.csv'))
    e.csv(cohort,PREP/'evaluation_cohort.csv')
    old_requests=[json.loads(x) for x in (HP/'expanded_prepared/requests.jsonl').read_text().splitlines()]
    old_raw={r['row_id']:r for r in old_requests if r['condition']=='old_lag_raw_history'}
    ctx=contexts.set_index(['country','survey_period'])
    state=states.set_index(['country','survey_period']);requests=[]
    for row in cohort.to_dict('records'):
        key=row['country'],row['survey_period'];c=ctx.loc[key];s=state.loc[key]
        assert c.context_complete and s.regime_available

        assert e.p.make_prompt(row,c)==old_raw[row['row_id']]['prompt']
        for condition in CONDITIONS:
            if condition=='legacy_raw_regime_history':
                text=e.p.make_prompt(row,c,s)
                assert text==e.p.make_prompt(dict(row,c3110=999),c,s)
            else:
                st=s if condition=='legacy_raw_regime_no_history' else None
                text=n.prompt(row,c,st)
                assert text==n.prompt(dict(row,c3110=999,c3110_history1_value=5),c,st)
            requests.append(dict(row_id=row['row_id'],condition=condition,prompt=text,
                request_hash=e.hobj(dict(config=CONFIGS[condition],condition=condition,prompt=text))))
    assert len(requests)==8820
    with (PREP/'requests.jsonl').open('w') as f:
        for r in requests:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    e.dump(PREP/'configs_by_condition.json',CONFIGS)
    checks=[]
    def check(name,value,detail=''):checks.append(dict(check=name,passed=bool(value),detail=detail))
    check('same2940_respondent_wave_ids',cohort.row_id.is_unique and len(cohort)==2940)
    check('same_eight_features',len(e.FEATURES)==8 and 'productivity' not in e.FEATURES)
    check('same490_rows_each_country',cohort.groupby('country').size().eq(490).all())
    check('previous_legacy_raw_history_prompts_exactly_match',True)
    check('all_current_targets_excluded_from_prompts',True)
    check('no_history_arms_ignore_prior_answer_injection',True)
    check('regime_training_ends_before_test_month',(diag.train_end<diag.survey_period).all())
    for ind in e.FEATURES:
        per=pd.PeriodIndex(contexts.survey_period,freq='M')
        expected=(per-2).astype(str) if ind in e.p.MONTHLY else (per.asfreq('Q')-1).astype(str)
        valid=contexts[ind].notna()
        check(ind+'_legacy_reference_rule',(contexts.loc[valid,ind+'_reference_period'].to_numpy()==expected[valid]).all())
    g=contexts
    train=g[g.survey_period.between('2021-06','2024-05')];current=g[g.survey_period=='2024-06']
    a=e.p.fit_state(train,current,36)
    changed=g.copy();changed.loc[changed.survey_period>'2024-06',e.FEATURES]=1e12
    b=e.p.fit_state(changed[changed.survey_period.between('2021-06','2024-05')],changed[changed.survey_period=='2024-06'],36)
    check('future_context_perturbation_does_not_change_earlier_fit',all(x.equals(y) for x,y in zip(a,b)))

    check('legacy_availability_limitation_explicit',True,'M-2/Q-1 may use not-yet-public macro values; this is a Legacy comparison, not reconstructed real time')
    assert all(c['passed'] for c in checks);e.csv(pd.DataFrame(checks),OUT/'preparation_quality_checks.csv')
    newstates=pd.read_csv(HP/'prepared/regime_context.csv')
    active=cohort[['country','survey_period']].drop_duplicates()
    compared=active.merge(states[['country','survey_period','regime_description']],on=['country','survey_period'],validate='one_to_one').merge(
        newstates[['country','survey_period','regime_description']],on=['country','survey_period'],validate='one_to_one',suffixes=('_legacy','_new'))
    e.csv(compared,OUT/'legacy_vs_new_regime_descriptions.csv')
    files=[Path(__file__),HP/'experiment.py',NP/'run_no_history.py',
        HP/'expanded_prepared/paired_evaluation_cohort.csv',HP/'expanded_prepared/macro_context_by_country_month.csv']
    e.dump(PREP/'input_manifest.json',[dict(path=str(p.relative_to(ROOT)),sha256=e.p.sha(p)) for p in files])
    plan=dict(n=2940,months=49,conditions=CONDITIONS,prediction_rows=len(requests),
        unique_model_inputs=len({r['request_hash'] for r in requests}),regime_window_months=36,features=e.FEATURES,
        regime_refitted_using_legacy_contexts=True,
        legacy_vs_new_description_changes=int((compared.regime_description_legacy!=compared.regime_description_new).sum()),
        reused_control='Existing old_lag_raw_history predictions; exact prompt equality verified',
        limitation='Legacy M-2/Q-1 is not certified historically available. Prior numerical snapshots remain revised.')
    e.dump(OUT/'execution_plan.json',plan);print(json.dumps(plan,indent=2),flush=True)

async def infer(requests,concurrency):
    from anthropic import AsyncAnthropic,APIError
    key=os.environ.get('ANTHROPIC_API_KEY')
    if not key:raise RuntimeError('Set ANTHROPIC_API_KEY before paid inference.')
    dest=HERE/'runs';dest.mkdir(exist_ok=True);cache=dest/'answers.jsonl'
    records=[json.loads(x) for x in cache.read_text().splitlines()] if cache.exists() else []
    good={r['request_hash'] for r in records if r.get('probs') is not None and not r.get('error')}
    unique={r['request_hash']:r for r in requests};queue=asyncio.Queue()
    for h,r in unique.items():
        if h not in good:queue.put_nowait(r)
    pending=queue.qsize();client=AsyncAnthropic(api_key=key,max_retries=0,timeout=90)
    fatal=asyncio.Event();count=0;errors=0;start=time.time()
    print(f'Cached {len(set(unique)&good)}; pending {pending}; concurrency {concurrency}',flush=True)
    async def ask(r):
        cfg=CONFIGS[r['condition']]
        for attempt in range(6):
            try:
                resp=await client.beta.messages.create(model=cfg['model'],max_tokens=cfg['max_tokens'],system=cfg['system'],
                    messages=[dict(role='user',content=r['prompt'])],output_config=dict(effort=cfg['effort'],format=dict(type='json_schema',schema=e.SCHEMA)),
                    betas=cfg['betas'],fallbacks=cfg['fallbacks'])
                base=dict(row_id=r['row_id'],condition=r['condition'],request_hash=r['request_hash'],model=resp.model,
                    stop_reason=resp.stop_reason,in_tok=resp.usage.input_tokens,out_tok=resp.usage.output_tokens)
                if resp.model!=cfg['model']:fatal.set();return dict(base,error='returned_model_mismatch')
                if resp.stop_reason!='end_turn':return dict(base,error='incomplete_response')
                probs=json.loads(next(b.text for b in resp.content if b.type=='text'))['probs']
                vector=np.array([float(probs[str(k)]) for k in range(1,6)])
                if not np.isfinite(vector).all() or (vector<0).any() or (vector>1).any() or vector.sum()<=0:return dict(base,error='invalid_probabilities')
                return dict(base,probs=probs,raw_probability_sum=float(vector.sum()))
            except APIError as ex:
                status=getattr(ex,'status_code',None)
                if status in (400,401,402,403,404):fatal.set()
                if fatal.is_set() or attempt==5:return dict(row_id=r['row_id'],condition=r['condition'],request_hash=r['request_hash'],error=type(ex).__name__,status_code=status)
                await asyncio.sleep(min(2**attempt+1,30))
            except Exception as ex:
                return dict(row_id=r['row_id'],condition=r['condition'],request_hash=r['request_hash'],error=type(ex).__name__)
    try:
        with cache.open('a') as f:
            async def worker():
                nonlocal count,errors
                while not queue.empty() and not fatal.is_set():
                    r=queue.get_nowait();result=await ask(r);f.write(json.dumps(result)+'\n');f.flush()
                    records.append(result);count+=1;errors+=int(bool(result.get('error')))
                    if count%100==0 or count==pending or fatal.is_set():print(f'Completed {count}/{pending}; errors {errors}; elapsed {time.time()-start:.0f}s',flush=True)
            await asyncio.gather(*(worker() for _ in range(concurrency)))
    finally:await client.close()
    return [r for r in records if r['request_hash'] in unique]

def paired_contrasts(predictions):
    pairs=[
      ('legacy_raw_no_history','legacy_raw_regime_no_history'),
      ('old_lag_raw_history','legacy_raw_regime_history'),
      ('legacy_raw_no_history','no_history_raw_macro'),
      ('legacy_raw_regime_no_history','no_history_raw_macro_regime'),
      ('old_lag_raw_history','indicator_lag_raw_history'),
      ('legacy_raw_regime_history','indicator_lag_raw_history_regime'),
      ('indicator_lag_raw_history','indicator_lag_raw_history_regime'),
      ('no_history_raw_macro','no_history_raw_macro_regime'),
      ('old_lag_raw_history','indicator_lag_raw_history_regime'),
    ]
    result=[]
    for base,extra in pairs:
        a=predictions[predictions.condition==base].set_index('row_id')
        b=predictions[predictions.condition==extra].set_index('row_id').reindex(a.index)
        assert a.c3110.equals(b.c3110)
        y=a.c3110.to_numpy(int)-1;one=np.eye(5)[y]
        p=a[[f'p{k}' for k in range(1,6)]].to_numpy();q=b[[f'p{k}' for k in range(1,6)]].to_numpy()
        d=pd.DataFrame(dict(month=a.survey_period.to_numpy(),
            accuracy=(q.argmax(1)==y).astype(float)-(p.argmax(1)==y).astype(float),
            brier=((q-one)**2).sum(1)-((p-one)**2).sum(1)))
        groups=[g for _,g in d.groupby('month')];counts=np.array([len(g) for g in groups])
        ix=np.random.default_rng(42).integers(len(groups),size=(2000,len(groups)))
        for metric in ['accuracy','brier']:
            totals=np.array([g[metric].sum() for g in groups]);boot=totals[ix].sum(1)/counts[ix].sum(1)
            result.append(dict(base=base,comparison=extra,metric=metric,delta=float(d[metric].mean()),
                ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),n=len(d),months=len(groups)))
    return pd.DataFrame(result)

def evaluate(requests,cohort,records):
    wanted={r['request_hash'] for r in requests}
    good={r['request_hash']:r for r in records if r.get('probs') is not None and not r.get('error')}
    e.dump(OUT/'prediction_status.json',dict(prediction_rows=len(requests),expected_unique_inputs=len(wanted),
        successful_unique_inputs=len(wanted&good.keys()),missing_unique_inputs=len(wanted-good.keys())))
    if wanted-good.keys():print('Incomplete: final scores withheld; resume the same command.',flush=True);return
    rows=[]
    for r in requests:
        a=np.array([good[r['request_hash']]['probs'][str(k)] for k in range(1,6)],float);a/=a.sum()
        rows.append(dict(row_id=r['row_id'],condition=r['condition'],**{f'p{k}':float(a[k-1]) for k in range(1,6)}))
    new=pd.DataFrame(rows).merge(cohort[['row_id','country','survey_period','c3110']],on='row_id',validate='many_to_one')
    assert len(new)==8820 and not new.duplicated(['row_id','condition']).any()
    e.csv(new,OUT/'new_legacy_predictions.csv')
    summary=pd.DataFrame([dict(condition=c,**e.metrics(g)) for c,g in new.groupby('condition')]);e.csv(summary,OUT/'new_legacy_summary.csv')
    old=pd.concat([pd.read_csv(ROOT/'results/indicator_lag_v2_20261107/expanded_49_months/paired_predictions.csv'),
                   pd.read_csv(ROOT/'results/indicator_lag_no_history_20261107/paired_predictions.csv')],ignore_index=True)
    allpred=pd.concat([old,new],ignore_index=True)
    assert len(allpred)==23520 and allpred.condition.nunique()==8 and not allpred.duplicated(['row_id','condition']).any()
    for _,g in allpred.groupby('condition'):
        assert set(g.row_id)==set(cohort.row_id)
        target=g[['row_id','c3110']].merge(cohort[['row_id','c3110']],on='row_id',suffixes=('_saved','_source'),validate='one_to_one')
        assert target.c3110_saved.equals(target.c3110_source)
    e.csv(allpred,OUT/'all_eight_predictions.csv')
    e.csv(pd.DataFrame([dict(condition=c,**e.metrics(g)) for c,g in allpred.groupby('condition')]),OUT/'all_eight_summary.csv')
    contrasts=paired_contrasts(allpred);e.csv(contrasts,OUT/'all_eight_paired_contrasts.csv')
    for field in ['country','survey_period']:
        e.csv(pd.DataFrame([dict(condition=c,**{field:k},**e.metrics(g)) for (c,k),g in allpred.groupby(['condition',field])]),OUT/('all_eight_by_'+field+'.csv'))
    checks=[]
    def check(name,value):checks.append(dict(check=name,passed=bool(value)))
    check('all_expected_predictions_present',not wanted-good.keys())
    check('all_eight_conditions_same2940_rows',all(len(g)==2940 for _,g in allpred.groupby('condition')))
    check('no_duplicate_respondent_condition',not allpred.duplicated(['row_id','condition']).any())
    check('returned_models_match',{r['model'] for r in good.values()}=={HCFG['model']})
    for c,g in new.groupby('condition'):
        p=g[[f'p{k}' for k in range(1,6)]].to_numpy();y=g.c3110.to_numpy(int)-1;s=summary.set_index('condition').loc[c]
        check(c+'_valid_probabilities',np.isfinite(p).all() and (p>=0).all() and (p<=1).all() and np.allclose(p.sum(1),1))
        check(c+'_independent_scores',abs(np.mean(p.argmax(1)==y)-s.accuracy)<1e-12 and abs(np.mean((p*p).sum(1)-2*p[np.arange(len(y)),y]+1)-s.brier)<1e-12)
    manifest=json.loads((PREP/'input_manifest.json').read_text())
    check('all_frozen_input_and_code_hashes_unchanged',all(e.p.sha(ROOT/r['path'])==r['sha256'] for r in manifest))
    assert all(c['passed'] for c in checks);e.csv(pd.DataFrame(checks),OUT/'final_quality_checks.csv')
    e.dump(OUT/'usage.json',dict(successful_unique_inputs=len(wanted),prediction_rows=len(requests),input_tokens=sum(good[h]['in_tok'] for h in wanted),output_tokens=sum(good[h]['out_tok'] for h in wanted)))
    print(summary.to_string(index=False),flush=True)
    print(contrasts.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run-api',action='store_true');p.add_argument('--score-only',action='store_true');p.add_argument('--pilot',type=int,default=0);p.add_argument('--concurrency',type=int,default=10);args=p.parse_args()
    if args.prepare:prepare()
    if not args.run_api and not args.score_only:return
    assert not(args.run_api and args.score_only)
    cohort=pd.read_csv(PREP/'evaluation_cohort.csv',dtype={'a0010':str})
    if args.pilot:cohort=cohort.sort_values(['survey_period','row_id'],ascending=[False,True]).groupby('country',group_keys=False).head(max(1,args.pilot//6)).head(args.pilot)
    ids=set(cohort.row_id);requests=[json.loads(x) for x in (PREP/'requests.jsonl').read_text().splitlines()]
    requests=[r for r in requests if r['row_id'] in ids];assert len(requests)==3*len(cohort)
    if args.run_api:records=asyncio.run(infer(requests,args.concurrency))
    else:records=[json.loads(x) for x in (HERE/'runs/answers.jsonl').read_text().splitlines()]
    if args.pilot:
        good={r['request_hash'] for r in records if r.get('probs') is not None and not r.get('error')}
        e.dump(OUT/'pilot_status.json',dict(n_rows=len(cohort),requested_unique=len({r['request_hash'] for r in requests}),successful_unique=len(good),scores_withheld='Execution check only'))
    else:evaluate(requests,cohort,records)

if __name__=='__main__':main()
