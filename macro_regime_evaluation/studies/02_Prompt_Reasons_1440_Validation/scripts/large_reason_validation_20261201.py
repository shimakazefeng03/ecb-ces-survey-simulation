"""Frozen paired validation on new respondents. API calls only with --run-api."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, importlib.util, json, time
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/large_reason_validation_20261201'
OUT=ROOT/'results/large_reason_validation_20261201'

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

pilot=module('reason_pilot',ROOT/'scripts/llm_reason_prompt_pilot_20261117.py')
base=module('original_pipeline',ROOT/'experiments/fixed_lag_regime_20261107/regime_pipeline.py')
base.QUARTERLY.pop('productivity',None)
base.FIELDS={**base.MONTHLY,**base.QUARTERLY};base.FEATURES=list(base.FIELDS)
w2=module('distance_eval',ROOT/'scripts/evaluate_wasserstein2_20261117.py')

def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def requests():return [json.loads(s) for s in (HERE/'requests.jsonl').read_text().splitlines()]

def prepare():
    if (HERE/'protocol_lock.json').exists():
        lock=json.loads((HERE/'protocol_lock.json').read_text())
        for name,digest in lock.items():assert sha(HERE/name)==digest, name
        print('Verified existing frozen protocol; preparation not repeated.',flush=True);return
    HERE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    paths={k:ROOT/base.INPUTS[k] for k in ['static','labels','history']}
    old=ROOT/'experiments/indicator_lag_v2_20261107/prepared/fixed_evaluation_inputs.csv'
    context_path=ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/macro_context_by_country_month.csv'
    cols=['a0010','a0020','a0030','survey_period','survey_year','survey_month',*base.PERSONA_FIELDS.values()]
    static=pd.read_csv(paths['static'],usecols=cols)
    labels=pd.read_csv(paths['labels'],usecols=['a0010','a0030','target_value','target_valid'])
    assert not static.duplicated(['a0010','a0030']).any()
    assert not labels.duplicated(['a0010','a0030']).any()
    old_sample=pd.read_csv(old);excluded=set(old_sample.a0010)
    months=pd.period_range('2025-10','2026-09',freq='M').astype(str).tolist()
    eligible=static[static.survey_period.isin(months)&~static.a0010.isin(excluded)].copy()
    valid=labels[labels.target_valid&labels.target_value.isin(range(1,6))][['a0010','a0030']]
    eligible=eligible.merge(valid,on=['a0010','a0030'],validate='one_to_one')
    eligible['selection_hash']=[hashlib.sha256(f'CES-reasons-20261201|{r.a0010}|{r.a0030}'.encode()).hexdigest() for r in eligible.itertuples()]
    chosen=[];used=set();counts=[]
    for month in months:
        for country in base.COUNTRIES:
            pool=eligible[(eligible.survey_period==month)&(eligible.a0020==country)&~eligible.a0010.isin(used)]
            take=pool.sort_values('selection_hash').head(20).copy()
            assert len(take)==20
            chosen.append(take);used.update(take.a0010)
            counts.append(dict(country=country,survey_period=month,eligible_before_selection=len(pool),selected=len(take)))
    sample=pd.concat(chosen,ignore_index=True).drop(columns='selection_hash')
    sample['row_id']=sample.a0010+'_w'+sample.a0030.astype(str)
    assert len(sample)==1440 and sample.a0010.is_unique and not set(sample.a0010)&excluded
    needed=set(sample.row_id);chunks=[]
    for h in pd.read_csv(paths['history'],usecols=['a0010','a0030',*base.history_cols()],chunksize=100000):
        keys=h.a0010+'_w'+h.a0030.astype(str);chunks.append(h.loc[keys.isin(needed)])
    sample=sample.merge(pd.concat(chunks),on=['a0010','a0030'],how='left',validate='one_to_one',indicator=True)
    assert sample._merge.eq('both').all();sample=sample.drop(columns='_merge')
    label_lookup=labels.set_index(['a0010','a0030']).target_value
    for i in range(1,4):
        mask=sample[f'c3110_history{i}_value'].notna()
        waves=sample.loc[mask,f'c3110_history{i}_wave'].astype(int)
        assert waves.lt(sample.loc[mask,'a0030']).all()
        assert sample.loc[mask,f'c3110_history{i}_months_ago'].eq(sample.loc[mask,'a0030']-waves).all()
        expected=pd.PeriodIndex.from_fields(year=2020+(waves.to_numpy()-1)//12,month=(waves.to_numpy()-1)%12+1,freq='M').astype(str)
        assert np.array_equal(expected,sample.loc[mask,f'c3110_history{i}_period'])
        index=pd.MultiIndex.from_arrays([sample.loc[mask,'a0010'],waves])
        assert np.array_equal(label_lookup.reindex(index),sample.loc[mask,f'c3110_history{i}_value'])
        if i>1:assert sample.loc[mask,f'c3110_history{i-1}_wave'].gt(waves).all()
    sample=sample.rename(columns={'a0020':'country'})
    ctx=pd.read_csv(context_path)
    ctx=ctx[ctx.alignment.eq('indicator_fixed_days')&ctx.survey_period.isin(months)].copy()
    assert len(ctx)==72 and ctx.context_complete.all()
    assert not ctx.duplicated(['country','survey_period']).any()
    for f in base.FEATURES:
        assert (pd.to_datetime(ctx[f+'_assumed_ready_date'])<pd.to_datetime(ctx.survey_cutoff_date)).all()
    context=ctx.set_index(['country','survey_period']).to_dict('index')

    old_requests=ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/requests.jsonl'
    golden=next(json.loads(s) for s in old_requests.open() if json.loads(s)['condition']=='indicator_lag_raw_history')
    gr=old_sample.set_index('row_id').loc[golden['row_id']].to_dict()
    fullctx=pd.read_csv(context_path)
    gc=fullctx[(fullctx.alignment=='indicator_fixed_days')&(fullctx.country==gr['country'])&(fullctx.survey_period==gr['survey_period'])].iloc[0].to_dict()
    assert base.make_prompt(gr,gc)==golden['prompt'],'Original prompt mismatch'
    reqs=[]
    for row in sample.to_dict('records'):
        original=base.make_prompt(row,context[(row['country'],row['survey_period'])])
        for arm in ['original_probs_only','original_with_reasons']:
            prompt=original+(pilot.REASON_INSTRUCTION if arm=='original_with_reasons' else '')
            schema=pilot.BASE_SCHEMA if arm=='original_probs_only' else pilot.REASON_SCHEMA
            fingerprint=dict(model=pilot.MODEL,system=pilot.SYSTEM,prompt=prompt,schema=schema,effort='low',max_tokens=2000,beta='server-side-fallback-2026-07-01',fallbacks='default')
            reqs.append(dict(row_id=row['row_id'],phase='validation',arm=arm,country=row['country'],survey_period=row['survey_period'],prompt=prompt,request_hash=pilot.h(fingerprint)))
    sample.to_csv(HERE/'inputs_no_current_labels.csv',index=False)
    scoring=sample[['row_id','a0010','a0030','country','survey_period']].merge(labels,on=['a0010','a0030'],validate='one_to_one').rename(columns={'target_value':'c3110'})
    assert len(scoring)==1440 and scoring.target_valid.all()
    scoring.to_csv(HERE/'cohort_scoring_only.csv',index=False)
    ctx.to_csv(HERE/'macro_context_frozen.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'sample_counts.csv',index=False)
    with (HERE/'requests.jsonl').open('w') as f:
        for r in reqs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    dump(HERE/'protocol.json',dict(model=pilot.MODEL,system=pilot.SYSTEM,effort='low',max_tokens=2000,beta='server-side-fallback-2026-07-01',fallbacks='default',n=1440,unique_respondents=1440,countries=base.COUNTRIES,months=months,per_country_month=20,arms=['original_probs_only','original_with_reasons'],max_unique_requests=2880,selection='SHA256 deterministic rank within country-month; exclude all respondents in original 4320 fixed sample; sample each respondent at most once; select on valid target availability, never target value or history consistency',primary_metric='paired accuracy difference (reasons minus original)',secondary_metrics=['macro_f1','Brier','mean country-month Wasserstein2','mean country-month JSD base2'],inference='Exact paired McNemar/binomial test; paired respondent bootstrap 10000; descriptive 12-month block bootstrap 10000',limitations=['new respondent prediction sample; existing overall data already explored, not pristine temporal holdout','retrospective revised macro snapshots under indicator-specific assumed lags','balanced unweighted evaluation, not population estimates','generated brief reasons are not verified respondent motives or internal reasoning'],original_prompt_golden_check=True,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [*paths.values(),old,context_path,ROOT/'scripts/llm_reason_prompt_pilot_20261117.py',ROOT/'experiments/fixed_lag_regime_20261107/regime_pipeline.py']},history_available=int(sample.c3110_history1_value.notna().sum()),three_history_available=int(sample.c3110_history3_value.notna().sum())))
    dump(HERE/'protocol_lock.json',{n:sha(HERE/n) for n in ['protocol.json','requests.jsonl','inputs_no_current_labels.csv','cohort_scoring_only.csv','macro_context_frozen.csv']})
    print('Frozen 1440 new respondents; 2880 paired requests. Golden prompt/history/lag checks passed.',flush=True)

def good_records():
    p=HERE/'answers.jsonl'
    rows=[json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []


    return rows,{(r['row_id'],r['request_hash']):r for r in rows if r.get('parsed') and not r.get('error')}

def run(workers,limit):

    key=__import__('os').environ['ANTHROPIC_API_KEY'].strip()
    _,good=good_records();todo=[r for r in requests() if (r['row_id'],r['request_hash']) not in good]
    if limit:todo=todo[:limit]
    for start in range(0,len(todo),workers):
        batch=todo[start:start+workers]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results=list(pool.map(lambda r:pilot.request_one(r,key),batch))
        with (HERE/'answers.jsonl').open('a') as f:
            for r in results:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        _,good=good_records()
        errors=[r for r in results if r.get('error')]
        dump(OUT/'status.json',dict(expected=2880,successful=len(good),missing=2880-len(good),last_errors=[{k:r[k] for k in ['error','status_code','message'] if k in r} for r in errors]))
        if start%80==0 or start+workers>=len(todo):print(f'Successful {len(good)}/2880; batch errors={len(errors)}',flush=True)
        if any(r.get('status_code') in [400,401,402,403,404] or r.get('message')=='returned_model_mismatch' for r in errors):
            print('Stopped on non-retryable API/model error; see redacted status.',flush=True);break

def metrics(g):
    p=g[[f'p{i}' for i in range(1,6)]].to_numpy();y=g.c3110.to_numpy(int)
    return dict(n=len(g),accuracy=float(np.mean(p.argmax(1)+1==y)),macro_f1=float(f1_score(y,p.argmax(1)+1,labels=range(1,6),average='macro',zero_division=0)),brier=float(np.mean(np.sum((p-np.eye(5)[y-1])**2,axis=1))))

def score():
    rows,good=good_records();cohort=pd.read_csv(HERE/'cohort_scoring_only.csv').set_index('row_id');pred=[];reasons=[]
    for r in requests():
        rec=good.get((r['row_id'],r['request_hash']))
        if rec is None:continue
        p=np.array([rec['parsed']['probs'][str(i)] for i in range(1,6)]);p=p/p.sum()
        pred.append(dict(row_id=r['row_id'],country=r['country'],survey_period=r['survey_period'],arm=r['arm'],c3110=int(cohort.loc[r['row_id'],'c3110']),**{f'p{i}':p[i-1] for i in range(1,6)},reasons_json=json.dumps(rec['parsed'].get('reasons',[]),ensure_ascii=False),uncertainty=rec['parsed'].get('uncertainty','')))
        for i,x in enumerate(rec['parsed'].get('reasons',[])):
            reasons.append(dict(row_id=r['row_id'],country=r['country'],survey_period=r['survey_period'],**x,exact_quote_match=rec['evidence_exact_matches'][i]))
    d=pd.DataFrame(pred)
    if d.empty:return
    d.to_csv(OUT/'predictions_and_reasons.csv',index=False)
    pd.DataFrame(reasons).to_csv(OUT/'reason_summaries.csv',index=False)
    usage={k:sum(r.get('usage',{}).get(k,0) for r in rows if r.get('usage')) for k in ['input_tokens','output_tokens']}
    dump(OUT/'usage.json',dict(**usage,attempt_records=len(rows),successful_unique=len(good)))
    if len(d)!=2880:
        print(f'Incomplete {len(d)}/2880; final comparison withheld.',flush=True);return
    assert not d.duplicated(['row_id','arm']).any()
    assert d.groupby('row_id').arm.nunique().eq(2).all()
    summaries=[];groups=[]
    for arm,g in d.groupby('arm'):
        ds=[]
        for (country,month),gg in g.groupby(['country','survey_period']):
            observed=np.bincount(gg.c3110,minlength=6)[1:]/len(gg)
            predicted=gg[[f'p{i}' for i in range(1,6)]].mean().to_numpy();m=(observed+predicted)/2
            row=dict(arm=arm,country=country,survey_period=month,**metrics(gg),wasserstein_2=w2.distances(observed,predicted)['wasserstein_2'],jsd_base2=float((rel_entr(observed,m).sum()+rel_entr(predicted,m).sum())/(2*np.log(2))))
            groups.append(row);ds.append(row)
        summaries.append(dict(arm=arm,**metrics(g),mean_country_month_w2=np.mean([x['wasserstein_2'] for x in ds]),mean_country_month_jsd=np.mean([x['jsd_base2'] for x in ds])))
    summary=pd.DataFrame(summaries).set_index('arm');summary.to_csv(OUT/'metrics.csv')
    pd.DataFrame(groups).to_csv(OUT/'by_country_month.csv',index=False)
    for col,name in [('country','by_country'),('survey_period','by_month')]:
        pd.DataFrame([dict(arm=arm,**{col:key},**metrics(g)) for (arm,key),g in d.groupby(['arm',col])]).to_csv(OUT/f'{name}.csv',index=False)
    d['correct']=d[[f'p{i}' for i in range(1,6)]].to_numpy().argmax(1)+1==d.c3110
    paired=d.pivot(index='row_id',columns='arm',values='correct').astype(int)
    diff=(paired.original_with_reasons-paired.original_probs_only).to_numpy()
    wins=int((diff==1).sum());losses=int((diff==-1).sum());rng=np.random.default_rng(20261201)
    boots=np.array([rng.choice(diff,len(diff),replace=True).mean() for _ in range(10000)])
    monthdiff=d.groupby(['survey_period','arm']).correct.mean().unstack()
    md=(monthdiff.original_with_reasons-monthdiff.original_probs_only).to_numpy()
    blocks=np.array([rng.choice(md,len(md),replace=True).mean() for _ in range(10000)])
    comparison=dict(n=1440,accuracy_difference=float(diff.mean()),reasons_only_correct=wins,original_only_correct=losses,paired_exact_p_value=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,paired_bootstrap_95ci=np.quantile(boots,[.025,.975]).tolist(),month_block_bootstrap_95ci=np.quantile(blocks,[.025,.975]).tolist())
    dump(OUT/'paired_comparison.json',comparison)

    inputs=pd.read_csv(HERE/'inputs_no_current_labels.csv').set_index('row_id')
    known=inputs.c3110_history1_value.notna()
    truth=cohort.reindex(inputs.index).c3110
    dump(OUT/'history_persistence_reference.json',dict(n_with_history=int(known.sum()),coverage=float(known.mean()),accuracy_on_history_rows=float(inputs.loc[known,'c3110_history1_value'].eq(truth[known]).mean()),comparison='Descriptive subset only; not directly comparable to full 1440-row accuracy'))
    enriched=d.join(inputs[['c3110_history1_value','c3110_history3_value']],on='row_id')
    slices=[]
    for arm,g in enriched.groupby('arm'):
        for name,mask in [('no_history',g.c3110_history1_value.isna()),('any_history',g.c3110_history1_value.notna()),('three_history',g.c3110_history3_value.notna())]:
            if mask.any():slices.append(dict(arm=arm,subset=name,**metrics(g[mask])))
    pd.DataFrame(slices).to_csv(OUT/'history_availability_diagnostics.csv',index=False)
    reason_df=pd.DataFrame(reasons)
    reason_df.groupby('source').agg(factor_count=('row_id','size'),respondents=('row_id','nunique'),exact_quote_match_rate=('exact_quote_match','mean')).reset_index().to_csv(OUT/'reason_source_audit.csv',index=False)
    checks=[dict(check='complete_paired_sample',passed=len(d)==2880),dict(check='no_duplicate_row_arm',passed=not d.duplicated(['row_id','arm']).any()),dict(check='all_expected_model',passed=all(r['model']==pilot.MODEL for r in good.values())),dict(check='all_probabilities_valid',passed=bool(np.isfinite(d[[f'p{i}' for i in range(1,6)]]).all().all())),dict(check='protocol_lock_verified',passed=all(sha(HERE/n)==v for n,v in json.loads((HERE/'protocol_lock.json').read_text()).items()))]
    pd.DataFrame(checks).to_csv(OUT/'quality_checks.csv',index=False)
    a=summary.loc['original_probs_only'];b=summary.loc['original_with_reasons'];c=comparison
    table=summary.reset_index().to_string(index=False,float_format=lambda x:f'{x:.5f}')
    report=f'''# Larger-sample prompt validation — December 1, 2026

## Design
Compared the original probability-only prompt with the same prompt plus concise evidence-grounded reasons on **1,440 new respondents**, 20 per country per month across BE, DE, ES, FR, IT, NL, October 2025–September 2026. All respondents in the original 4,320-row fixed sample were excluded; each newly selected respondent appears once. Selection used a deterministic hash and valid-target availability, never target values or history consistency. Both arms received identical persona, eight raw macro indicators, and up to three previous answers, with indicator-specific fixed lags and no regime. Model: `{pilot.MODEL}`, low effort, max 2,000 tokens. Sample, prompts, settings and analysis plan were hashed before calls. Current labels were kept in a separate scoring-only file.

## Results
```
{table}
```

Accuracy: original **{a.accuracy:.2%}**, with reasons **{b.accuracy:.2%}**; paired change **{100*c['accuracy_difference']:+.2f} percentage points**. Reasons alone correct: {wins}; original alone correct: {losses}. Exact paired test p={c['paired_exact_p_value']:.4f}. Respondent bootstrap 95% interval for the change: [{100*c['paired_bootstrap_95ci'][0]:.2f}, {100*c['paired_bootstrap_95ci'][1]:.2f}] pp; descriptive month-block interval: [{100*c['month_block_bootstrap_95ci'][0]:.2f}, {100*c['month_block_bootstrap_95ci'][1]:.2f}] pp. Only 12 monthly blocks are available, so temporal uncertainty remains weakly estimated.

Accuracy uses the highest-probability category. Brier measures individual probability quality. JSD (base 2) and exact Wasserstein-2 compare observed category shares with average predicted probabilities within each country-month, then average equally over 72 cells (20 observations per cell). Lower Brier/JSD/W2 is better. W2 treats ordinal codes 1–5 as equally spaced.

## Interpretation and limitations
This experiment tests whether recording reasons changes prediction quality; it does not identify the actual motives of respondents. Exact evidence-quote checks are in `reason_summaries.csv` and do not establish explanation faithfulness. No new forecast signals, prompt tuning, calibration, or regime changes were introduced. The earlier 76.11% came from 180 evaluation rows; old predictions already achieved 73.89% on those same rows. It must not be compared directly with the full-sample 63.74% as a method improvement.

These are previously unused respondents for this local fixed-sample evaluation, but the full data and calendar periods have already been explored: this is not a pristine temporal holdout. Evaluation is balanced and unweighted, not population representative. Both arms use revised macro snapshots with assumed lags, not complete historical first-release vintages. Macro dates and historical-answer chronology were verified before requests. Only one generation per successful request was retained, with validation/network retries preserved in the raw cache.

## Files
- `experiments/large_reason_validation_20261201/protocol.json` and `protocol_lock.json`: frozen design and hashes.
- `experiments/large_reason_validation_20261201/requests.jsonl`, `answers.jsonl`: input prompts and preserved API responses.
- `results/large_reason_validation_20261201/metrics.csv`, `by_country.csv`, `by_month.csv`, `by_country_month.csv`: metrics.
- `predictions_and_reasons.csv`, `reason_summaries.csv`, `paired_comparison.json`, `quality_checks.csv`, `usage.json`: predictions, reason audits, uncertainty and execution records.
'''
    (OUT/'SHORT_REPORT.md').write_text(report)
    print(table,flush=True);print(json.dumps(comparison),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-api',action='store_true');p.add_argument('--limit',type=int,default=0);p.add_argument('--workers',type=int,default=8)
    args=p.parse_args();prepare()
    if args.run_api:run(args.workers,args.limit)
    score()
