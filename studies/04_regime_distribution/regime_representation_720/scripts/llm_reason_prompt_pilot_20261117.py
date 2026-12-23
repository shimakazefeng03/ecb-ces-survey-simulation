"""Small paired rerun: preserve predictions, record concise reasons, refine prompt.

Only --run-api transmits data. API key is read locally and never written or logged.
"""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from sklearn.metrics import accuracy_score, f1_score

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/reason_prompt_pilot_20261117'
OUT=ROOT/'results/reason_prompt_pilot_20261117'
OLD=ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared'
INPUT=ROOT/'results/legacy_lag_completion_20261107/all_eight_predictions.csv'
MODEL='claude-haiku-5-5'
SYSTEM=('You simulate how a specific respondent of the ECB Consumer Expectations Survey answers. '
 'Predict what this particular person would answer, not what is economically correct. '
 'Use prior answers, their timing, the raw macroeconomic context, and the respondent profile. '
 'Give calibrated probabilities that reflect your real uncertainty about this person.')
DEV=['2022-10','2023-07','2024-04']
EVAL=['2024-10','2025-07','2026-04']
REASON_INSTRUCTION=('\n\nAfter giving probabilities, provide a brief decision summary, not detailed internal reasoning. '
 'List one to three factors, each with a source (history, macro, or persona), a short exact quote '
 'from the supplied context as evidence, and one sentence explaining its relevance. '
 'Include one short uncertainty statement. Do not invent facts or events about this household. '
 'Do not describe your explanation as a causal or verified account of the respondent\'s motives.')
REVISED_INSTRUCTION=('\n\nInterpretation rules for the supplied inputs: '
 'Earlier answers are expectations at earlier dates, not realized household outcomes; use their age and consistency '
 'without assuming that the latest answer must repeat. Macro values describe country conditions at their stated '
 'reference periods, not this household\'s realized income or future outcomes. Nominal GDP and gross household '
 'disposable income are aggregate levels; a single level does not establish growth, real purchasing-power change, '
 'or a change in this person\'s finances. The energy HICP is an index level, not an inflation percentage. '
 'The household overnight deposit rate is not the ECB policy rate. Food and total HICP annual changes describe '
 'price pressures but do not establish this household\'s personal inflation exposure. Do not infer unprovided '
 'job loss, salary growth, investments or future economic events. Do not infer fixed income, retirement, '
 'employment status or actual household expenses from age or demographics alone; absence of a partner '
 'does not by itself prove a single-adult household. Treat demographic traits as uncertain background '
 'rather than deterministic predictors. Express the uncertainty through all five probabilities; do not force '
 'a neutral answer or a uniform distribution. Use only the information supplied in this prompt.')
PROBS={'type':'object','properties':{str(k):{'type':'number'} for k in range(1,6)},
       'required':[str(k) for k in range(1,6)],'additionalProperties':False}
BASE_SCHEMA={'type':'object','properties':{'probs':PROBS},'required':['probs'],'additionalProperties':False}
REASON_SCHEMA={'type':'object','properties':{'probs':PROBS,'reasons':{'type':'array','items':{
    'type':'object','properties':{'source':{'type':'string','enum':['history','macro','persona']},
    'evidence':{'type':'string'},'summary':{'type':'string'}},
    'required':['source','evidence','summary'],'additionalProperties':False}},'uncertainty':{'type':'string'}},
    'required':['probs','reasons','uncertainty'],'additionalProperties':False}


def h(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2))


def prepare():
    HERE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(INPUT)
    d=d[d.condition=='indicator_lag_raw_history'].copy()
    d['phase']=np.where(d.survey_period.isin(DEV),'development','evaluation')
    d=d[d.survey_period.isin(DEV+EVAL)].copy()
    assert len(d)==360 and d.groupby(['country','survey_period']).size().eq(10).all()
    requests={}
    for line in (OLD/'requests.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['condition']=='indicator_lag_raw_history' and r['row_id'] in set(d.row_id):requests[r['row_id']]=r
    assert set(requests)==set(d.row_id)
    prepared=[]
    for _,row in d.iterrows():
        original=requests[row.row_id]['prompt']

        for arm in ['original_probs_only','original_with_reasons','revised_with_reasons']:
            if row.phase=='development' and arm=='revised_with_reasons':continue
            prompt=original
            if arm=='revised_with_reasons':prompt+=REVISED_INSTRUCTION
            if arm!='original_probs_only':prompt+=REASON_INSTRUCTION
            schema=BASE_SCHEMA if arm=='original_probs_only' else REASON_SCHEMA
            fingerprint=dict(model=MODEL,system=SYSTEM,prompt=prompt,schema=schema,
                             effort='low',max_tokens=2000,beta='server-side-fallback-2026-07-01',fallbacks='default')
            prepared.append(dict(row_id=row.row_id,phase=row.phase,arm=arm,country=row.country,
                survey_period=row.survey_period,prompt=prompt,request_hash=h(fingerprint)))

    d.to_csv(HERE/'cohort_scoring_only.csv',index=False)
    with (HERE/'requests.jsonl').open('w') as f:
        for r in prepared:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    dump(HERE/'protocol.json',dict(model=MODEL,system=SYSTEM,max_tokens=2000,effort='low',
        old_configuration='indicator_lag_raw_history',development_months=DEV,evaluation_months=EVAL,
        evaluation_not_untouched_test=True,pre_existing_scores_already_seen=True,
        reason_instruction=REASON_INSTRUCTION,revised_instruction=REVISED_INSTRUCTION,
        no_instructions_selected_using_evaluation_labels=True,max_unique_requests=900,
        interpretation='New-run concise explanations, not recovered reasons of historical predictions',
        sources={'predictions_sha256':hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                 'frozen_requests_sha256':hashlib.sha256((OLD/'requests.jsonl').read_bytes()).hexdigest()},
        documentation='https://platform.claude.com/docs/en/build-with-claude/structured-outputs'))
    audits=[]
    for cache in [ROOT/'experiments/indicator_lag_v2_20261107/runs/answers.jsonl',
                  ROOT/'experiments/indicator_lag_no_history_20261107/runs/answers.jsonl',
                  ROOT/'experiments/legacy_lag_completion_20261107/runs/answers.jsonl']:
        good=[json.loads(s) for s in cache.read_text().splitlines()]
        good=[r for r in good if r.get('probs') and not r.get('error')]
        audits.append(dict(cache=str(cache.relative_to(ROOT)),successful_records=len(good),
            saved_reason_records=sum(any(k in r for k in ['reason','reasons','explanation','rationale']) for r in good)))
    pd.DataFrame(audits).to_csv(OUT/'old_reason_availability_audit.csv',index=False)
    print('Prepared 360 sampled rows; development 180 x 2 arms; evaluation 180 x 3 arms; max 900 calls.',flush=True)
    return prepared


def cached():
    cache=HERE/'answers.jsonl'
    records=[json.loads(s) for s in cache.read_text().splitlines()] if cache.exists() else []
    return records,{r['request_hash']:r for r in records if r.get('parsed') and not r.get('error')}


def request_one(r,key):
    schema=BASE_SCHEMA if r['arm']=='original_probs_only' else REASON_SCHEMA
    payload=dict(model=MODEL,max_tokens=2000,system=SYSTEM,messages=[dict(role='user',content=r['prompt'])],
        output_config=dict(effort='low',format=dict(type='json_schema',schema=schema)),fallbacks='default')
    headers={'x-api-key':key,'anthropic-version':'2023-06-01','Content-Type':'application/json',
             'anthropic-beta':'server-side-fallback-2026-07-01'}
    base={k:r[k] for k in ['row_id','phase','arm','country','survey_period','request_hash']}
    for attempt in range(4):
        raw={};text='';parsed=None
        try:
            req=urllib.request.Request('https://api.anthropic.com/v1/messages',json.dumps(payload).encode(),headers=headers)
            with urllib.request.urlopen(req,timeout=100) as response:raw=json.load(response)
            text=''.join(b.get('text','') for b in raw.get('content',[]) if b.get('type')=='text')
            parsed=json.loads(text)
            v=np.array([parsed['probs'][str(i)] for i in range(1,6)],float)
            if raw.get('model')!=MODEL:raise ValueError('returned_model_mismatch')
            if raw.get('stop_reason')!='end_turn':raise ValueError('incomplete_response')
            if not np.isfinite(v).all() or (v<0).any() or (v>1).any() or not np.isclose(v.sum(),1,atol=.005):raise ValueError('invalid_probabilities')
            if r['arm']!='original_probs_only':
                if not 1<=len(parsed.get('reasons',[]))<=3 or not parsed.get('uncertainty'):raise ValueError('invalid_reason_summary')
            return dict(base,model=raw['model'],stop_reason=raw['stop_reason'],usage=raw.get('usage'),
                        parsed=parsed,raw_text=text,raw_probability_sum=float(v.sum()),
                        evidence_exact_matches=[x['evidence'] in r['prompt'] for x in parsed.get('reasons',[])])
        except urllib.error.HTTPError as ex:
            body=ex.read().decode(errors='replace').replace(key,'[REDACTED]')[:600]
            if ex.code not in [429,500,502,503,504,529] or attempt==3:
                return dict(base,error='HTTPError',status_code=ex.code,message=body)
            time.sleep(min(2**attempt+1,15))
        except Exception as ex:
            return dict(base,error=type(ex).__name__,message=str(ex).replace(key,'[REDACTED]')[:250],
                        raw_text=text,parsed=parsed,usage=raw.get('usage'))


def run(requests,phase,limit,workers):
    key=os.environ.get('ANTHROPIC_API_KEY')
    if not key:key=__import__('os').environ['ANTHROPIC_API_KEY'].strip()
    _,good=cached()
    todo=[r for r in requests if r['phase']==phase and r['request_hash'] not in good]
    if limit:todo=todo[:limit]
    print(f'Running phase={phase}; pending={len(todo)}; workers={workers}',flush=True)
    with (HERE/'answers.jsonl').open('a') as f, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(request_one,r,key):r for r in todo}
        done=0
        for future in concurrent.futures.as_completed(pending):
            result=future.result();f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush();done+=1
            if result.get('error'):
                print(json.dumps({k:result[k] for k in ['error','status_code','message'] if k in result}),flush=True)
                if result.get('status_code') in [400,401,402,403,404]:
                    for job in pending:job.cancel()
                    break
            if done%30==0 or done==len(todo):print(f'Completed {done}/{len(todo)}',flush=True)
    records,good=cached();expected=[r for r in requests if r['phase']==phase]
    dump(OUT/f'{phase}_status.json',dict(expected=len(expected),successful=sum(r['request_hash'] in good for r in expected),
        missing=sum(r['request_hash'] not in good for r in expected),
        errors=sum(bool(r.get('error')) for r in records if r['phase']==phase)))


def score(requests):
    records,good=cached();cohort=pd.read_csv(HERE/'cohort_scoring_only.csv').set_index('row_id')
    rows=[];reason_rows=[]
    for r in requests:
        rec=good.get(r['request_hash'])
        if rec is None:continue
        v=np.array([rec['parsed']['probs'][str(i)] for i in range(1,6)],float);v=v/v.sum()
        rows.append(dict(row_id=r['row_id'],country=r['country'],survey_period=r['survey_period'],phase=r['phase'],
            arm=r['arm'],c3110=int(cohort.loc[r['row_id'],'c3110']),**{f'p{i}':v[i-1] for i in range(1,6)}))
        for i,factor in enumerate(rec['parsed'].get('reasons',[])):
            reason_rows.append(dict(row_id=r['row_id'],phase=r['phase'],arm=r['arm'],country=r['country'],
                survey_period=r['survey_period'],source=factor['source'],evidence=factor['evidence'],summary=factor['summary'],
                exact_evidence_match=rec['evidence_exact_matches'][i],uncertainty=rec['parsed']['uncertainty']))
    if not rows:return
    pd.DataFrame(reason_rows).to_csv(OUT/'reason_summaries.csv',index=False)
    pred=pd.DataFrame(rows);pred.to_csv(OUT/'predictions.csv',index=False)
    summary=[]
    spec=importlib.util.spec_from_file_location('w2',ROOT/'scripts/evaluate_wasserstein2_20261117.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for (phase,arm),g in pred.groupby(['phase','arm']):
        expected=180
        if len(g)!=expected:continue
        v=g[[f'p{i}' for i in range(1,6)]].to_numpy();y=g.c3110.to_numpy()
        grouped=[]
        for _,gg in g.groupby(['country','survey_period']):
            q=gg[[f'p{i}' for i in range(1,6)]].mean().to_numpy()
            p=np.bincount(gg.c3110,minlength=6)[1:]/len(gg);m=(p+q)/2
            grouped.append(dict(w2=module.distances(p,q)['wasserstein_2'],
                jsd=(rel_entr(p,m).sum()+rel_entr(q,m).sum())/(2*np.log(2))))
        summary.append(dict(phase=phase,arm=arm,n=len(g),accuracy=accuracy_score(y,v.argmax(1)+1),
            macro_f1=f1_score(y,v.argmax(1)+1,labels=range(1,6),average='macro',zero_division=0),
            brier=np.mean(np.sum((v-np.eye(5)[y-1])**2,axis=1)),
            mean_country_month_w2=np.mean([x['w2'] for x in grouped]),
            mean_country_month_jsd=np.mean([x['jsd'] for x in grouped])))
    pd.DataFrame(summary).to_csv(OUT/'metrics.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-api',action='store_true')
    parser.add_argument('--phase',choices=['development','evaluation'],default='development')
    parser.add_argument('--limit',type=int,default=0);parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();requests=prepare()
    if args.run_api:run(requests,args.phase,args.limit,args.workers)
    score(requests)
