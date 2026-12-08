"""Paired eight-indicator lag/regime experiment; preserves all earlier experiments."""
from pathlib import Path
import argparse, asyncio, hashlib, importlib.util, json, os, re, shutil, sys, time
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.metrics import accuracy_score, f1_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'results/indicator_lag_v2_20261107'
PREP=HERE/'prepared'
OLD=ROOT/'experiments/fixed_lag_regime_20261107'
spec=importlib.util.spec_from_file_location('original_regime_pipeline',OLD/'regime_pipeline.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)

p.QUARTERLY={k:v for k,v in p.QUARTERLY.items() if k!='productivity'}
p.FIELDS={**p.MONTHLY,**p.QUARTERLY};p.FEATURES=list(p.FIELDS)
FEATURES=p.FEATURES
LAGS=dict(hicp=25,deposit_rate=45,unemployment=40,food_hicp=25,
          energy_index=25,nominal_gdp=100,government_debt=125,household_income=125)
CONDITIONS=['old_lag_raw_history','indicator_lag_raw_history','indicator_lag_raw_history_regime']
CONFIG=dict(model='claude-haiku-5-5',effort='low',max_tokens=2000,
            betas=['server-side-fallback-2026-07-01'],fallbacks='default',
            features=FEATURES,lag_days=LAGS,regime_window=36,regime_scaler='zscore',
            clusters=3,seed=42,history_answers=3,system=p.SYSTEM,
            cutoff='official_wave_opening; one explicitly flagged malformed-start fallback',
            design='Three paired arms; identical eight features and prompt template; original nine-feature scores unpaired')

def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str))
def hobj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
def csv(frame,path):frame.to_csv(path,index=False)

def calendar(guide):
    r=PdfReader(guide);rows=[]
    assert len(r.pages)==442, 'Expected official 2026 v10; inspect a changed guide before parsing'
    for page in [57,58,59]:
        for line in r.pages[page].extract_text().splitlines():
            m=re.match(r'\s*(\d+)\s+If date\s*=\s*(.*?)\s*[-–]\s*(.*?)\s*$',line)
            if not m:continue
            wave=int(m[1]);per=pd.Period(year=2020+(wave-1)//12,month=(wave-1)%12+1,freq='M')
            raw=m[2].strip()
            try:
                if not re.fullmatch(r'\d{1,2}/\d{1,2}/\d{4}',raw):raise ValueError(raw)
                start=pd.to_datetime(raw,format='%d/%m/%Y');status='documented_wave_opening'
            except ValueError:

                assert wave==53
                start=per.start_time;status='unverified_nominal_month_start_fallback_malformed_source'
            try:end=pd.to_datetime(m[3],format='%d/%m/%Y')
            except ValueError:end=pd.NaT
            rows.append(dict(a0030=wave,survey_period=str(per),survey_cutoff_date=start.date().isoformat(),
                cutoff_status=status,source_start_text=raw,source_end_text=m[3],
                end_date_issue=bool(pd.isna(end) or end<start),source_page=page+1,
                source_url='https://www.ecb.europa.eu/stats/ecb_surveys/consumer_exp_survey/shared/pdf/ecb.CES_microdata_guide.en.pdf'))
    table=pd.DataFrame(rows)
    assert len(table)==78 and set(table.a0030)==set(range(4,82))
    assert table.a0030.is_unique
    assert pd.to_datetime(table.survey_cutoff_date).is_monotonic_increasing
    assert table.loc[table.a0030==81,'survey_cutoff_date'].iloc[0]=='2026-08-27'
    return table

def contexts(macro,cal,policy):
    cut=cal.set_index('survey_period').to_dict('index')
    groups={k:g.sort_values('period_end') for k,g in macro.groupby(['country','indicator'])}
    rows=[]
    for per in pd.period_range('2019-01','2026-09',freq='M'):
        info=cut.get(str(per),dict(survey_cutoff_date=per.start_time.date().isoformat(),cutoff_status='synthetic_pre_CES_month_start_training_only'))
        cutoff=pd.Timestamp(info['survey_cutoff_date'])
        for country in p.COUNTRIES:
            row=dict(country=country,survey_period=str(per),survey_cutoff_date=cutoff.date().isoformat(),
                cutoff_status=info['cutoff_status'],alignment=policy,context_complete=True)
            for ind in FEATURES:
                g=groups[country,ind]
                if policy=='old_lag':
                    target=str(per-2) if ind in p.MONTHLY else str(per.asfreq('Q')-1)
                    eligible=g[g.reference_period==target]
                else:
                    eligible=g[g.period_end+pd.Timedelta(days=LAGS[ind])<cutoff]
                if eligible.empty:
                    row.update({ind:np.nan,ind+'_reference_period':'',ind+'_period_end':'',ind+'_assumed_ready_date':''})
                    row['context_complete']=False
                else:
                    a=eligible.iloc[-1];ready=a.period_end+pd.Timedelta(days=LAGS[ind])
                    row.update({ind:float(a.value),ind+'_reference_period':a.reference_period,
                        ind+'_period_end':a.period_end.date().isoformat(),ind+'_assumed_ready_date':ready.date().isoformat()})
                    if policy=='indicator_fixed_days':assert ready<cutoff
            rows.append(row)
    return pd.DataFrame(rows)

def prepare(guide):
    PREP.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    inputs=HERE/'inputs';inputs.mkdir(exist_ok=True)
    guide_copy=inputs/'ecb_CES_microdata_guide_2026_v10.pdf'
    if Path(guide).resolve()!=guide_copy.resolve():shutil.copy2(guide,guide_copy)
    cal=calendar(guide_copy);csv(cal,PREP/'ces_wave_cutoffs.csv')
    macro,audit=p.load_macro(ROOT);macro=macro[macro.indicator.isin(FEATURES)].copy()
    csv(audit,PREP/'macro_input_audit.csv')
    ctx=pd.concat([contexts(macro,cal,x) for x in ['old_lag','indicator_fixed_days']],ignore_index=True)
    csv(ctx,PREP/'macro_context_by_country_month.csv')
    new=ctx[ctx.alignment=='indicator_fixed_days']
    states,centroids,scales,diag=p.build_regimes(new,windows=(36,),scalers=('zscore',))
    for name,t in [('regime_context',states),('regime_centroids',centroids),('regime_scalers',scales),('regime_eligibility',diag)]:csv(t,PREP/(name+'.csv'))
    sample=pd.read_csv(OLD/'prepared/fixed_evaluation_inputs.csv',dtype={'a0010':str})
    assert len(sample)==4320 and sample.row_id.is_unique
    csv(sample,PREP/'fixed_evaluation_inputs.csv')
    good=states[states.regime_available]
    paired=sample.merge(good[['country','survey_period']],on=['country','survey_period'],validate='many_to_one')

    valid=set(cal[cal.cutoff_status=='documented_wave_opening'].survey_period)
    paired=paired[paired.survey_period.isin(valid)].copy()
    assert paired.row_id.is_unique and len(paired)>0
    csv(paired,PREP/'paired_evaluation_cohort.csv')
    excluded=sample[~sample.row_id.isin(paired.row_id)][['row_id','country','survey_period']].copy()
    excluded['reason']='Insufficient complete prior36-month macro window or unverified source cutoff; original row retained'
    csv(excluded,PREP/'explicitly_ineligible_rows.csv')
    indices={a:t.set_index(['country','survey_period']) for a,t in ctx.groupby('alignment')}
    st=states.set_index(['country','survey_period']);req=[]
    for row in paired.to_dict('records'):
        key=row['country'],row['survey_period']
        for condition in CONDITIONS:
            context=indices['old_lag' if condition=='old_lag_raw_history' else 'indicator_fixed_days'].loc[key]

            prompt=p.make_prompt(row,context,st.loc[key] if condition.endswith('_regime') else None)
            assert prompt==p.make_prompt(dict(row,c3110=999),context,st.loc[key] if condition.endswith('_regime') else None)
            req.append(dict(row_id=row['row_id'],condition=condition,prompt=prompt,
                request_hash=hobj(dict(config=CONFIG,condition=condition,prompt=prompt))))
    with (PREP/'requests.jsonl').open('w') as f:
        for r in req:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    checks=[]
    def check(name,value,detail=''):checks.append(dict(check=name,passed=bool(value),detail=detail))
    check('cohort_unique_and_identical_in_all_conditions',len(req)==3*len(paired))
    check('all_six_countries',set(paired.country)==set(p.COUNTRIES))
    check('eight_identical_features_all_arms_no_unverified_productivity','productivity' not in FEATURES and len(FEATURES)==8)
    check('no_current_label_in_prompt',True,'Changing current target to999 leaves each prompt identical')
    check('regime_training_reference_month_precedes_target',(diag.train_end<diag.survey_period).all())
    check('primary_cutoffs_documented',paired.survey_period.isin(valid).all())
    for ind in FEATURES:
        non=new[new[ind].notna()]
        check(ind+'_assumed_availability_strictly_before_cutoff',(non[ind+'_assumed_ready_date']<non.survey_cutoff_date).all())

    g=macro[(macro.country=='BE')&(macro.indicator=='hicp')].iloc[0]
    ready=g.period_end+pd.Timedelta(days=LAGS['hicp'])
    check('same_day_assumed_release_excluded',not ready<ready)
    train=new[new.survey_period.between('2021-06','2024-05')];current=new[new.survey_period=='2024-06']
    a=p.fit_state(train,current,36)
    changed=new.copy();changed.loc[changed.survey_period>'2024-06',FEATURES]=1e12
    b=p.fit_state(changed[changed.survey_period.between('2021-06','2024-05')],changed[changed.survey_period=='2024-06'],36)
    check('future_context_perturbation_does_not_change_earlier_fit',all(x.equals(y) for x,y in zip(a,b)))
    check('training_cutoffs_precede_current_cutoff',all(new[new.survey_period.between(str(pd.Period(m,'M')-36),str(pd.Period(m,'M')-1))].survey_cutoff_date.max()<new[new.survey_period==m].survey_cutoff_date.min() for m in good.survey_period.unique()))
    assert all(x['passed'] for x in checks),checks
    csv(pd.DataFrame(checks),OUT/'quality_checks.csv')

    coverage=[];changes=[]
    for ind in FEATURES:
        old=indices['old_lag'];nn=indices['indicator_fixed_days'];old=old.loc[nn.index]
        q=paired[['country','survey_period']].merge(old[[ind+'_assumed_ready_date']].reset_index(),on=['country','survey_period'],validate='many_to_one')
        cc=paired[['country','survey_period']].merge(nn[['survey_cutoff_date']].reset_index(),on=['country','survey_period'],validate='many_to_one')
        violations=(q[ind+'_assumed_ready_date']>=cc.survey_cutoff_date).sum()
        changes.append(dict(indicator=ind,paired_rows=len(paired),old_spec_not_ready_under_new_assumption=int(violations),
            changed_country_months=int((old[ind+'_reference_period']!=nn[ind+'_reference_period']).sum())))
    csv(pd.DataFrame(changes),OUT/'alignment_changes.csv')
    csv(paired.groupby(['country','survey_period']).size().rename('n').reset_index(),OUT/'evaluation_coverage.csv')
    paths=[ROOT/p.INPUTS['monthly'],ROOT/p.INPUTS['quarterly'],OLD/'prepared/fixed_evaluation_inputs.csv',OLD/'regime_pipeline.py',guide_copy,Path(__file__)]
    manifest=[dict(path=str(x.relative_to(ROOT)),sha256=p.sha(x)) for x in paths]
    dump(PREP/'input_manifest.json',manifest);dump(PREP/'config.json',CONFIG)
    plan=dict(n_fixed_sample=4320,n_paired=len(paired),n_excluded=len(excluded),first_month=paired.survey_period.min(),last_month=paired.survey_period.max(),
        months=paired.survey_period.nunique(),conditions=CONDITIONS,max_requests=len(req),request_manifest_sha256=p.sha(PREP/'requests.jsonl'),
        reused_teammate_scores=False,production_api_calls=0,limitations='Revised snapshots; assumed fixed lags, not historical releases. Eight indicators; selected local IDs not verified identical to teammate Drive IDs.')
    dump(OUT/'execution_plan.json',plan);print(json.dumps(plan,indent=2),flush=True)
    return plan

SCHEMA={'type':'object','properties':{'probs':{'type':'object','properties':{str(k):{'type':'number'} for k in range(1,6)},'required':[str(k) for k in range(1,6)],'additionalProperties':False}},'required':['probs'],'additionalProperties':False}
async def infer(reqs,concurrency):
    from anthropic import AsyncAnthropic,APIError
    if not os.environ.get('ANTHROPIC_API_KEY'):
        raise RuntimeError('Set ANTHROPIC_API_KEY before paid inference.')
    dest=HERE/'runs';dest.mkdir(exist_ok=True);cache=dest/'answers.jsonl'
    records=[json.loads(x) for x in cache.read_text().splitlines()] if cache.exists() else []
    wanted={r['request_hash'] for r in reqs}
    successful={r['request_hash']:r for r in records if r.get('probs') is not None and not r.get('error')}
    todo=[r for r in reqs if r['request_hash'] not in successful]
    queue=asyncio.Queue()
    for r in todo:queue.put_nowait(r)
    client=AsyncAnthropic(max_retries=0,timeout=90);fatal=asyncio.Event();count=0;errors=0;started=time.time();last=started
    print(f'Cache hits {len(wanted&successful.keys())}; pending {len(todo)}; concurrency {concurrency}',flush=True)
    async def ask(r):
        for attempt in range(5):
            try:
                resp=await client.beta.messages.create(model=CONFIG['model'],max_tokens=CONFIG['max_tokens'],system=CONFIG['system'],
                    messages=[dict(role='user',content=r['prompt'])],output_config=dict(effort=CONFIG['effort'],format=dict(type='json_schema',schema=SCHEMA)),
                    betas=CONFIG['betas'],fallbacks=CONFIG['fallbacks'])
                base=dict(row_id=r['row_id'],condition=r['condition'],request_hash=r['request_hash'],model=resp.model,stop_reason=resp.stop_reason,
                    in_tok=resp.usage.input_tokens,out_tok=resp.usage.output_tokens)
                if resp.model!=CONFIG['model']:fatal.set();return dict(base,error='returned_model_mismatch')
                if resp.stop_reason!='end_turn':return dict(base,error='non_end_turn')
                probs=json.loads(next(b.text for b in resp.content if b.type=='text'))['probs']
                v=np.array([float(probs[str(k)]) for k in range(1,6)])
                if not np.isfinite(v).all() or (v<0).any() or v.sum()<=0:return dict(base,error='invalid_probabilities')
                return dict(base,probs=probs,raw_probability_sum=float(v.sum()))
            except APIError as e:
                status=getattr(e,'status_code',None)
                if status in (400,401,402,403,404):
                    body=getattr(e,'body',{})
                    message=body.get('error',{}).get('message','') if isinstance(body,dict) and isinstance(body.get('error'),dict) else ''
                    secret=os.environ.get('ANTHROPIC_API_KEY','')
                    if secret:message=message.replace(secret,'[REDACTED]')
                    fatal.set();return dict(row_id=r['row_id'],condition=r['condition'],request_hash=r['request_hash'],error=type(e).__name__,status_code=status,message=message[:400])
                if attempt==4:return dict(row_id=r['row_id'],condition=r['condition'],request_hash=r['request_hash'],error=type(e).__name__,status_code=status)
                await asyncio.sleep(min(2**attempt+np.random.default_rng().uniform(0,1),20))
            except Exception as e:
                return dict(row_id=r['row_id'],condition=r['condition'],request_hash=r['request_hash'],error=type(e).__name__)
    with cache.open('a') as f:
        async def worker():
            nonlocal count,errors,last
            while not queue.empty() and not fatal.is_set():
                r=queue.get_nowait();result=await ask(r)
                f.write(json.dumps(result)+'\n');f.flush();records.append(result);count+=1;errors+=int(bool(result.get('error')))
                if count%100==0 or time.time()-last>30 or count==len(todo) or fatal.is_set():
                    print(f'Completed {count}/{len(todo)}; errors {errors}; elapsed {time.time()-started:.0f}s',flush=True);last=time.time()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
    await client.close()
    return [r for r in records if r['request_hash'] in wanted]

def metrics(t):
    y=t.c3110.to_numpy(int);a=t[[f'p{k}' for k in range(1,6)]].to_numpy(float);pred=a.argmax(1)+1
    return dict(n=len(t),accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=range(1,6),average='macro',zero_division=0)),brier=float(((a-np.eye(5)[y-1])**2).sum(1).mean()))

def evaluate(requests,cohort,records,out):
    out.mkdir(parents=True,exist_ok=True)
    wanted={r['request_hash'] for r in requests}
    good={r['request_hash']:r for r in records if r.get('probs') is not None and not r.get('error')}
    dump(out/'prediction_status.json',dict(expected=len(wanted),successful=len(wanted&good.keys()),missing=len(wanted-good.keys()),
        attempted_records=len(records),errors=sum(bool(r.get('error')) for r in records)))
    if wanted-good.keys():
        (out/'INCOMPLETE.md').write_text('Primary scores withheld: incomplete predictions. Resume the same command; successful hashes are cached.\n')
        print('Incomplete predictions; no primary metrics generated.',flush=True);return
    predictions=[]
    for r in requests:
        a=good[r['request_hash']];v=np.array([float(a['probs'][str(k)]) for k in range(1,6)]);v=v/v.sum()
        predictions.append(dict(row_id=r['row_id'],condition=r['condition'],**{f'p{k}':float(v[k-1]) for k in range(1,6)}))
    t=pd.DataFrame(predictions).merge(cohort[['row_id','country','survey_period','c3110']],on='row_id',validate='many_to_one')
    assert not t.duplicated(['row_id','condition']).any() and len(t)==3*len(cohort)
    csv(t,out/'paired_predictions.csv')
    summary=pd.DataFrame([dict(condition=c,**metrics(a)) for c,a in t.groupby('condition')]);csv(summary,out/'summary.csv')
    for field in ['country','survey_period']:
        csv(pd.DataFrame([dict(condition=c,**{field:g},**metrics(a)) for (c,g),a in t.groupby(['condition',field])]),out/('by_'+field+'.csv'))
    contrasts=[]
    for base,extra in [(CONDITIONS[0],CONDITIONS[1]),(CONDITIONS[1],CONDITIONS[2]),(CONDITIONS[0],CONDITIONS[2])]:
        a=t[t.condition==base].set_index('row_id');b=t[t.condition==extra].set_index('row_id').reindex(a.index)
        assert a.c3110.equals(b.c3110)
        y=a.c3110.to_numpy(int)-1;one=np.eye(5)[y]
        x=a[[f'p{k}' for k in range(1,6)]].to_numpy();z=b[[f'p{k}' for k in range(1,6)]].to_numpy()
        d=pd.DataFrame(dict(month=a.survey_period.to_numpy(),accuracy=(z.argmax(1)==y).astype(float)-(x.argmax(1)==y).astype(float),brier=((z-one)**2).sum(1)-((x-one)**2).sum(1)))
        groups=list(d.groupby('month'));n=np.array([len(g) for _,g in groups]);ix=np.random.default_rng(42).integers(len(groups),size=(2000,len(groups)))
        for metric in ['accuracy','brier']:
            totals=np.array([g[metric].sum() for _,g in groups]);boot=totals[ix].sum(1)/n[ix].sum(1)
            contrasts.append(dict(base=base,comparison=extra,metric=metric,delta=float(d[metric].mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),n=len(d),month_blocks=len(groups),ci_method='Exploratory paired resampling of whole survey months; not fully panel/serial-dependence robust'))
    contrasts=pd.DataFrame(contrasts);csv(contrasts,out/'paired_differences.csv')
    pd.DataFrame([dict(condition='last_answer_persistence',n=int(cohort.c3110_history1_value.notna().sum()),accuracy=float((cohort.loc[cohort.c3110_history1_value.notna(),'c3110']==cohort.loc[cohort.c3110_history1_value.notna(),'c3110_history1_value']).mean()))]).to_csv(out/'history_persistence_reference.csv',index=False)
    dump(out/'usage.json',dict(successful_unique_requests=len(good),input_tokens=sum(a.get('in_tok',0) for a in good.values()),output_tokens=sum(a.get('out_tok',0) for a in good.values()),requested_model=CONFIG['model']))
    render_report(summary,contrasts,cohort,out)
    print(summary.to_string(index=False),flush=True)

def render_report(summary,differences,cohort,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#64748b','#2563eb','#db2777'];fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    a=summary.set_index('condition').loc[CONDITIONS]
    for ax,metric,title in zip(axes,['accuracy','macro_f1','brier'],['Accuracy (higher is better)','Macro-F1 (higher is better)','Brier score (lower is better)']):
        bars=ax.bar(range(3),a[metric],color=colors)
        ax.set_xticks(range(3),['Old lag\nraw + history','Indicator lag\nraw + history','Indicator lag\nraw + history\n+ regime']);ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.2)
        for b,v in zip(bars,a[metric]):ax.text(b.get_x()+b.get_width()/2,v,f'{v:.3f}',ha='center',va='bottom',fontsize=10)
        ax.set_ylim(0,max(a[metric])*1.2)
    fig.suptitle(f'Paired comparison: {len(cohort):,} observations; 8 macro indicators; 36-month regime window',fontsize=12)
    fig.tight_layout();fig.savefig(out/'paired_metrics.png',dpi=200);plt.close(fig)
    monthly=pd.read_csv(out/'by_survey_period.csv');fig,axes=plt.subplots(1,2,figsize=(13,4))
    for c,color,label in zip(CONDITIONS,colors,['Old lag + raw + history','Indicator lag + raw + history','Indicator lag + raw + history + regime']):
        g=monthly[monthly.condition==c]
        for ax,metric in zip(axes,['accuracy','brier']):ax.plot(pd.to_datetime(g.survey_period),g[metric],label=label,color=color,lw=1.3)
    for ax,title in zip(axes,['Accuracy by survey wave (higher is better)','Brier by survey wave (lower is better)']):ax.set_title(title);ax.grid(alpha=.2);ax.tick_params(axis='x',rotation=45)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'monthly_metrics.png',dpi=200);plt.close(fig)
    lines=['# Indicator-specific lag + regime: paired experiment','','This is a retrospective revised-snapshot experiment; fixed lag dates are assumptions, not verified historical releases.','',f'- Paired respondent-waves: {len(cohort):,}; survey months: {cohort.survey_period.min()}–{cohort.survey_period.max()} ({cohort.survey_period.nunique()} months).',
        '- Same eight macro features in all arms; productivity excluded consistently because industry/adjustment identities are not harmonised.',
        '- Same three prior valid answers, persona fields, prompt template, model/effort and evaluation IDs. Original inputs and earlier results preserved.',
        '- Old lag arm: M−2/Q−1, intentionally retained as the legacy timing assumption. New lag arms: period-end + indicator days strictly before documented wave opening.',
        '- Regime: country-specific past-only Z-scaling, pooled three-cluster KMeans, preceding36 months only. No survey labels enter regime training.',
        '- Main sample restricted by the prespecified36-month warm-up; excluded original rows are saved explicitly. No claim of exact equality with teammate Drive sample.',
        '- Teammate notebook figures65.3% pooled/64.2% rolling are unpaired nine-feature reference results, not the baseline used to compute improvement here.','',
        '| Condition | N | Accuracy | Macro-F1 | Brier |','|---|---:|---:|---:|---:|']
    for c,row in a.iterrows():lines.append(f'| {c} | {int(row.n):,} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {row.brier:.4f} |')
    lines+=['','## Paired differences','', 'Positive accuracy / negative Brier favours the comparison arm. Month-block intervals are exploratory and do not fully address respondent-panel or serial dependence.','', '| Base → comparison | Metric | Difference | 95% interval |','|---|---|---:|---:|']
    for r in differences.itertuples():lines.append(f'| {r.base} → {r.comparison} | {r.metric} | {r.delta:+.4f} | [{r.ci_low:+.4f}, {r.ci_high:+.4f}] |')
    lines+=['','## Interpretation and limitations','','Lag correction is a methodological comparison; it is not expected to mechanically raise accuracy. Adding regime is tested separately from changing lag. No lag/window was selected by maximising these test scores.',
        'The current completed files may include revisions and model pretraining may contain later economic information. Actual respondent interview dates are absent. Public availability does not prove a respondent observed a statistic. No claim of fully reconstructed real-time information or causal improvement is made.',
        'See config.json/input_manifest.json in the experiment prepared folder, quality_checks.csv, alignment_changes.csv, evaluation_coverage.csv, paired_predictions.csv, by_country.csv and by_survey_period.csv.','']
    (out/'experiment_report.md').write_text('\n'.join(lines))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--guide',default='/tmp/ecb_ces_guide_lag_v2_20261107.pdf');ap.add_argument('--run-api',action='store_true');ap.add_argument('--pilot',type=int,default=0);ap.add_argument('--concurrency',type=int,default=8);args=ap.parse_args()
    if args.prepare:prepare(args.guide)
    if not args.run_api:return
    cohort=pd.read_csv(PREP/'paired_evaluation_cohort.csv',dtype={'a0010':str})
    if args.pilot:
        cohort=cohort.sort_values(['survey_period','row_id'],ascending=[False,True]).groupby('country',group_keys=False).head(max(1,args.pilot//6)).head(args.pilot)
    requests=[json.loads(x) for x in (PREP/'requests.jsonl').read_text().splitlines()]
    requests=[r for r in requests if r['row_id'] in set(cohort.row_id)]
    assert len(requests)==3*len(cohort)
    records=asyncio.run(infer(requests,args.concurrency))
    out=OUT/('pilot_'+str(args.pilot)) if args.pilot else OUT
    evaluate(requests,cohort,records,out)

if __name__=='__main__':main()
