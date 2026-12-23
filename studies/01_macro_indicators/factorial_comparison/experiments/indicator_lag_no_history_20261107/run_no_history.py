"""No-history paired experiment; reuses frozen macro alignment/regimes, not history answers."""
from pathlib import Path
import argparse,asyncio,importlib.util,json,sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'experiments/indicator_lag_v2_20261107'
spec=importlib.util.spec_from_file_location('lag_v2_reused',BASE/'experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
PREP=HERE/'prepared'
OUT=ROOT/'results/indicator_lag_no_history_20261107'
CONDITIONS=['no_history_raw_macro','no_history_raw_macro_regime']
SYSTEM=e.p.SYSTEM.replace('Use prior answers, their timing, the raw macroeconomic context, and the respondent profile.',
                         'Use the raw macroeconomic context and the respondent profile.')
assert SYSTEM!=e.p.SYSTEM and 'prior answers' not in SYSTEM.lower()
CONFIG=dict(e.CONFIG,system=SYSTEM,history_answers=0,
    cutoff='official_wave_opening; wave53 cross-verified in official guide p276',
    design='Two paired arms without respondent answer history; frozen eight-indicator alignment and36-month regimes')

e.HERE=HERE;e.CONFIG=CONFIG

def prompt(row,context,state=None):
    text=e.p.make_prompt(row,context,state,include_macro=True,include_history=False)
    history_instruction=('Previous answers describe expectations at those earlier dates, not observed financial outcomes. '
        'Use their timing together with the profile and macroeconomic context to predict the current answer. ')
    assert text.count(history_instruction)==1
    text=text.replace(history_instruction,'Use the respondent profile and macroeconomic context to predict the current answer. ')
    assert 'Previous answers' not in text and 'months before this survey' not in text
    return text

def prepare():
    PREP.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    source=BASE/'expanded_prepared'
    original=pd.read_csv(source/'paired_evaluation_cohort.csv',dtype={'a0010':str})
    columns=['row_id','a0010','a0030','country','survey_period','c3110',*e.p.PERSONA_FIELDS.values()]
    cohort=original[columns].copy()
    assert len(cohort)==2940 and cohort.row_id.is_unique and cohort.survey_period.nunique()==49
    assert not any('history' in col for col in cohort.columns)
    contexts=pd.read_csv(source/'macro_context_by_country_month.csv')
    contexts=contexts[contexts.alignment=='indicator_fixed_days'].copy()
    states=pd.read_csv(BASE/'prepared/regime_context.csv')
    assert set(states.alignment)=={'indicator_fixed_days'}
    context=contexts.set_index(['country','survey_period']);state=states.set_index(['country','survey_period'])
    requests=[];checks=[]
    def check(name,ok,detail=''):checks.append(dict(check=name,passed=bool(ok),detail=detail))
    for row in cohort.to_dict('records'):
        key=row['country'],row['survey_period'];c=context.loc[key];s=state.loc[key]
        assert c.context_complete and s.regime_available and s.window_months==36 and s.scaler=='zscore'
        for condition in CONDITIONS:
            st=s if condition.endswith('_regime') else None
            text=prompt(row,c,st)

            assert text==prompt(dict(row,c3110=999,c3110_history1_value=5,c3110_history1_period='1900-01'),c,st)
            requests.append(dict(row_id=row['row_id'],condition=condition,prompt=text,
                request_hash=e.hobj(dict(config=CONFIG,condition=condition,prompt=text))))
    assert len(requests)==5880
    check('same2940_IDs_as_previous_history_comparison',set(cohort.row_id)==set(original.row_id))
    check('all_six_countries_equal_counts',cohort.groupby('country').size().eq(490).all())
    check('no_answer_history_columns_in_scoring_cohort',not any('history' in x for x in cohort.columns))
    check('target_or_injected_history_does_not_change_any_prompt',True)
    check('no_prior_answer_text_in_any_prompt',all('Previous answers' not in r['prompt'] for r in requests))
    check('no_history_instruction_in_shared_system','prior answers' not in SYSTEM.lower())
    for ind in e.FEATURES:
        c=contexts[contexts[ind].notna()]
        check(ind+'_assumed_ready_date_strictly_before_cutoff',(c[ind+'_assumed_ready_date']<c.survey_cutoff_date).all())
    check('regime_training_ends_before_test_month',(states.train_end<states.survey_period).all())
    check('same_eight_macro_features_no_productivity',len(e.FEATURES)==8 and 'productivity' not in e.FEATURES)
    check('all_macro_contexts_unique',not contexts.duplicated(['country','survey_period']).any())
    old_manifest=json.loads((BASE/'prepared/input_manifest.json').read_text())
    check('previous_experiment_inputs_and_code_unchanged',all(e.p.sha(ROOT/x['path'])==x['sha256'] for x in old_manifest))
    assert all(x['passed'] for x in checks)
    e.csv(pd.DataFrame(checks),OUT/'preparation_quality_checks.csv')
    e.csv(cohort,PREP/'evaluation_cohort.csv')
    e.csv(contexts,PREP/'macro_contexts.csv');e.csv(states,PREP/'regime_contexts.csv')
    with (PREP/'requests.jsonl').open('w') as f:
        for r in requests:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    e.dump(PREP/'config.json',CONFIG)
    paths=[source/'paired_evaluation_cohort.csv',source/'macro_context_by_country_month.csv',BASE/'prepared/regime_context.csv',BASE/'experiment.py',Path(__file__)]
    e.dump(PREP/'input_manifest.json',[dict(path=str(x.relative_to(ROOT)),sha256=e.p.sha(x)) for x in paths])
    plan=dict(n=2940,months=49,first_month=cohort.survey_period.min(),last_month=cohort.survey_period.max(),
        conditions=CONDITIONS,history_provided=False,respondent_history_columns=0,macro_features=e.FEATURES,
        regime_window_months=36,n_prediction_rows=5880,unique_model_inputs=len({r['request_hash'] for r in requests}),
        source_cohort_identical_to_history_experiment=True,source_data_overwritten=False,API_calls_at_preparation=0)
    e.dump(OUT/'execution_plan.json',plan);print(json.dumps(plan,indent=2),flush=True)

def evaluate(requests,cohort,records,out):
    out.mkdir(parents=True,exist_ok=True)
    wanted={r['request_hash'] for r in requests}
    good={r['request_hash']:r for r in records if r.get('probs') is not None and not r.get('error')}
    e.dump(out/'prediction_status.json',dict(prediction_rows=len(requests),expected_unique_inputs=len(wanted),successful_unique_inputs=len(wanted&good.keys()),missing_unique_inputs=len(wanted-good.keys())))
    if wanted-good.keys():
        print('Incomplete predictions; scores withheld. Resume the same command.',flush=True);return
    predictions=[]
    for r in requests:
        raw=good[r['request_hash']];a=np.array([float(raw['probs'][str(k)]) for k in range(1,6)])
        assert np.isfinite(a).all() and (a>=0).all() and (a<=1).all() and a.sum()>0
        a=a/a.sum()
        predictions.append(dict(row_id=r['row_id'],condition=r['condition'],**{f'p{k}':float(a[k-1]) for k in range(1,6)}))
    t=pd.DataFrame(predictions).merge(cohort[['row_id','country','survey_period','c3110']],on='row_id',validate='many_to_one')
    assert len(t)==2*len(cohort) and not t.duplicated(['row_id','condition']).any()
    e.csv(t,out/'paired_predictions.csv')
    summary=pd.DataFrame([dict(condition=c,**e.metrics(a)) for c,a in t.groupby('condition')]);e.csv(summary,out/'summary.csv')
    for field in ['country','survey_period']:
        e.csv(pd.DataFrame([dict(condition=c,**{field:g},**e.metrics(a)) for (c,g),a in t.groupby(['condition',field])]),out/('by_'+field+'.csv'))
    a=t[t.condition==CONDITIONS[0]].set_index('row_id');b=t[t.condition==CONDITIONS[1]].set_index('row_id').reindex(a.index)
    assert a.c3110.equals(b.c3110)
    y=a.c3110.to_numpy(int)-1;x=a[[f'p{k}' for k in range(1,6)]].to_numpy();z=b[[f'p{k}' for k in range(1,6)]].to_numpy();one=np.eye(5)[y]
    d=pd.DataFrame(dict(month=a.survey_period.to_numpy(),accuracy=(z.argmax(1)==y).astype(float)-(x.argmax(1)==y).astype(float),brier=((z-one)**2).sum(1)-((x-one)**2).sum(1)))
    groups=list(d.groupby('month'));n=np.array([len(g) for _,g in groups]);ix=np.random.default_rng(42).integers(len(groups),size=(2000,len(groups)));diff=[]
    for metric in ['accuracy','brier']:
        sums=np.array([g[metric].sum() for _,g in groups]);boot=sums[ix].sum(1)/n[ix].sum(1)
        diff.append(dict(comparison='no_history_regime_minus_no_history_raw',metric=metric,delta=float(d[metric].mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),n=len(d),months=len(groups)))
    difference=pd.DataFrame(diff);e.csv(difference,out/'paired_differences.csv')

    hist=pd.read_csv(ROOT/'results/indicator_lag_v2_20261107/expanded_49_months/paired_predictions.csv')
    hist=hist[hist.condition.isin(['indicator_lag_raw_history','indicator_lag_raw_history_regime'])].copy()
    for _,g in hist.groupby('condition'):
        assert set(g.row_id)==set(cohort.row_id)
        target=g[['row_id','c3110']].merge(cohort[['row_id','c3110']],on='row_id',suffixes=('_old','_now'),validate='one_to_one')
        assert target.c3110_old.equals(target.c3110_now)
    hist['condition']=hist.condition.map(dict(indicator_lag_raw_history='with_history_raw_macro',indicator_lag_raw_history_regime='with_history_raw_macro_regime'))
    all_predictions=pd.concat([t,hist],ignore_index=True)
    four=pd.DataFrame([dict(condition=c,**e.metrics(g)) for c,g in all_predictions.groupby('condition')]);e.csv(four,out/'four_condition_summary.csv')
    checks=[]
    def check(name,ok):checks.append(dict(check=name,passed=bool(ok)))
    check('all_expected_predictions_present',not wanted-good.keys())
    check('no_duplicate_respondent_condition',not t.duplicated(['row_id','condition']).any())
    check('same2940_rows_in_both_arms',all(set(g.row_id)==set(cohort.row_id) for _,g in t.groupby('condition')))
    check('returned_model_matches_requested',{r['model'] for r in good.values()}=={CONFIG['model']})
    for c,g in t.groupby('condition'):
        arr=g[[f'p{k}' for k in range(1,6)]].to_numpy();yy=g.c3110.to_numpy(int)-1
        check(c+'_probability_vectors_valid',np.isfinite(arr).all() and (arr>=0).all() and np.allclose(arr.sum(1),1))
        expected=summary.set_index('condition').loc[c]
        check(c+'_independent_accuracy_brier',abs(np.mean(arr.argmax(1)==yy)-expected.accuracy)<1e-12 and abs(np.mean(np.sum(arr*arr,axis=1)-2*arr[np.arange(len(yy)),yy]+1)-expected.brier)<1e-12)
    manifest=json.loads((PREP/'input_manifest.json').read_text())
    check('all_frozen_inputs_and_producer_hashes_unchanged',all(e.p.sha(ROOT/x['path'])==x['sha256'] for x in manifest))
    assert all(x['passed'] for x in checks);e.csv(pd.DataFrame(checks),out/'final_quality_checks.csv')
    e.dump(out/'usage.json',dict(unique_successful_model_inputs=len(good),prediction_rows=len(requests),input_tokens=sum(r.get('in_tok',0) for r in good.values()),output_tokens=sum(r.get('out_tok',0) for r in good.values())))
    render(summary,four,difference,t,out)
    print(summary.to_string(index=False),flush=True);print(difference.to_string(index=False),flush=True)

def render(summary,four,difference,predictions,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a=summary.set_index('condition').loc[CONDITIONS]
    fig,axes=plt.subplots(1,3,figsize=(10,3.6))
    for ax,metric,title in zip(axes,['accuracy','macro_f1','brier'],['Accuracy (higher is better)','Macro-F1 (higher is better)','Brier (lower is better)']):
        bars=ax.bar(range(2),a[metric],color=['#2563eb','#db2777'])
        ax.set_xticks(range(2),['Raw macro\nNo history','Raw macro + regime\nNo history']);ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.2);ax.set_ylim(0,max(a[metric])*1.2)
        for bar,v in zip(bars,a[metric]):ax.text(bar.get_x()+bar.get_width()/2,v,f'{v:.4f}',ha='center',va='bottom',fontsize=10)
    fig.suptitle('No respondent history: paired comparison on '+str(int(a.n.iloc[0]))+' observations',fontsize=12)
    fig.tight_layout();fig.savefig(out/'no_history_paired_metrics.png',dpi=200);plt.close(fig)
    raw=a.loc[CONDITIONS[0]];reg=a.loc[CONDITIONS[1]];ci=difference[difference.metric=='accuracy'].iloc[0]
    lines=['# Updated lag and regime without respondent history', '',
        'Both conditions use the same eight raw macro inputs and persona traits; neither receives prior respondent answers.',
        'Current regimes use a 36-month rolling three-cluster K-means model.', '',
        '| Condition | N | Accuracy | Macro-F1 | Brier |', '|---|---:|---:|---:|---:|',
        f'| Raw macro | {int(raw.n)} | {raw.accuracy:.2%} | {raw.macro_f1:.4f} | {raw.brier:.4f} |',
        f'| Raw macro + regime | {int(reg.n)} | {reg.accuracy:.2%} | {reg.macro_f1:.4f} | {reg.brier:.4f} |', '',
        f'Accuracy difference: {(reg.accuracy-raw.accuracy)*100:+.2f} percentage points.',
        f'Exploratory month-block 95% interval: [{ci.ci_low*100:+.2f}, {ci.ci_high*100:+.2f}] percentage points.',
        'Revised snapshots plus fixed lags remain retrospective approximations.',
        'History comparisons also change history-specific instructions; these are not pure single-field ablations.']
    (out/'NO_HISTORY_REPORT.md').write_text('\n'.join(lines))
    (out/'TA_REPORT_PARAGRAPH.txt').write_text(f'We separately tested the regime extension without respondent answer history. On the same2,940 respondent-wave observations, persona plus raw macro inputs aligned using indicator-specific fixed lags achieved{raw.accuracy:.2%} accuracy, compared with{reg.accuracy:.2%} after adding a36-month descriptive regime. Macro-F1 was{raw.macro_f1:.4f} versus{reg.macro_f1:.4f}, and Brier scores were{raw.brier:.4f} versus{reg.brier:.4f}. No past respondent answers were supplied in either condition. This remains a retrospective fixed-lag comparison using revised macroeconomic snapshots.\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run-api',action='store_true');ap.add_argument('--score-only',action='store_true');ap.add_argument('--pilot',type=int,default=0);ap.add_argument('--concurrency',type=int,default=12);args=ap.parse_args()
    if args.prepare:prepare()
    if not args.run_api and not args.score_only:return
    assert not (args.run_api and args.score_only), 'Use either --run-api or --score-only'
    cohort=pd.read_csv(PREP/'evaluation_cohort.csv',dtype={'a0010':str})
    if args.pilot:cohort=cohort.sort_values(['survey_period','row_id'],ascending=[False,True]).groupby('country',group_keys=False).head(max(1,args.pilot//6)).head(args.pilot)
    req=[json.loads(x) for x in (PREP/'requests.jsonl').read_text().splitlines()]
    selected=set(cohort.row_id);req=[r for r in req if r['row_id'] in selected]
    assert len(req)==2*len(cohort)

    unique=list({r['request_hash']:r for r in req}.values())
    if args.score_only:
        wanted={r['request_hash'] for r in unique}
        records=[json.loads(x) for x in (HERE/'runs/answers.jsonl').read_text().splitlines()]
        records=[r for r in records if r['request_hash'] in wanted]
    else:records=asyncio.run(e.infer(unique,args.concurrency))
    if args.pilot:
        e.dump(OUT/'pilot_status.json',dict(requested_unique=len(unique),successful_unique=len({r['request_hash'] for r in records if r.get('probs') is not None and not r.get('error')}),scores_withheld='Pilot validates execution only; no model selection'))
    else:evaluate(req,cohort,records,OUT)

if __name__=='__main__':main()
