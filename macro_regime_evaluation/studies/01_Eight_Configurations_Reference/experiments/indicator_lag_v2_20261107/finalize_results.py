"""Independent final audit and Chinese summary after both inference stages finish."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import experiment as e

OUT=e.OUT/'expanded_49_months'
LABELS=dict(old_lag_raw_history='Legacy lag + raw macro + history',indicator_lag_raw_history='Updated lag + raw macro + history',indicator_lag_raw_history_regime='Updated lag + raw macro + history + regime')

def main():
    status=json.loads((OUT/'prediction_status.json').read_text());assert status['missing']==0 and status['successful']==status['expected']
    t=pd.read_csv(OUT/'paired_predictions.csv');s=pd.read_csv(OUT/'summary.csv').set_index('condition')
    assert len(t)==8820 and t.row_id.nunique()==2940 and not t.duplicated(['row_id','condition']).any()
    assert t.drop_duplicates('row_id').groupby('country').size().eq(490).all()
    keys={c:set(g.row_id) for c,g in t.groupby('condition')};assert len(set(map(frozenset,keys.values())))==1
    quality=[]
    def check(name,ok,detail=''):quality.append(dict(check=name,passed=bool(ok),detail=detail))
    for c,g in t.groupby('condition'):
        a=g[[f'p{k}' for k in range(1,6)]].to_numpy();y=g.c3110.to_numpy(int)-1
        assert np.isfinite(a).all() and (a>=0).all() and (a<=1).all() and np.allclose(a.sum(1),1)
        accuracy=float(np.mean(a.argmax(1)==y));brier=float(np.mean(np.sum(a*a,axis=1)-2*a[np.arange(len(y)),y]+1))
        check(c+'_independent_accuracy_brier',abs(accuracy-s.loc[c,'accuracy'])<1e-12 and abs(brier-s.loc[c,'brier'])<1e-12)
    labels=pd.read_csv(e.ROOT/e.p.INPUTS['labels'],usecols=['a0010','a0030','target_value'],dtype={'a0010':str})
    labels['row_id']=labels.a0010+'_w'+labels.a0030.astype(str)
    target=t.drop_duplicates('row_id')[['row_id','c3110']].merge(labels[['row_id','target_value']],on='row_id',validate='one_to_one',how='left')
    check('all_current_labels_match_original_source',target.target_value.notna().all() and (target.c3110==target.target_value).all())
    manifest=json.loads((e.PREP/'input_manifest.json').read_text())
    checks=[dict(path=x['path'],expected=x['sha256'],actual=e.p.sha(e.ROOT/x['path']),unchanged=x['sha256']==e.p.sha(e.ROOT/x['path'])) for x in manifest]
    e.csv(pd.DataFrame(checks),OUT/'input_hash_verification.csv');check('all_original_input_and_base_code_hashes_unchanged',all(x['unchanged'] for x in checks))
    cal=pd.read_csv(e.HERE/'expanded_prepared/ces_wave_cutoffs.csv')
    ctx=pd.read_csv(e.HERE/'expanded_prepared/macro_context_by_country_month.csv')
    g=ctx[ctx.alignment=='indicator_fixed_days']
    for ind in e.FEATURES:
        x=g[g[ind].notna()];check(ind+'_assumed_ready_before_cutoff',(x[ind+'_assumed_ready_date']<x.survey_cutoff_date).all())

    check('same49_survey_months_all_arms',all(g.survey_period.nunique()==49 for _,g in t.groupby('condition')))
    check('no_unknown_cutoff_in_expanded_cohort',set(t.survey_period)<=set(cal[cal.cutoff_status.str.startswith('documented')].survey_period))
    e.csv(pd.DataFrame(quality),OUT/'final_quality_checks.csv');assert all(x['passed'] for x in quality)
    cached=[json.loads(x) for x in (e.HERE/'runs/answers.jsonl').read_text().splitlines()]
    wanted={json.loads(x)['request_hash'] for x in (e.HERE/'expanded_prepared/requests.jsonl').read_text().splitlines()}
    good={r['request_hash']:r for r in cached if r.get('probs') is not None and not r.get('error') and r['request_hash'] in wanted}
    assert len(good)==len(wanted)==status['expected'] and {r['model'] for r in good.values()}=={e.CONFIG['model']}
    request_rows=[json.loads(x) for x in (e.HERE/'expanded_prepared/requests.jsonl').read_text().splitlines()]
    inputs=pd.DataFrame(request_rows)
    assert len(inputs)==8820 and inputs.groupby('request_hash').prompt.nunique().eq(1).all()
    receipts=[r for r in cached if r.get('probs') is not None and not r.get('error') and r['request_hash'] in wanted]
    e.dump(OUT/'usage_reconciled.json',dict(prediction_rows=len(inputs),unique_model_inputs=len(wanted),successful_api_response_records=len(receipts),
        duplicate_input_rows=len(inputs)-len(wanted),input_tokens_all_successful_calls=sum(r.get('in_tok',0) for r in receipts),
        output_tokens_all_successful_calls=sum(r.get('out_tok',0) for r in receipts),
        note='Identical condition/prompts can share the same cached prediction. Every respondent-wave remains scored. Raw usage.json counts unique cached inputs; this file also counts duplicate successful API receipts.'))
    sums=pd.DataFrame([dict(condition=r['condition'],raw_probability_sum=r['raw_probability_sum'],min_entry=min(r['probs'].values()),max_entry=max(r['probs'].values())) for r in good.values()])
    assert sums.min_entry.ge(0).all() and sums.max_entry.le(1).all() and sums.raw_probability_sum.gt(0).all()
    e.csv(sums.groupby('condition').agg(n=('raw_probability_sum','size'),min_sum=('raw_probability_sum','min'),max_sum=('raw_probability_sum','max'),mean_sum=('raw_probability_sum','mean')).reset_index(),OUT/'probability_vector_audit.csv')

    e.csv(sums,OUT/'probability_vectors_before_normalization.csv')
    differences=pd.read_csv(OUT/'paired_differences.csv')
    old=s.loc[e.CONDITIONS[0]];new=s.loc[e.CONDITIONS[1]];reg=s.loc[e.CONDITIONS[2]]
    lines=['# Indicator-specific lag and regime: paired comparison', '',
        'All conditions use the same 2,940 respondent-waves across six countries and 49 survey months.',
        'Eight macro indicators and up to three past answers are shared across conditions. Productivity is excluded.',
        'Fixed lag days are retrospective availability assumptions applied to revised snapshots.', '',
        '| Condition | N | Accuracy | Macro-F1 | Brier |', '|---|---:|---:|---:|---:|']
    for c in e.CONDITIONS:
        r=s.loc[c]
        lines.append(f'| {LABELS[c]} | {int(r.n)} | {r.accuracy:.2%} | {r.macro_f1:.4f} | {r.brier:.4f} |')
    lines += ['', 'Detailed paired intervals, probability checks and provenance audits are retained in the result CSV files.',
        'Month-block intervals are exploratory and do not fully address repeated people or temporal dependence.']
    (e.OUT/'FINAL_COMPARISON_REPORT.md').write_text('\n'.join(lines))
    (OUT/'TA_REPORT_PARAGRAPH.txt').write_text(f'We reran a paired comparison on 2,940 respondent-wave observations across six countries and 49 survey months. All three conditions used identical persona features, up to three prior valid answers and eight macro indicators; productivity was excluded consistently because its cross-country definitions were not harmonised. Accuracy was {old.accuracy:.2%} with the legacy monthly/quarterly lags, {new.accuracy:.2%} with indicator-specific fixed availability lags, and {reg.accuracy:.2%} after adding a 36-month descriptive regime. Brier scores were {old.brier:.4f}, {new.brier:.4f}, and {reg.brier:.4f}, respectively. The comparison remains retrospective because the macro files contain revised snapshots rather than fully reconstructed historical vintages.\n')
    print(s.to_string());print('Final audit checks:',len(quality),'all passed')

if __name__=='__main__':main()
