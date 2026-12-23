"""Paired inference, sample-size-aware reason repetition and English report. No API."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/regime_representation_720_20261201'
OUT=ROOT/'results/regime_representation_720_20261201'

def norm(s):return re.sub(r'\s+',' ',str(s).lower()).strip()

def main():
    d=pd.read_csv(OUT/'predictions_and_reasons.csv');assert len(d)==5040 and d.groupby('row_id').condition.nunique().eq(7).all()
    meta=pd.read_csv(HERE/'respondent_inputs_no_current_labels.csv')
    assert meta.a0010.is_unique and len(meta)==720
    changes=pd.read_csv(OUT/'representation_individual_changes.csv')
    contrasts=pd.read_csv(OUT/'paired_representation_contrasts.csv')
    rng=np.random.default_rng(20261201)
    for i,r in contrasts.iterrows():
        g=changes[changes.comparison.eq(r.comparison)].sort_values(['country','survey_period','row_id'])
        assert g.groupby(['country','survey_period']).size().eq(10).all()
        z=g.correctness_change.to_numpy().reshape(72,10)
        draws=[]
        for _ in range(20):
            ix=rng.integers(0,10,size=(500,72,10));v=np.take_along_axis(np.broadcast_to(z,(500,72,10)),ix,axis=2)
            draws.extend(v.mean(axis=(1,2)))
        lo,hi=np.quantile(draws,[.025,.975])
        month=g.groupby('survey_period').correctness_change.mean().to_numpy()
        blocks=rng.choice(month,size=(10000,len(month)),replace=True).mean(1)
        contrasts.loc[i,'stratified_bootstrap_ci_low']=lo;contrasts.loc[i,'stratified_bootstrap_ci_high']=hi
        contrasts.loc[i,'month_block_ci_low'],contrasts.loc[i,'month_block_ci_high']=np.quantile(blocks,[.025,.975])
    order=np.argsort(contrasts.paired_exact_p.to_numpy());adj=np.maximum.accumulate((len(order)-np.arange(len(order)))*contrasts.paired_exact_p.to_numpy()[order])
    contrasts['holm_adjusted_p']=np.nan;contrasts.loc[order,'holm_adjusted_p']=np.minimum(adj,1)
    contrasts.to_csv(OUT/'paired_inference_with_intervals.csv',index=False)
    r=pd.read_csv(OUT/'reason_summaries.csv');r['normal']=r.summary.map(norm)
    factor_summary=[];templates=[]
    for (arm,source),g in r.groupby(['arm','source']):
        factor_summary.append(dict(arm=arm,source=source,n_factors=len(g),factors_in_repeated_groups=int(g.normal.duplicated(keep=False).sum()),duplicate_factor_share=float(g.normal.duplicated(keep=False).mean()),exact_evidence_quote_rate=float(g.exact_quote_match.mean())))
        for text,gg in g.groupby('normal'):
            if gg.row_id.nunique()>=2:templates.append(dict(arm=arm,source=source,n_occurrences=len(gg),different_people=gg.row_id.nunique(),statement=gg.iloc[0].summary))
    factors=pd.DataFrame(factor_summary);factors.to_csv(OUT/'reason_repetition_by_source.csv',index=False)
    templ=pd.DataFrame(templates).sort_values(['different_people','arm'],ascending=[False,True]);templ.to_csv(OUT/'repeated_statements.csv',index=False)


    size_matched=[]
    for arm,g in r[r.source.eq('history')].groupby('arm'):
        ids=d[d.condition.eq(arm)].row_id.to_numpy();estimates=[]
        for _ in range(500):
            selected=set(rng.choice(ids,size=180,replace=False));gg=g[g.row_id.isin(selected)]
            estimates.append(gg.normal.duplicated(keep=False).mean())
        size_matched.append(dict(arm=arm,full_720_duplicate_history_factor_share=g.normal.duplicated(keep=False).mean(),mean_duplicate_share_at_180=float(np.mean(estimates)),resampling_p025=float(np.quantile(estimates,.025)),resampling_p975=float(np.quantile(estimates,.975)),resamples=500))
    pd.DataFrame(size_matched).to_csv(OUT/'sample_size_matched_history_repetition.csv',index=False)
    complete=[]
    for (arm,rid),g in r.groupby(['arm','row_id'],sort=False):complete.append(dict(arm=arm,row_id=rid,text=norm(' '.join(g.summary))))
    full=pd.DataFrame(complete)
    full.groupby('arm').agg(n=('row_id','size'),unique_complete_summaries=('text','nunique')).reset_index().to_csv(OUT/'complete_explanation_uniqueness.csv',index=False)
    enriched=d.merge(meta[['row_id','history_count']],on='row_id',validate='many_to_one')
    strat=[]
    for (arm,h),g in enriched.groupby(['condition','history_count']):
        p=g[[f'p{k}' for k in range(1,6)]].to_numpy();y=g.c3110.to_numpy(int)
        strat.append(dict(arm=arm,history_answers_available=h,n=len(g),accuracy=float((p.argmax(1)+1==y).mean()),brier=float(np.mean(np.sum((p-np.eye(5)[y-1])**2,axis=1)))))
    pd.DataFrame(strat).to_csv(OUT/'metrics_by_history_availability.csv',index=False)
    summary=pd.read_csv(OUT/'representation_metrics.csv')
    old=pd.read_csv(ROOT/'results/regime_representation_study_20261201/representation_metrics.csv')
    summary.merge(old[['arm','accuracy']].rename(columns={'accuracy':'accuracy_on_original_180'}),on='arm').to_csv(OUT/'old_180_and_new_720_descriptive.csv',index=False)
    control=summary[summary.arm.eq('raw_control')].iloc[0]
    primary=contrasts[contrasts.comparison.eq('forecast_12m minus raw_control')].iloc[0]
    primarymetric=summary[summary.arm.eq('forecast_12m')].iloc[0]
    best=summary.loc[summary.accuracy.idxmax()]
    inference_message=('None of the six paired accuracy differences is statistically significant even before multiplicity correction. The small-panel accuracy advantage is not confirmed in this larger validation.' if contrasts.paired_exact_p.ge(.05).all() else 'Inspect the prespecified primary contrast and Holm-adjusted secondary results; the largest point estimate alone does not establish an improvement.')
    hrate=factors[factors.source.eq('history')].duplicate_factor_share

    examples=[];m=meta.set_index('row_id')
    for t in templ[templ.source.eq('history')].head(5).itertuples():
        gg=r[r.arm.eq(t.arm)&r.normal.eq(norm(t.statement))].groupby('country',group_keys=False).head(1).head(3)
        for row in gg.itertuples():
            a=m.loc[row.row_id];history=[int(a[f'c3110_history{i}_value']) if pd.notna(a[f'c3110_history{i}_value']) else None for i in range(1,4)]
            examples.append(dict(arm=t.arm,statement=t.statement,statement_people=t.different_people,row_id=row.row_id,country=row.country,survey_period=row.survey_period,age_group=a.age_group,income_quintile=a.income_quintile,history_latest_first=json.dumps(history),quoted_evidence=row.evidence))
    pd.DataFrame(examples).to_csv(OUT/'new_720_repeated_reason_examples.csv',index=False)
    report=f'''# Larger Regime-Input Validation: 720 Observations

## Design
The same seven input representations were rerun for **720 distinct respondents**, balanced across six countries and twelve survey months (October 2025–September 2026; ten respondents per country-month), for **5,040 successful predictions**. None of these respondents appeared in the original 180-row regime panel. They were deterministically sampled from the previously evaluated 1,440-person prompt cohort without selecting on observed answers or prediction outcomes; this is not a pristine untouched holdout.

Persona, eight raw macro indicators, up to three valid earlier c3110 answers, indicator-specific lag assumptions, Haiku model settings, and evidence-based reason instructions were held fixed. All seven arms request brief reasons. The primary contrast, twelve-month forecasts versus raw control, was specified before these calls based on the earlier exploratory panel. Other contrasts are secondary; all six paired accuracy p-values also receive Holm adjustment. The original 180-row files remain unchanged.

## Results
```
{summary.to_string(index=False,float_format=lambda v:f'{v:.5f}')}
```

{inference_message}

Raw control accuracy: **{control.accuracy:.2%}**. Twelve-month forecast arm: **{primarymetric.accuracy:.2%}**. Paired change: **{100*primary.accuracy_change:+.2f} percentage points**; exact paired p={primary.paired_exact_p:.4f}, Holm-adjusted p={primary.holm_adjusted_p:.4f}. Stratified respondent bootstrap 95% interval: [{100*primary.stratified_bootstrap_ci_low:.2f}, {100*primary.stratified_bootstrap_ci_high:.2f}] pp. Descriptive month-block interval: [{100*primary.month_block_ci_low:.2f}, {100*primary.month_block_ci_high:.2f}] pp. Only twelve time blocks are available.

Highest observed accuracy on this cohort: **{best.arm}, {best.accuracy:.2%}**. This ranking alone is not evidence of a validated improvement. Brier, JSD and W2 measure different aspects of predictions and must be assessed alongside accuracy. JSD/W2 compare observed shares with average probability vectors within each country-month, then average over the 72 balanced cells. Lower values are better. W2 treats category codes 1–5 as equally spaced.

## Are explanations repetitive?
History-factor exact duplicate shares on the full 720-person sample range from **{hrate.min():.2%} to {hrate.max():.2%}** across arms. These are the shares of individual history statements belonging to repeated-text groups, not shares of complete explanations. Increasing sample size increases the chance of finding duplicates; direct comparison with the old 13%–20% would be misleading. `sample_size_matched_history_repetition.csv` therefore also reports 500 descriptive resamples of 180 respondents per arm. This controls sample size, not changes in survey periods or history patterns. Case/whitespace normalization is used; lexical duplication does not establish identical internal reasoning or incorrect reasoning.

`EXPLANATION_EXAMPLES.md` and `reason_repetition_examples.csv` show exact statements from the original 180-row experiment, linked to the supplied history and background. `new_720_repeated_reason_examples.csv` provides independent examples from this validation. Shared [3,3,3] or [2,2,2] histories can legitimately support the same persistence argument. Complete model explanations and other input factors must be checked before interpreting a repeated sentence as a failure of personalization.

## Limitations
- Revised macro snapshots and fixed lags remain a retrospective approximation, not historical first-release reconstruction.
- Research-model forecast probabilities and numerical estimates are not actual future values or official fresh forecasts. The forecasting prototype did not consistently beat persistence in its separate macro-state backtest.
- This is a new regime-comparison cohort but comes from previously explored data. The original 180-row and new 720-row accuracy levels are not directly comparable as method changes.
- Reasons are generated statements, not recovered private reasoning, verified household motives, or causal explanations. Only Haiku prompt variants are compared.
- One successful generation is retained per respondent-arm; the intervals do not capture uncertainty from repeated LLM generations.
- Representations differ in information and length; opaque local labels and descriptive text are not information-equivalent encodings.

## Reproduction
Run `regime_representation_720_20261201.py` without `--run-api` to recompute scoring from the preserved responses, followed by `finalize_regime_720_20261201.py`. `--run-api` is required for paid new inference. Frozen protocol hashes, row-level predictions, individual changes, subgroup scores, response shares, evidence quotes, paired inference and API attempts are saved separately from all previous experiments.
'''
    (OUT/'VALIDATION_REPORT.md').write_text(report)
    print(summary.to_string(index=False),flush=True)
    print('Primary paired contrast:',primary.to_dict(),flush=True)
    print('History factor repetition:',hrate.min(),hrate.max(),flush=True)

if __name__=='__main__':main()
