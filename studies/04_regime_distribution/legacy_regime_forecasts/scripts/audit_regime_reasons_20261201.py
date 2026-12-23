"""Lexical reason similarity and consolidated regime diagnostics; no API calls."""
from pathlib import Path
import hashlib,json,re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/regime_reason_audit_20261201'
STUDY=ROOT/'results/regime_representation_study_20261201'

def normalize(text,mask_numbers=False):
    text=re.sub(r'\s+',' ',str(text).lower()).strip()
    if mask_numbers:text=re.sub(r'\b\d+(?:[.,]\d+)*\b','number',text)
    return text

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources=[('small_pilot',ROOT/'results/reason_prompt_pilot_20261117/predictions_and_reasons.csv'),('larger_validation',ROOT/'results/large_reason_validation_20261201/predictions_and_reasons.csv'),('regime_representations',STUDY/'predictions_and_reasons.csv')]
    units=[];factors=[]
    for dataset,path in sources:
        d=pd.read_csv(path)
        if dataset=='regime_representations':assert len(d)==1260,'Wait for complete regime predictions before final audit'
        for r in d.to_dict('records'):
            reasons=json.loads(r['reasons_json']) if isinstance(r.get('reasons_json'),str) else []
            if not reasons:continue
            arm=r.get('arm',r.get('condition'))
            summary=' '.join(x['summary'] for x in reasons)
            units.append(dict(dataset=dataset,arm=arm,row_id=r['row_id'],person=r['row_id'].rsplit('_w',1)[0],country=r['country'],survey_period=r['survey_period'],summary=summary,normal=normalize(summary),number_masked=normalize(summary,True),sources=','.join(sorted(set(x['source'] for x in reasons)))))
            for f in reasons:factors.append(dict(dataset=dataset,arm=arm,row_id=r['row_id'],country=r['country'],survey_period=r['survey_period'],source=f['source'],summary=f['summary'],evidence=f['evidence'],normal=normalize(f['summary']),number_masked=normalize(f['summary'],True)))
    d=pd.DataFrame(units);factor=pd.DataFrame(factors)
    assert not d.duplicated(['dataset','arm','row_id']).any()
    vector=TfidfVectorizer(ngram_range=(1,2),stop_words='english',sublinear_tf=True,dtype=np.float32)
    x=vector.fit_transform(d.number_masked)
    nn=np.zeros(len(d));indices=np.zeros(len(d),int);cross=np.zeros(len(d));crossindex=np.zeros(len(d),int)
    people=d.person.to_numpy();context=(d.country+'|'+d.survey_period).to_numpy()
    for start in range(0,len(d),100):
        stop=min(start+100,len(d));s=(x[start:stop]@x.T).toarray()
        sameperson=people[start:stop,None]==people[None,:];s[sameperson]=-1
        indices[start:stop]=s.argmax(1);nn[start:stop]=s.max(1)
        s[context[start:stop,None]==context[None,:]]=-1
        crossindex[start:stop]=s.argmax(1);cross[start:stop]=s.max(1)
    d['nearest_other_person_cosine']=nn;d['nearest_other_person_index']=indices
    d['nearest_different_context_cosine']=cross;d['nearest_different_context_index']=crossindex
    d['high_lexical_similarity']=nn>=.9
    d.to_csv(OUT/'reason_similarity_by_prediction.csv',index=False)
    summaries=[]
    for (dataset,arm),g in d.groupby(['dataset','arm']):
        summaries.append(dict(dataset=dataset,arm=arm,n=len(g),exact_duplicate_share_within_arm=float(g.normal.duplicated(keep=False).mean()),number_masked_duplicate_share_within_arm=float(g.number_masked.duplicated(keep=False).mean()),median_nearest_other_person_cosine=g.nearest_other_person_cosine.median(),near_template_share_cosine_ge_09=g.high_lexical_similarity.mean(),cross_context_near_template_share=float(g.nearest_different_context_cosine.ge(.9).mean())))
    pd.DataFrame(summaries).to_csv(OUT/'similarity_summary.csv',index=False)
    fs=[]
    for key,g in factor.groupby(['dataset','arm','source']):
        fs.append(dict(zip(['dataset','arm','source'],key),n_factors=len(g),unique_exact_summaries=g.normal.nunique(),exact_duplicate_share=g.normal.duplicated(keep=False).mean(),number_masked_duplicate_share=g.number_masked.duplicated(keep=False).mean()))
    pd.DataFrame(fs).to_csv(OUT/'factor_template_summary.csv',index=False)
    examples=[]
    for i in np.argsort(-cross)[:40]:
        j=crossindex[i];a,b=d.iloc[i],d.iloc[j]
        examples.append(dict(cosine=float(cross[i]),dataset_a=a.dataset,arm_a=a.arm,row_id_a=a.row_id,country_a=a.country,month_a=a.survey_period,summary_a=a.summary,dataset_b=b.dataset,arm_b=b.arm,row_id_b=b.row_id,country_b=b.country,month_b=b.survey_period,summary_b=b.summary))
    pd.DataFrame(examples).to_csv(OUT/'high_similarity_different_context_examples.csv',index=False)
    pairs=[];lookup=d.reset_index().set_index(['dataset','arm','row_id'])
    for dataset,base,other in [('small_pilot','original_with_reasons','revised_with_reasons'),*[( 'regime_representations','raw_control',arm) for arm in ['current_label','current_description','current_numeric','current_memberships','forecast_6m','forecast_12m']]]:
        a=d[d.dataset.eq(dataset)&d.arm.eq(base)].set_index('row_id');b=d[d.dataset.eq(dataset)&d.arm.eq(other)].set_index('row_id')
        for rid in a.index.intersection(b.index):
            i=int(lookup.loc[(dataset,base,rid),'index']);j=int(lookup.loc[(dataset,other,rid),'index'])
            sa=set(a.loc[rid,'sources'].split(','));sb=set(b.loc[rid,'sources'].split(','))
            pairs.append(dict(dataset=dataset,row_id=rid,base_arm=base,other_arm=other,summary_cosine=float(x[i].multiply(x[j]).sum()),exact_same_summary=a.loc[rid,'normal']==b.loc[rid,'normal'],same_source_set=sa==sb,source_jaccard=len(sa&sb)/len(sa|sb),base_summary=a.loc[rid,'summary'],other_summary=b.loc[rid,'summary']))
    paired=pd.DataFrame(pairs);paired.to_csv(OUT/'same_person_cross_prompt_reasons.csv',index=False)
    paired.groupby(['dataset','base_arm','other_arm']).agg(n=('row_id','size'),median_summary_cosine=('summary_cosine','median'),exact_same_summary_share=('exact_same_summary','mean'),same_source_set_share=('same_source_set','mean')).reset_index().to_csv(OUT/'cross_prompt_summary.csv',index=False)

    changes=pd.read_csv(STUDY/'representation_individual_changes.csv')
    reasons=pd.read_csv(STUDY/'reason_summaries.csv')
    presence=reasons.assign(valid_regime_quote=reasons.source.eq('regime')&reasons.quote_in_regime_section).groupby(['row_id','arm']).agg(mentions_regime=('source',lambda v:bool(v.eq('regime').any())),valid_regime_quote=('valid_regime_quote','any')).reset_index()
    changes['arm']=changes.comparison.str.split(' minus ').str[0]
    attrib=changes.merge(presence,on=['row_id','arm'],validate='one_to_one')
    attrib.to_csv(OUT/'reported_sources_and_prediction_changes.csv',index=False)
    attrib.groupby(['arm','mentions_regime']).agg(n=('row_id','size'),mean_tv=('tv_probability_change','mean'),flip_rate=('answer_flipped','mean'),accuracy_change=('correctness_change','mean'),valid_regime_quote_share=('valid_regime_quote','mean')).reset_index().to_csv(OUT/'reported_source_change_summary.csv',index=False)

    historical=pd.read_csv(STUDY/'historical_subgroup_changes.csv')
    country=historical[historical.group_variable.eq('country')]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for comparison,g in country.groupby('comparison'):
        g=g.sort_values('group');label='With history' if comparison.startswith('indicator_lag_raw_history') else 'Without history'
        axes[0].plot(g['group'],g.mean_tv_probability_change,marker='o',label=label)
        axes[1].plot(g['group'],100*g.accuracy_change,marker='o',label=label)
    axes[0].set_title('Average probability change (TV)');axes[1].set_title('Accuracy change (percentage points)')
    for ax in axes:ax.axhline(0,color='gray',lw=.6);ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUT/'country_changes.png',dpi=180);plt.close(fig)
    scopes=pd.read_csv(STUDY/'historical_distribution_comparison.csv')
    metrics=pd.read_csv(STUDY/'representation_metrics.csv')
    forecast=pd.read_csv(ROOT/'results/predictive_regime_20261201/forecast_backtest_summary.csv')
    text='''# Regime, subgroup and explanation study — December 1, 2026

## Scope and status
Completed six workstreams: (1) individual and demographic prediction changes, (2) new brief-reason diagnostics, (3) seven paired regime-input representations, (4) answer-distribution evaluation, (5) lexical reason-similarity audit, and (6) a rolling 6/12-month predictive-regime prototype. No earlier files were overwritten. Only Claude Haiku 5.5 reason outputs are available locally: comparison with colleagues' other LLM models remains unperformed.

The original probability-change audit uses the identical 2,940 respondent-waves in the old eight-arm experiment. Those old predictions did not save reasons. Their internal reasons cannot be recovered. A new 180-row diagnostic panel (six countries × three months × ten people) reruns seven arms with fresh concise reasons: raw control, opaque current label, current description, current numeric profile, current soft memberships, and future 6/12-month forecast inputs. These previously evaluated rows are exploratory, not a new holdout. All seven share persona, eight raw macros, up to three historical answers, updated lag assumptions, model, schema and reason instructions. Label-only contains less interpretable information; representations vary in information and length, so this is not a pure wording experiment.

## 1. Who changed in the original comparison?
'''
    for comparison,g in historical.groupby('comparison'):
        text+='\n'+comparison+'\n'
        for col in ['country','age_group','income_quintile']:
            r=g[g.group_variable.eq(col)&~g.small_group].sort_values('mean_tv_probability_change',ascending=False).iloc[0]
            text+=f'- Largest average probability change by {col}: {r["group"]}, n={r.n}, mean TV={r.mean_tv_probability_change:.4f}, choice-flip rate={r.flip_rate:.2%}, accuracy change={100*r.accuracy_change:+.2f} pp.\n'
    text+='''
These subgroup rankings are descriptive, unweighted and exploratory. Groups below 30 rows are flagged rather than silently removed. TV = half the sum of absolute changes across five probabilities; it can change while the top answer remains unchanged. Probability change, answer flips and accuracy change answer different questions. Repeated respondents and multiple subgroup comparisons preclude treating every difference as a statistically confirmed effect.

## 2. Which input representation helped?
```
'''+metrics.to_string(index=False,float_format=lambda v:f'{v:.5f}')+'\n```\n'
    best=metrics.loc[metrics.accuracy.idxmax()];control=metrics[metrics.arm.eq('raw_control')].iloc[0]
    text+=f'\nHighest observed accuracy on this small diagnostic panel: **{best.arm}, {best.accuracy:.2%}**; raw control **{control.accuracy:.2%}**. This is a panel-specific observation, not a validated global best. See `paired_representation_contrasts.csv` for wins/losses and unadjusted paired tests; six comparisons are exploratory.\n'
    contrasts=pd.read_csv(STUDY/'paired_representation_contrasts.csv')
    text+='\nAll six unadjusted paired accuracy-test p-values exceed 0.38; none demonstrates an accuracy improvement. The 12-month arm gains four correct responses net on this panel (eight wins, four losses). It also has worse W2 and JSD than the raw control, so it is not a distribution-fidelity improvement. Current label-only gives the lowest Brier and W2 here, but is opaque and not an interpretable economic-state design.\n'
    text+='''
## 3. Overall response distributions
Observed shares use actual c3110 responses. Predicted shares average the five probability vectors, rather than counting only argmax answers. `historical_distribution_comparison.csv` and `representation_distributions.csv` contain all five observed/predicted shares, JSD and exact W2 at pooled, country, monthly and country-month levels. Aggregation can cancel errors; country-month matching and individual accuracy must both be checked. Codes 1–5 are treated as equally spaced for W2 and means. Ten observations per cell in the diagnostic panel create substantial sampling noise.

## 4. Why changed? Do reasons actually differ?
`top_changed_with_new_reasons.csv` pairs raw-control and regime reasons for the largest changed predictions. `reported_sources_and_prediction_changes.csv` records whether each model explanation cites regime and whether its evidence occurs in the added regime section. These are newly generated stated explanations, not recovered old reasoning, faithful internal reasoning traces, actual household motives, or verified causal effects.

Text similarity uses word/unigram-bigram TF-IDF cosine on summaries, with numbers masked to detect recurring sentence structures. Exact duplicates and cosine ≥0.90 are lexical-template flags, not proof of identical meaning or failure to use inputs. Nearest-neighbor comparisons exclude the same respondent; separate diagnostics exclude the same country-month because shared macro conditions legitimately produce similar statements. Evidence quotes are audited separately. Same-person cross-prompt reason comparisons and source-set changes are saved. No semantic embedding model or additional LLM judge is used.
```
'''+pd.DataFrame(summaries).to_string(index=False,float_format=lambda v:f'{v:.4f}')+'\n```\n'
    text+='''
Observed reason diagnostics: full concatenated explanations had no exact duplicates within arms and no other-person summary cosine ≥0.90 under this specific lexical method. However, individual history-reason sentences repeat: in the seven new arms, 13.3%–20.0% of history factors are exact duplicates. This is consistent with recurring persistence arguments, not proof that every respondent receives a distinct reasoning process. An uninformative label was cited as a regime factor in only 13/180 explanations, versus 133/180 with a readable description; citation itself does not prove causal reliance.

Two concrete changed-case diagnostics:
- Respondent p_59839307_w76: numeric regime input changed the top answer from 3 (same) to 2 (slightly worse), matching the observed answer. The raw explanation emphasized recent pessimism, low income and moderate inflation; the numeric-arm explanation additionally cited unemployment 1.61 standard deviations above the country's recent norm. This is a plausible stated connection, not verified internal reasoning or the respondent's motive.
- Respondent p_25638914_w67: soft-membership input produced a large probability shift without changing top answer 2. Both explanations still emphasized repeated past pessimism, low income and food inflation, without citing the added regime section. Probability change can occur even when the stated explanation remains substantively similar.

Some explanations infer 'limited financial buffers' from income/household traits. That is an uncertain model inference, not a directly observed CES fact; exact quoting of the income field does not validate the inference. Future prompt work should separate supplied facts from inferred household circumstances.

## 5. Predictive regime prototype
At each origin, fit three K-means macro profiles using only the preceding 36 complete monthly contexts (country-specific past-only scaling). A fixed-C logistic model forecasts the future profile at six or twelve nominal months; a separate fixed-alpha ridge model forecasts macro levels. Training pairs are eligible only after their future target cutoff has passed before the forecast origin. Features are current standardized macro values, three-month changes and country dummies. No CES labels enter either model. Future observed contexts are classified in the **origin-frozen** basis, never using a future-fitted regime model. Local cluster IDs are not permanent global economic-state labels.

The target is the future **lag-aligned macro-information profile**, not an official recession label, household-finance outcome or exact future reference-period observation. Current distance memberships are descriptive weights; forecast classifier probabilities are estimated and not assumed calibrated. Future actual values are retained for backtesting only and never inserted into LLM prompts. Immature targets remain explicitly unscored.
```
'''+forecast.to_string(index=False,float_format=lambda v:f'{v:.5f}')+'\n```\n'
    text+='''
Compare against persistence, empirical prior and direct-horizon Markov baselines; high accuracy alone can reflect persistent regimes. The logistic forecast does not consistently beat persistence. In the separate numeric backtest, 12-month HICP MAE improved over no-change, but unemployment and deposit-rate forecasts did not. This prototype therefore is not an established forecasting improvement, even if an LLM panel metric happens to improve.

## Limitations and next decisions
- Fixed indicator lags and revised snapshots remain a retrospective approximation; this work does not resume historical-vintage collection or establish strict real-time validity.
- The forecast horizon and target definition are an explicit working interpretation of the TA's suggestion. Confirm whether the intended input is current-state classification, future state probabilities, or official forward-looking estimates.
- Macroeconomic levels and strongly persistent series can dominate clustering; neither label alignment nor future-state prediction guarantees relevance for household expectations.
- The diagnostic panel is small, already used, and covers only three months. A representation selected here needs a separately frozen larger-sample confirmation. No best-arm claim should be generalized from these 180 rows.
- Colleague model reasons are not locally available. This audit covers prompt variants for Haiku; it cannot establish whether other models give different explanations.
- Fresh official economic forecasts have not been systematically collected or tested in these new LLM arms. The added forecasts here come from our own research prototype.

## Reproduction and files
Run `predictive_regime_20261201.py`, then `regime_representation_study_20261201.py` without `--run-api`, then `audit_regime_reasons_20261201.py`. The default path uses preserved responses and never contacts Claude. `--run-api` is required for new paid calls. Original data, settings, prompt fingerprints, attempts, model identities and quality checks are preserved. Colab notebooks and separately classified upload packages accompany this report.
'''
    (OUT/'REGIME_AND_REASONS_REPORT.md').write_text(text)
    sourcehash={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for _,p in sources}
    (OUT/'manifest.json').write_text(json.dumps(dict(source_sha256=sourcehash,n_reason_predictions=len(d),n_factors=len(factor),single_model_scope=True,lexical_similarity_not_semantic_equivalence=True,no_API_calls_in_this_script=True),indent=2))
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)
    print('Consolidated report saved',OUT/'REGIME_AND_REASONS_REPORT.md',flush=True)

if __name__=='__main__':main()
