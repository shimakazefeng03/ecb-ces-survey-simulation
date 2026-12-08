"""Cross-verify the guide's malformed May2024 start; add that wave without changing any old prompt."""
from pathlib import Path
import argparse,asyncio,json
import numpy as np
import pandas as pd
from pypdf import PdfReader
import experiment as e

EXP=e.HERE/'expanded_prepared'
OUT=e.OUT/'expanded_49_months'

def prepare():
    EXP.mkdir(exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    guide=e.HERE/'inputs/ecb_CES_microdata_guide_2026_v10.pdf'
    secondary=PdfReader(guide).pages[275].extract_text()
    assert '53 If date= 2/5/2024 - 5/6/2024' in secondary
    cal=pd.read_csv(e.PREP/'ces_wave_cutoffs.csv')
    cal.loc[cal.a0030==53,'survey_cutoff_date']='2024-05-02'
    cal.loc[cal.a0030==53,'cutoff_status']='documented_wave_opening_cross_verified_topical_A0030'
    cal.loc[cal.a0030==53,'source_start_text']='2/5/2024 (cross-check: topical A0030, printed page276)'
    cal.loc[cal.a0030==53,'source_page']=276
    e.csv(cal,EXP/'ces_wave_cutoffs.csv')
    macro,_=e.p.load_macro(e.ROOT);macro=macro[macro.indicator.isin(e.FEATURES)]
    ctx=pd.concat([e.contexts(macro,cal,x) for x in ['old_lag','indicator_fixed_days']],ignore_index=True)
    oldctx=pd.read_csv(e.PREP/'macro_context_by_country_month.csv')
    cols=['alignment','country','survey_period',*e.FEATURES,*[x+'_reference_period' for x in e.FEATURES]]
    a=ctx[cols].fillna('').sort_values(cols[:3]).reset_index(drop=True)
    b=oldctx[cols].fillna('').sort_values(cols[:3]).reset_index(drop=True)
    assert a.equals(b), 'If any feature/reference changes, refit regimes and do not reuse unchanged prompts'
    e.csv(ctx,EXP/'macro_context_by_country_month.csv')
    states=pd.read_csv(e.PREP/'regime_context.csv')
    sample=pd.read_csv(e.PREP/'fixed_evaluation_inputs.csv',dtype={'a0010':str})
    cohort=sample.merge(states[states.regime_available][['country','survey_period']],on=['country','survey_period'],validate='many_to_one')
    assert len(cohort)==2940 and cohort.survey_period.nunique()==49 and cohort.row_id.is_unique
    e.csv(cohort,EXP/'paired_evaluation_cohort.csv')
    excluded=sample[~sample.row_id.isin(cohort.row_id)][['row_id','country','survey_period']].copy()
    excluded['reason']='Insufficient complete prior36-month macro window; source row retained'
    e.csv(excluded,EXP/'explicitly_ineligible_rows.csv')
    oldreq=[json.loads(x) for x in (e.PREP/'requests.jsonl').read_text().splitlines()]
    old={(r['row_id'],r['condition']):r for r in oldreq}
    contexts={k:v.set_index(['country','survey_period']) for k,v in ctx.groupby('alignment')}
    state=states.set_index(['country','survey_period']);req=[];matched=0
    for row in cohort.to_dict('records'):
        key=row['country'],row['survey_period']
        for condition in e.CONDITIONS:
            c=contexts['old_lag' if condition=='old_lag_raw_history' else 'indicator_fixed_days'].loc[key]
            prompt=e.p.make_prompt(row,c,state.loc[key] if condition.endswith('_regime') else None)
            original=old.get((row['row_id'],condition))
            if original:
                assert original['prompt']==prompt
                req.append(original);matched+=1
            else:
                req.append(dict(row_id=row['row_id'],condition=condition,prompt=prompt,
                    request_hash=e.hobj(dict(config=e.CONFIG,condition=condition,prompt=prompt))))
    assert matched==8640 and len(req)==8820
    with (EXP/'requests.jsonl').open('w') as f:
        for r in req:f.write(json.dumps(r,ensure_ascii=False)+'\n')


    protocol=dict(change='Official printedpage276 resolves monthly printedpage59 typo for wave53; use2024-05-02',
        original_primary_rows=2880,expanded_rows=2940,additional_wave='2024-05',additional_rows=60,
        original_requests_retained_unchanged=matched,additional_requests=180,total_requests=8820,
        all_macro_values_and_reference_periods_unchanged=True,all_original_prompts_exactly_identical=True,
        regime_refit_needed=False,reason_no_refit='All feature matrices are exactly unchanged; only the documented cutoff metadata changes for May2024',
        request_hash_protocol='Initial v2 API configuration plus condition and exact prompt retained for cache compatibility; corrected date separately recorded here and in ces_wave_cutoffs.csv',
        source_url='https://www.ecb.europa.eu/stats/ecb_surveys/consumer_exp_survey/shared/pdf/ecb.CES_microdata_guide.en.pdf',source_page=276,
        guide_sha256=e.p.sha(guide),model_settings_unchanged=True,
        decision_timing='Calendar repair identified during original inference; no accuracy results inspected to select this expansion')
    e.dump(OUT/'calendar_resolution_and_cache_provenance.json',protocol)
    e.dump(EXP/'config.json',dict(api_and_initial_fingerprint_configuration=e.CONFIG,analysis_protocol=protocol))
    e.csv(cohort.groupby(['country','survey_period']).size().rename('n').reset_index(),OUT/'evaluation_coverage.csv')
    checks=pd.read_csv(e.OUT/'quality_checks.csv')
    checks=pd.concat([checks,pd.DataFrame([dict(check='wave53_cross_verified_in_same_official_guide_p276',passed=True,detail='2024-05-02; no inferred interview date'),dict(check='all_original_macro_features_references_and_prompts_unchanged',passed=True,detail='8640 exact requests retained'),dict(check='expanded_cohort_all_documented_cutoffs',passed=True,detail='2940 rows;49 months')])],ignore_index=True)
    e.csv(checks,OUT/'quality_checks.csv')
    for ind in e.FEATURES:
        g=ctx[(ctx.alignment=='indicator_fixed_days')&ctx[ind].notna()]
        assert (g[ind+'_assumed_ready_date']<g.survey_cutoff_date).all()
    e.dump(OUT/'execution_plan.json',dict(n_fixed_sample=4320,n_paired=2940,n_excluded=1380,first_month='2022-09',last_month='2026-09',months=49,max_requests=8820,conditions=e.CONDITIONS,request_manifest_sha256=e.p.sha(EXP/'requests.jsonl')))
    print(json.dumps(protocol,indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run-api',action='store_true');args=ap.parse_args()
    if args.prepare:prepare()
    if not args.run_api:return
    requests=[json.loads(x) for x in (EXP/'requests.jsonl').read_text().splitlines()]
    cohort=pd.read_csv(EXP/'paired_evaluation_cohort.csv',dtype={'a0010':str})
    records=asyncio.run(e.infer(requests,8));e.evaluate(requests,cohort,records,OUT)
    report=OUT/'experiment_report.md'
    if report.exists():
        with report.open('a') as f:
            f.write('\n## Calendar cross-check\n\nThe guide monthly table contains a malformed May2024 start. Printedpage276 explicitly documents2May2024 for the same wave53. The expanded comparison includes its60 rows. All8640 original prompts are exactly unchanged; only180 additional calls are required. The initial48-month outputs remain preserved one directory above.\n')

if __name__=='__main__':main()
