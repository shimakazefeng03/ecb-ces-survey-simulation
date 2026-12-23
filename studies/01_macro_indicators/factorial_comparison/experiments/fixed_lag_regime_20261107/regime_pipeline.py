"""Fixed-lag retrospective macro regimes; no historical-vintage inputs or API calls."""
from pathlib import Path
from collections import defaultdict
import argparse, hashlib, json, shutil, ast
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, accuracy_score, f1_score

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
COUNTRIES=['BE','DE','ES','FR','IT','NL']
NAMES=dict(BE='Belgium',DE='Germany',ES='Spain',FR='France',IT='Italy',NL='Netherlands')
MONTHLY={
 'hicp':'HICP Inflation rate - Total - Annual rate of change',
 'deposit_rate':'Bank interest rates on overnight deposits from households',
 'unemployment':'Unemployment rate, age 15 to 74, total',
 'food_hicp':'HICP Inflation rate - Food including alcohol and tobacco - Annual rate of change',
 'energy_index':'HICP Inflation rate - Energy - Index',
}
QUARTERLY={
 'nominal_gdp':'Gross domestic product at market prices, nominal',
 'government_debt':'Government debt (consolidated), percent of GDP',
 'productivity':'Labour Productivity (per persons), index',
 'household_income':'Gross disposable income of households',
}
FIELDS={**MONTHLY,**QUARTERLY}; FEATURES=list(FIELDS)
PERSONA_FIELDS={
 'gender':'gender_released','age group':'age_group','education':'education_group',
 'household net income quintile (1 = lowest 20% in country, 5 = highest)':'income_quintile',
 'household size':'household_size_topcoded','children aged 0-17 in household':'children_0_17_topcoded',
 'lives with partner':'partner_in_household',
}
OPTIONS={1:'get a lot worse',2:'get a little worse',3:'stay about the same',4:'get a little better',5:'get a lot better'}
QUESTION='Looking ahead to 12 months from now, do you expect the financial situation of your household to be better or worse than it is now?'
SYSTEM=('You simulate how a specific respondent of the ECB Consumer Expectations Survey answers. '
 'Predict what this particular person would answer, not what is economically correct. '
 'Use prior answers, their timing, the raw macroeconomic context, and the respondent profile. '
 'Give calibrated probabilities that reflect your real uncertainty about this person.')
INPUTS={
 'monthly':'six_country_monthly_2019_2026_completed.xlsx',
 'quarterly':'six_country_quarterly_2019_2026_completed.xlsx',
 'static':'data/ces_baseline_2020_2026/six_country_static_persona_baseline_2020_2026.csv',
 'labels':'data/ces_baseline_2020_2026/six_country_c3110_labels_evaluation_only_2020_2026.csv',
 'history':'data/ces_history_up_to12_2020_2026/six_country_history_up_to12_2020_2026.csv',
 'existing_baseline_predictions':'experiments/raw_macro_rolling/results/baseline_predictions_fixed_sample.csv',
}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def save_json(path,obj):
 Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str))

def lag_rules():
 hicp='https://ec.europa.eu/eurostat/web/hicp/information-data'
 mir='https://www.ecb.europa.eu/stats/financial_markets_and_interest_rates/bank_interest_rates/mfi_interest_rates/html/index.en.html'
 une='https://ec.europa.eu/eurostat/cache/metadata/EN/une_rt_m_esms.htm'
 qna='https://ec.europa.eu/eurostat/cache/metadata/en/namq_10_esms.htm'
 debt='https://ec.europa.eu/eurostat/web/products-euro-indicators/w/2-21072026-ap'
 income='https://ec.europa.eu/eurostat/cache/metadata/en/nasq_10_nf_tr_esms.htm'
 docs={
 'hicp':(25,'Flash around reference-month end; full breakdown in following month; January exceptions',hicp),
 'food_hicp':(25,'Full monthly HICP breakdown in following month; national flash availability varies',hicp),
 'energy_index':(25,'Full monthly HICP breakdown in following month; this column is an index level',hicp),
 'deposit_rate':(40,'ECB MIR: 23rd working day after reference-month end',mir),
 'unemployment':(35,'Monthly Eurostat SA unemployment: approximately 31 calendar days',une),
 'nominal_gdp':(95,'QNA regular estimates about T+65; database update about T+110; country schedules differ. GDP-growth flash is not this nominal level.',qna),
 'government_debt':(120,'Quarterly Eurostat debt release around the fourth month; e.g. 2026Q1 on 21 July 2026 (T+112)',debt),
 'productivity':(110,'QNA productivity linked to regular estimates/database updates; series/industry identity requires qualification',qna),
 'household_income':(120,'National non-financial sector accounts around T+94, T+110 and T+120, by availability; T+85 is transmission, not publication',income),
 }
 rows=[]
 for indicator in FEATURES:
  days,typical,url=docs[indicator]
  rows.append(dict(indicator=indicator,workbook_column=FIELDS[indicator],frequency='M' if indicator in MONTHLY else 'Q',
   teammate_reference_period_lag='survey_month_minus_2' if indicator in MONTHLY else 'survey_quarter_minus_1',
   official_typical_timing=typical,source=url,checked_on='2026-11-07',fixed_day_sensitivity_lag=days,
   fixed_day_rule_status='Analyst-selected conservative approximation; NOT an exact or guaranteed release date',
   cutoff_rule='First calendar day of nominal survey month',
   limitation='Current completed snapshot, not historical numerical vintage; normal timing can vary by country and period'))
 return pd.DataFrame(rows)

def load_macro(root=ROOT):
 out=[];audit=[]
 for name,fields,freq in [('monthly',MONTHLY,'M'),('quarterly',QUARTERLY,'Q')]:
  p=Path(root)/INPUTS[name];t=pd.read_excel(p);t.columns=t.columns.str.strip()
  assert {'date','country',*fields.values()}<=set(t.columns)
  t['country_code']=t['country'].map({v:k for k,v in NAMES.items()}).fillna(t['country'])
  assert set(t['country_code'])==set(COUNTRIES)
  t['reference_period']=pd.to_datetime(t['date']).dt.to_period(freq).astype(str)
  assert not t.duplicated(['country_code','reference_period']).any()
  for short,col in fields.items():
   values=pd.to_numeric(t[col],errors='raise');assert values.notna().all()
   s=pd.DataFrame(dict(country=t.country_code,indicator=short,reference_period=t.reference_period,value=values))
   s['period_end']=pd.PeriodIndex(s.reference_period,freq=freq).to_timestamp(how='end').normalize()
   out.append(s)
  for c,g in t.groupby('country_code'):
   audit.append(dict(file=p.name,frequency=freq,country=c,rows=len(g),first_reference=min(g.reference_period),last_reference=max(g.reference_period),duplicate_periods=0,missing_indicator_cells=int(g[list(fields.values())].isna().sum().sum()),sha256=sha(p)))
 return pd.concat(out,ignore_index=True),pd.DataFrame(audit)

def build_contexts(macro,policy,periods=None):
 rules=lag_rules().set_index('indicator');by={k:g.sort_values('period_end') for k,g in macro.groupby(['country','indicator'])}
 periods=pd.period_range('2019-01','2026-09',freq='M') if periods is None else periods
 rows=[]
 for per in periods:
  per=pd.Period(per,freq='M');cutoff=per.start_time
  for c in COUNTRIES:
   row=dict(country=c,survey_period=str(per),survey_cutoff_date=cutoff.date().isoformat(),alignment=policy,context_complete=True)
   for indicator in FEATURES:
    g=by[c,indicator];freq='M' if indicator in MONTHLY else 'Q'
    if policy=='teammate_lag2m_lag1q':
     ref=str(per-2) if freq=='M' else str(per.asfreq('Q')-1)
     candidates=g[g.reference_period==ref]
    elif policy=='documented_fixed_days':
     lag=int(rules.loc[indicator,'fixed_day_sensitivity_lag'])
     candidates=g[g.period_end+pd.Timedelta(days=lag)<=cutoff]
    else:raise ValueError(policy)
    if candidates.empty:
     row.update({indicator:np.nan,indicator+'_reference_period':'',indicator+'_period_end':'',indicator+'_assumed_ready_date':''});row['context_complete']=False
    else:
     chosen=candidates.iloc[-1];ref=chosen.reference_period
     ready=(chosen.period_end+pd.Timedelta(days=int(rules.loc[indicator,'fixed_day_sensitivity_lag']))).date().isoformat()
     row.update({indicator:float(chosen.value),indicator+'_reference_period':ref,indicator+'_period_end':chosen.period_end.date().isoformat(),indicator+'_assumed_ready_date':ready})
     if policy=='documented_fixed_days':assert ready<=row['survey_cutoff_date']
   rows.append(row)
 return pd.DataFrame(rows)

def fit_state(train,current,window,scaler='zscore',clusters=3):
 """One pooled model on country-standardised unique country-month rows, past only."""
 ztrain=[];zcurrent=[];scale_rows=[]
 for c in COUNTRIES:
  a=train[train.country==c];b=current[current.country==c]
  assert len(a)==window and len(b)==1
  x=a[FEATURES].to_numpy(float);y=b[FEATURES].to_numpy(float)
  if scaler=='zscore':loc=x.mean(axis=0);scale=x.std(axis=0,ddof=0)
  elif scaler=='robust':loc=np.median(x,axis=0);scale=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
  else:raise ValueError(scaler)
  constant=scale<1e-10;scale[constant]=1.0
  ztrain.append((x-loc)/scale);zcurrent.append((y-loc)/scale)
  for ind,l,s,co in zip(FEATURES,loc,scale,constant):scale_rows.append(dict(country=c,indicator=ind,center=float(l),scale=float(s),constant_historical_scale=bool(co)))
 z=np.vstack(ztrain);test=np.vstack(zcurrent)
 model=KMeans(n_clusters=clusters,n_init=20,random_state=42).fit(z)
 labels=model.labels_;counts=np.bincount(labels,minlength=clusters)

 order=sorted(range(clusters),key=lambda i:tuple(model.cluster_centers_[i,[0,2,1]]));mapping={v:k+1 for k,v in enumerate(order)}
 pred=model.predict(test);sil=float(silhouette_score(z,labels)) if len(np.unique(labels))>1 else np.nan
 state=[];centroids=[]
 for old in order:
  centroid=model.cluster_centers_[old]
  for indicator,v in zip(FEATURES,centroid):centroids.append(dict(local_state=mapping[old],indicator=indicator,centroid_standardized_value=float(v),training_cluster_size=int(counts[old])))
 for c,label,values in zip(COUNTRIES,pred,test):
  center=model.cluster_centers_[label];parts=[]
  for ind in ['hicp','unemployment','deposit_rate']:
   v=float(center[FEATURES.index(ind)]);level='relatively high' if v>.35 else 'relatively low' if v<-.35 else 'near its recent norm'
   parts.append(f'{ind.replace("_"," ")}: {level}')
  description=('Macro profile based on the previous '+str(window)+' months: '+ '; '.join(parts)+'. '
   'This is a descriptive cluster relative to each country\'s past, not a forecast or an official recession label.')
  state.append(dict(country=c,regime_local_id=mapping[int(label)],regime_description=description,
   distance_to_centroid=float(np.linalg.norm(values-center)),training_silhouette=sil,min_training_cluster_size=int(counts.min()),
   **{'scaled_'+ind:float(v) for ind,v in zip(FEATURES,values)}))
 return pd.DataFrame(state),pd.DataFrame(centroids),pd.DataFrame(scale_rows)

def build_regimes(contexts,windows=(12,36,60),scalers=('zscore','robust'),test_start='2020-04'):
 all_states=[];all_centers=[];all_scales=[];diagnostics=[]
 for policy,g in contexts.groupby('alignment',sort=False):
  for period in sorted(g.survey_period.unique()):
   if period<test_start:continue
   per=pd.Period(period,'M');current=g[g.survey_period==period]
   for window in windows:
    first=str(per-window);last=str(per-1)
    train=g[g.survey_period.between(first,last)&g.context_complete]
    eligible=len(train)==window*6 and current.context_complete.all() and len(current)==6
    for scaler in scalers:
     meta=dict(alignment=policy,survey_period=period,window_months=window,scaler=scaler,train_start=first,train_end=last,
      n_train_country_months=len(train),regime_available=bool(eligible),regime_type='pooled_KMeans3_country_scaled',snapshot_status='retrospective_current_completed_snapshot')
     diagnostics.append(meta)
     if not eligible:
      all_states.extend(dict(meta,country=c,regime_description='Regime unavailable: insufficient complete prior window; observation retained.') for c in COUNTRIES)
      continue
     assert train.survey_period.max()<period
     states,centers,scales=fit_state(train,current,window,scaler)
     all_states.extend(dict(meta,**x) for x in states.to_dict('records'))
     all_centers.extend(dict(meta,**x) for x in centers.to_dict('records'))
     all_scales.extend(dict(meta,**x) for x in scales.to_dict('records'))
 return tuple(pd.DataFrame(x) for x in [all_states,all_centers,all_scales,diagnostics])

def history_cols(n=3):return [f'c3110_history{i}_{suffix}' for i in range(1,n+1) for suffix in ['value','wave','period','months_ago']]

def prepare_survey(root=ROOT,out=None):
 root=Path(root);cols=['a0010','a0020','a0030','survey_period','survey_year','survey_month',*PERSONA_FIELDS.values()]
 static=pd.read_csv(root/INPUTS['static'],usecols=cols,dtype={'a0010':str},low_memory=False)
 assert not static.duplicated(['a0010','a0030']).any()
 assert set(static.a0020)==set(COUNTRIES)
 periods=pd.PeriodIndex.from_fields(year=2020+(static.a0030.to_numpy()-1)//12,month=(static.a0030.to_numpy()-1)%12+1,freq='M')
 assert np.array_equal(periods.astype(str),static.survey_period.to_numpy())
 labels=pd.read_csv(root/INPUTS['labels'],usecols=['a0010','a0030','target_value','target_valid'],dtype={'a0010':str})
 assert not labels.duplicated(['a0010','a0030']).any() and labels.target_valid.all()
 static=static.merge(labels,on=['a0010','a0030'],validate='one_to_one');assert static.target_value.isin(range(1,6)).all()
 assert len(static)==len(labels)
 static['row_id']=static.a0010+'_w'+static.a0030.astype(str)
 keys=pd.read_csv(root/INPUTS['existing_baseline_predictions'],usecols=['row_id'])
 assert len(keys)==4320 and keys.row_id.is_unique
 sample=keys.merge(static,on='row_id',validate='one_to_one');assert len(sample)==4320
 needed=set(sample.row_id);chunks=[];history_checks=[]

 count=0;any_history=0;full3=0;last=None
 for h in pd.read_csv(root/INPUTS['history'],usecols=['a0010','a0030',*history_cols()],dtype={'a0010':str},chunksize=100000):
  assert not h.duplicated(['a0010','a0030']).any()
  row_ids=h.a0010+'_w'+h.a0030.astype(str);count+=len(h)
  for i in range(1,4):
   valid=h[f'c3110_history{i}_value'].notna();w=h.loc[valid,f'c3110_history{i}_wave'];v=h.loc[valid,f'c3110_history{i}_value'];gap=h.loc[valid,f'c3110_history{i}_months_ago']
   assert v.isin(range(1,6)).all() and (w<h.loc[valid,'a0030']).all() and (gap==h.loc[valid,'a0030']-w).all()
   actual=pd.PeriodIndex(h.loc[valid,f'c3110_history{i}_period'],freq='M')
   expected=pd.PeriodIndex.from_fields(year=2020+(w.astype(int).to_numpy()-1)//12,month=(w.astype(int).to_numpy()-1)%12+1,freq='M')
   assert (actual==expected).all()
   if i>1:assert h.loc[valid,f'c3110_history{i-1}_wave'].gt(w).all()
  any_history+=int(h.c3110_history1_value.notna().sum());full3+=int(h.c3110_history3_value.notna().sum())
  chunks.append(h.loc[row_ids.isin(needed)])
 assert count==len(static)
 h=pd.concat(chunks);sample=sample.merge(h,on=['a0010','a0030'],validate='one_to_one',how='left',indicator=True)
 assert sample._merge.eq('both').all();sample=sample.drop(columns='_merge')

 lookup=labels.set_index(['a0010','a0030']).target_value
 for i in range(1,4):
  mask=sample[f'c3110_history{i}_value'].notna();index=pd.MultiIndex.from_arrays([sample.loc[mask,'a0010'],sample.loc[mask,f'c3110_history{i}_wave'].astype(int)])
  assert np.array_equal(lookup.reindex(index).to_numpy(),sample.loc[mask,f'c3110_history{i}_value'].to_numpy())
 sample=sample.rename(columns={'a0020':'country','target_value':'c3110'})
 population=static.groupby(['a0020','survey_period']).size().rename('n_respondent_waves').reset_index().rename(columns={'a0020':'country'})
 stat=dict(population_rows=len(static),unique_respondents=int(static.a0010.nunique()),first_month=min(static.survey_period),last_month=max(static.survey_period),rows_with_any_prior_answer=any_history,rows_with_three_prior_answers=full3,
  fixed_sample_rows=len(sample),sample_provenance='Existing local baseline fixed IDs; equality with teammate November 7 Drive cache NOT verified',sample_sha256=sha(root/INPUTS['existing_baseline_predictions']))
 if out:
  sample.to_csv(Path(out)/'fixed_evaluation_inputs.csv',index=False);population.to_csv(Path(out)/'survey_population_counts.csv',index=False);save_json(Path(out)/'survey_validation.json',stat)

 counts=static.groupby(['a0020','survey_period','target_value']).size().unstack(fill_value=0).reindex(columns=range(1,6),fill_value=0)
 benchmark=[];prob=[]
 for row in sample.itertuples():
  last=getattr(row,'c3110_history1_value')
  if pd.notna(last):p=np.eye(5)[int(last)-1]
  else:
   per=pd.Period(row.survey_period,'M');c=counts.loc[row.country];a=c.loc[c.index.to_series().between(str(per-6),str(per-1))].sum().to_numpy(float);p=a/a.sum() if a.sum() else np.ones(5)/5
  prob.append(p)
 prob=np.array(prob);y=sample.c3110.to_numpy(int);pred=prob.argmax(axis=1)+1
 benchmark=dict(condition='last_valid_answer_persistence_else_past_6m_country_distribution',n=len(y),accuracy=float(accuracy_score(y,pred)),f1_macro=float(f1_score(y,pred,labels=range(1,6),average='macro',zero_division=0)),brier=float(np.mean(np.sum((prob-np.eye(5)[y-1])**2,axis=1))),history_present_rows=int(sample.c3110_history1_value.notna().sum()),comparison_status='Local fixed sample only; not a paired comparison to notebook reported 64.2% until exact saved IDs are supplied')
 if out:pd.DataFrame([benchmark]).to_csv(Path(out)/'history_persistence_benchmark.csv',index=False)
 return sample,population,stat

def make_prompt(row,context,state=None,include_macro=True,include_history=True):
 """No current label or regime fitted using current/future labels enters the prompt."""
 c=row.get('country',row.get('a0020'));lines=[f'Survey period: {row["survey_period"]}','',f'Respondent profile:\n- country: {NAMES[c]}']
 for name,col in PERSONA_FIELDS.items():
  value=row[col]
  if pd.notna(value):
   if isinstance(value,(float,np.floating)) and value.is_integer():value=int(value)
   lines.append(f'- {name}: {str(value).replace(" (released recode)","")}')
 if include_history:
  history=[]
  for i in [3,2,1]:
   value=row.get(f'c3110_history{i}_value')
   if pd.notna(value):history.append(f'- {row[f"c3110_history{i}_period"]} ({int(row[f"c3110_history{i}_months_ago"])} months before this survey): {int(value)} — {OPTIONS[int(value)]}')
  lines+=['','Previous answers to the same question (oldest to most recent; gaps may exist):\n'+'\n'.join(history) if history else 'Previous answers to the same question: unavailable.']
 if include_macro:
  if context['alignment']=='teammate_lag2m_lag1q':
   lines+=['','Macroeconomic context (original dataset values):',f'  Monthly indicators ({context["hicp_reference_period"]}):']
   lines.extend(f'  - {FIELDS[ind]}: {float(context[ind]):.2f}' for ind in MONTHLY)
   lines.append(f'  Quarterly indicators (survey quarter minus one quarter: {context["nominal_gdp_reference_period"]}):')
   lines.extend(f'  - {FIELDS[ind]}: {float(context[ind]):.2f}' for ind in QUARTERLY)
  else:
   lines+=['','Macroeconomic context (original completed dataset values; indicator-specific fixed-lag assumptions):']
   for ind in FEATURES:lines.append(f'- {FIELDS[ind]} ({context[ind+"_reference_period"]}): {context[ind]:.2f}')
 if state is not None:
  lines+=['','Additional macroeconomic regime context:',str(state['regime_description'])]
 lines+=['',f'Question: {QUESTION}','Options:',*[f'  {k}: {v}' for k,v in OPTIONS.items()],'',
  'Previous answers describe expectations at those earlier dates, not observed financial outcomes. '
  'Use their timing together with the profile and macroeconomic context to predict the current answer. '
  'Give the probability that this respondent picks each option (keys "1".."5", summing to 1).']
 return '\n'.join(lines)

def audit_notebook(source,out):
 j=json.loads(Path(source).read_text());cells=j['cells'];scores=[];info=[]
 for i,c in enumerate(cells):
  text=''.join(c.get('source',[]));info.append(dict(cell=i,cell_type=c['cell_type'],code_sha256=hashlib.sha256(text.encode()).hexdigest()))
  for o in c.get('outputs',[]):
   plain=o.get('data',{}).get('text/plain',[])
   plain=''.join(plain) if isinstance(plain,list) else plain
   if 'Persona + Raw Macro + History (claude-haiku-5-5)' in plain and 'accuracy' in plain:
    import re
    m=re.search(r'\)\s+(1200|4320)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)',plain)
    if m:scores.append(dict(evaluation='pooled' if m[1]=='1200' else 'monthly_rolling',n=int(m[1]),accuracy=float(m[2]),f1_macro=float(m[3]),brier=float(m[4]),evidence='Saved notebook display, rounded; raw predictions/cache not available locally',cell=i))
 pd.DataFrame(scores).to_csv(Path(out)/'teammate_reported_scores.csv',index=False)
 pd.DataFrame(info).to_csv(Path(out)/'teammate_notebook_cell_manifest.csv',index=False)
 return scores

def verify_teammate_control_prompt(source,row,context):
 """Golden comparison against the supplied notebook's function definitions only."""
 j=json.loads(Path(source).read_text())
 code=next(''.join(c.get('source',[])) for c in j['cells'] if 'def build_prompt(row):' in ''.join(c.get('source',[])))
 funcs=ast.Module(body=[x for x in ast.parse(code).body if isinstance(x,ast.FunctionDef)],type_ignores=[])
 env=dict(pd=pd,COUNTRY_NAMES=NAMES,PERSONA_FIELDS=PERSONA_FIELDS,MONTHLY_MACRO_FIELDS=list(MONTHLY.values()),QUARTERLY_MACRO_FIELDS=list(QUARTERLY.values()),N_HISTORY=3,OPTIONS=OPTIONS,QUESTION=QUESTION)
 exec(compile(funcs,'teammate_prompt_functions','exec'),env)
 original=dict(row,a0020=row['country'],survey_date=pd.Timestamp(row['survey_period']+'-01'),monthly_macro_date=pd.Timestamp(context['hicp_period_end']),quarterly_macro_date=pd.Timestamp(context['nominal_gdp_period_end']))
 original.update({col:context[ind] for ind,col in FIELDS.items()})
 assert make_prompt(row,context)==env['build_prompt'](original)
 return True

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--root',default=str(ROOT));parser.add_argument('--output',default=str(HERE/'prepared'));args=parser.parse_args();root=Path(args.root);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 macro,audit=load_macro(root);audit.to_csv(out/'macro_input_audit.csv',index=False);lag_rules().to_csv(out/'indicator_fixed_lag_rules.csv',index=False)
 manifest=[dict(role=k,path=v,sha256=sha(root/v),bytes=(root/v).stat().st_size) for k,v in INPUTS.items()]
 save_json(out/'input_manifest.json',manifest)
 source=root.parent/'coding/six_country_persona_raw_macro_history (1).ipynb'
 if source.exists():
  (HERE/'inputs').mkdir(exist_ok=True);copy=HERE/'inputs/teammate_raw_macro_history.ipynb';shutil.copy2(source,copy);audit_notebook(source,out)
 contexts=pd.concat([build_contexts(macro,p) for p in ['teammate_lag2m_lag1q','documented_fixed_days']],ignore_index=True)
 contexts.to_csv(out/'macro_context_by_country_month.csv',index=False)
 print('Macro input and fixed-lag contexts prepared.',flush=True)
 states,centers,scales,diagnostics=build_regimes(contexts)
 for name,table in [('regime_context_by_country_month',states),('training_centroids',centers),('training_scalers',scales),('regime_window_eligibility',diagnostics)]:table.to_csv(out/(name+'.csv'),index=False)
 print('Regime models fitted on historical contexts only.',flush=True)
 sample,population,stat=prepare_survey(root,out)
 coverage=population.merge(contexts,on=['country','survey_period'],validate='one_to_many')
 coverage[['country','survey_period','n_respondent_waves','alignment','context_complete']].to_csv(out/'survey_macro_coverage.csv',index=False)
 per=states.merge(population,on=['country','survey_period'],validate='many_to_one')
 per.groupby(['alignment','scaler','window_months','regime_available']).n_respondent_waves.agg(['sum','count']).reset_index().to_csv(out/'regime_population_eligibility.csv',index=False)
 fixed=sample[['row_id','country','survey_period']].merge(states,on=['country','survey_period'],validate='many_to_many')
 fixed.groupby(['alignment','scaler','window_months','regime_available']).size().rename('n_fixed_sample_rows').reset_index().to_csv(out/'regime_fixed_sample_eligibility.csv',index=False)
 common=states.groupby(['alignment','scaler','survey_period']).regime_available.all().reset_index(name='all_windows_available')
 common.to_csv(out/'common_test_months.csv',index=False)

 policy='teammate_lag2m_lag1q';g=contexts[contexts.alignment==policy];test_period='2024-06';train=g[g.survey_period.between('2021-06','2024-05')];current=g[g.survey_period==test_period]
 a,ac,asc=fit_state(train,current,36)
 altered=g.copy();altered.loc[altered.survey_period>'2024-06',FEATURES]=1e9
 b,bc,bsc=fit_state(altered[altered.survey_period.between('2021-06','2024-05')],altered[altered.survey_period==test_period],36)
 assert a.equals(b) and ac.equals(bc) and asc.equals(bsc)
 example=sample.sort_values('survey_period').iloc[-1].to_dict();ctx=contexts[(contexts.country==example['country'])&(contexts.survey_period==example['survey_period'])&(contexts.alignment==policy)].iloc[0]
 state=states[(states.country==example['country'])&(states.survey_period==example['survey_period'])&(states.alignment==policy)&(states.window_months==36)&(states.scaler=='zscore')].iloc[0]
 prompt=make_prompt(example,ctx,state);changed=dict(example,c3110=999);assert prompt==make_prompt(changed,ctx,state)
 (out/'prompt_example_with_regime.txt').write_text(prompt)
 (out/'prompt_example_control.txt').write_text(make_prompt(example,ctx))
 quality=[dict(check='no_future_context_changes_earlier_regime_fit',passed=True),dict(check='changing_current_target_does_not_change_prompt',passed=True),dict(check='all_six_countries_and_nine_macro_columns_present',passed=len(audit)==12),dict(check='all_completed_macro_values_nonmissing',passed=audit.missing_indicator_cells.sum()==0),dict(check='respondent_history_is_strictly_past_and_matches_actual_prior_labels',passed=True),dict(check='no_respondent_duplication_in_macro_regime_training',passed=not contexts.duplicated(['alignment','country','survey_period']).any()),dict(check='training_window_ends_before_test_month',passed=(diagnostics.train_end<diagnostics.survey_period).all()),dict(check='evaluation_sample_keys_unique',passed=sample.row_id.is_unique),dict(check='all_input_hashes_unchanged',passed=all(sha(root/x['path'])==x['sha256'] for x in manifest)),dict(check='all_population_rows_have_matched_macro_context_in_both_arms',passed=coverage.context_complete.all()),dict(check='no_llm_API_calls_performed',passed=True)]
 if source.exists():quality.append(dict(check='raw_history_control_prompt_exactly_matches_teammate_code',passed=verify_teammate_control_prompt(source,example,ctx)))
 assert all(x['passed'] for x in quality);pd.DataFrame(quality).to_csv(out/'quality_checks.csv',index=False)
 save_json(out/'run_summary.json',dict(**stat,macro_context_rows=len(contexts),regime_rows=len(states),successful_regime_fits=int(diagnostics.regime_available.sum()),quality_checks=len(quality),API_calls=0,inputs='Unchanged teammate completed workbooks; no corrected snapshot substitution',historical_release_research='Deferred by user; not read by this pipeline'))
 print(json.dumps(stat,indent=2),flush=True)

if __name__=='__main__':main()
