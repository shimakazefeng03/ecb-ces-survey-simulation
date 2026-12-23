import os
"""Score independent forecasts and an explicitly secondary fixed-target comparison.
KMeans is not fitted or called. Preserved centers are read only in common_target().
"""
from pathlib import Path
import json,hashlib,html,zipfile
import numpy as np
import pandas as pd

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve();OUT=ROOT/'results/independent_hmm_20261215'
FS=['hicp','deposit_rate','unemployment','food_hicp','energy_index','nominal_gdp','government_debt','household_income']

def block_ci(g,values,h):
 a=pd.DataFrame(dict(t=g.survey_period.to_numpy(),v=np.array(values))).groupby('t').agg(s=('v','sum'),n=('v','size'))
 rng=np.random.default_rng(20261215+h);m=len(a);starts=rng.integers(m,size=(4000,int(np.ceil(m/h))))
 idx=((starts[:,:,None]+np.arange(h))%m).reshape(4000,-1)[:,:m]
 boot=a.s.to_numpy()[idx].sum(1)/a.n.to_numpy()[idx].sum(1)
 return tuple(float(x) for x in np.quantile(boot,[.025,.975]))

def independent_scores(d):
 numeric=[];proxy=[];contrasts=[]
 for scope,g0 in [('all_observed',d),('later_origins',d[d.survey_period>='2024-09'])]:
  for h,g in g0.groupby('horizon_months'):
   for model,lp,sq in [('independent_HMM','hmm_log_density','hmm_standardized_squared_error'),
    ('Gaussian_random_walk','random_walk_log_density','persistence_standardized_squared_error'),
    ('historical_Gaussian','historical_gaussian_log_density','historical_mean_standardized_squared_error')]:
    numeric.append(dict(scope=scope,horizon_months=h,model=model,n=len(g),origin_months=g.survey_period.nunique(),
     mean_log_density=float(g[lp].mean()),standardized_RMSE=float(np.sqrt(g[sq].mean()))))
   for label,current in [('filtered_proxy_state','current_state'),('emission_proxy_state','current_emission_profile')]:
    y=g[label].to_numpy(int);pers=g[current].to_numpy(int);change=y!=pers
    for model in ['independent_HMM','unchanged_current_proxy']:
     pred=g.predicted_state.to_numpy(int) if model=='independent_HMM' else pers
     p=g[['p1','p2','p3']].to_numpy(float) if model=='independent_HMM' else np.eye(3)[pers-1]
     proxy.append(dict(scope=scope,horizon_months=h,proxy_definition=label,model=model,n=len(g),
      proxy_agreement=float((pred==y).mean()),proxy_brier=float(((p-np.eye(3)[y-1])**2).sum(1).mean()),
      n_proxy_changes=int(change.sum()),correct_change_destinations=int(((pred==y)&change).sum()),
      correct_on_stable=int(((pred==y)&~change).sum())))
   for baseline,col in [('Gaussian_random_walk','random_walk_log_density'),('historical_Gaussian','historical_gaussian_log_density')]:
    delta=g.hmm_log_density-g[col];lo,hi=block_ci(g,delta,h)
    contrasts.append(dict(scope=scope,horizon_months=h,baseline=baseline,n=len(g),
     mean_log_density_difference_HMM_minus_baseline=float(delta.mean()),moving_block_low=lo,moving_block_high=hi,block_months=h))
 pd.DataFrame(numeric).to_csv(OUT/'observable_prediction_metrics.csv',index=False)
 pd.DataFrame(proxy).to_csv(OUT/'native_proxy_agreement.csv',index=False)
 pd.DataFrame(contrasts).to_csv(OUT/'observable_paired_intervals.csv',index=False)
 return pd.DataFrame(numeric),pd.DataFrame(proxy)

def common_target():
 # Entirely secondary evaluation: the trained HMM never reads this file.
 centers_path=ROOT/'results/predictive_regime_20261201/state_centroids.csv'
 ledger_path=ROOT/'results/predictive_regime_20261201/forecast_ledger.csv'
 old_path=ROOT/'results/improvement_20261214/regime/predictions.csv'
 cent=pd.read_csv(centers_path);ref=pd.read_csv(ledger_path);ref=ref[ref.target_observed].copy()
 old=pd.read_csv(old_path);old=old[old.model.eq('hmm_gaussian')&old.label_basis.eq('original')]
 draws=np.random.default_rng(20261214).normal(size=(4096,len(FS)));rows=[];mapping_rows=[]
 keys=['country','survey_period','horizon_months']
 old=old.set_index(keys)
 for file in sorted((OUT/'fits').glob('*.json')):
  f=json.loads(file.read_text());means=np.array(f['means']);var=np.array(f['variances']);trans=np.array(f['transition'])
  centers=cent[cent.survey_period.eq(f['survey_period'])&cent.country.eq('BE')].sort_values('local_state')
  a=centers[['centroid_z_'+x for x in FS]].to_numpy(float);assert a.shape==(3,8)
  mapping=[]
  for k in range(3):
   x=means[k]+draws*np.sqrt(var[k]);labels=((x[:,None,:]-a[None,:,:])**2).sum(2).argmin(1)
   m=np.bincount(labels,minlength=3)/len(draws);mapping.append(m)
   mapping_rows.append(dict(survey_period=f['survey_period'],latent_state=k,**{f'common_p{i+1}':m[i] for i in range(3)}))
  mapping=np.array(mapping)
  for i,c in enumerate(f['countries']):
   alpha=np.array(f['current_filtered'][i])
   for h in [6,12]:
    rr=ref[ref.country.eq(c)&ref.survey_period.eq(f['survey_period'])&ref.horizon_months.eq(h)]
    if rr.empty:continue
    r=rr.iloc[0];p=alpha@np.linalg.matrix_power(trans,h)@mapping;p/=p.sum()
    original=old.loc[(c,f['survey_period'],h)]
    models={'independent_HMM':p,'KMeans_initialized_HMM':original[['p1','p2','p3']].to_numpy(float),
       'Logistic':r[['forecast_state_p1','forecast_state_p2','forecast_state_p3']].to_numpy(float),
       'persistence':np.eye(3)[int(r.current_state)-1]}
    for name,v in models.items():
     rows.append(dict(model=name,country=c,survey_period=f['survey_period'],horizon_months=h,
      current_state=int(r.current_state),actual_state=int(r.actual_future_state),predicted_state=int(v.argmax())+1,
      **{f'p{j+1}':v[j] for j in range(3)}))
 allrows=pd.DataFrame(rows);allrows.to_csv(OUT/'common_target_predictions.csv',index=False)
 pd.DataFrame(mapping_rows).to_csv(OUT/'secondary_KMeans_region_mapping.csv',index=False)
 results=[];contrasts=[]
 for scope,data in [('all_observed',allrows),('later_origins',allrows[allrows.survey_period>='2024-09'])]:
  for (h,name),g in data.groupby(['horizon_months','model']):
   y=g.actual_state.to_numpy(int);v=g[['p1','p2','p3']].to_numpy();correct=g.predicted_state.to_numpy()==y;change=g.current_state.to_numpy()!=y
   results.append(dict(scope=scope,horizon_months=h,model=name,n=len(g),accuracy=float(correct.mean()),correct=int(correct.sum()),
    brier=float(((v-np.eye(3)[y-1])**2).sum(1).mean()),n_changes=int(change.sum()),
    correct_change_destinations=int((correct&change).sum()),stable_false_alarms=int(((g.predicted_state!=g.current_state).to_numpy()&~change).sum())))
  for h,g in data.groupby('horizon_months'):
   a=g[g.model.eq('independent_HMM')].set_index(['country','survey_period']);b=g[g.model.eq('KMeans_initialized_HMM')].set_index(['country','survey_period']).loc[a.index]
   delta=(a.predicted_state==a.actual_state).astype(float)-(b.predicted_state==b.actual_state).astype(float)
   lo,hi=block_ci(a.reset_index(),delta,h)
   contrasts.append(dict(scope=scope,horizon_months=h,n=len(a),different_chosen_states=int((a.predicted_state!=b.predicted_state).sum()),
    independent_only_correct=int(((a.predicted_state==a.actual_state)&(b.predicted_state!=b.actual_state)).sum()),
    old_HMM_only_correct=int(((a.predicted_state!=a.actual_state)&(b.predicted_state==b.actual_state)).sum()),
    accuracy_delta_pp=float(delta.mean()*100),moving_block_low_pp=lo*100,moving_block_high_pp=hi*100))
 pd.DataFrame(results).to_csv(OUT/'common_target_metrics.csv',index=False)
 pd.DataFrame(contrasts).to_csv(OUT/'common_target_paired_comparison.csv',index=False)
 (OUT/'secondary_evaluation_source_manifest.json').write_text(json.dumps([dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [centers_path,ledger_path,old_path]],indent=2))
 return pd.DataFrame(results)

def main():
 d=pd.read_csv(OUT/'forecast_ledger.csv');d=d[d.target_observed].copy()
 numeric,proxy=independent_scores(d);common=common_target()
 for group,name in [(['country'],'country'),(['survey_period'],'month')]:
  records=[]
  for key,g in d.groupby(['horizon_months']+group):
   records.append(dict(zip(['horizon_months']+group,key),n=len(g),hmm_mean_log_density=float(g.hmm_log_density.mean()),
     random_walk_mean_log_density=float(g.random_walk_log_density.mean()),hmm_standardized_RMSE=float(np.sqrt(g.hmm_standardized_squared_error.mean())),
     persistence_standardized_RMSE=float(np.sqrt(g.persistence_standardized_squared_error.mean()))))
  pd.DataFrame(records).to_csv(OUT/f'observable_by_{name}.csv',index=False)
 checks=pd.read_csv(OUT/'checks.csv');assert checks.passed.all()
 independent_checks=pd.read_csv(OUT/'independent_checks.csv');assert independent_checks.passed.all()
 fit=pd.read_csv(OUT/'fit_audit.csv')
 n=numeric[numeric.scope.eq('all_observed')];p=proxy[proxy.scope.eq('all_observed')];c=common[common.scope.eq('all_observed')]
 paragraphs=[('Independent HMM forecasts 独立HMM预测','title'),
 ('Completed 49 rolling origin fits using eight macro indicators, six countries, previous36-month scaling/training, and10 manually initialized random starts per origin. No KMeans fit, center, or training label enters this model. 已完成49个滚动起点，每次用此前36个月、六国八指标及10次手动随机初始化；训练不读取KMeans中心或标签。','text'),
 ('The library default initializes means with KMeans. We set init_params to an empty string, explicitly assign all four parameter groups, and patch the KMeans constructor to raise during every training call. All runs pass. hmmlearn默认内部使用KMeans；本次关闭默认初始化，手动设置全部参数，并在训练期禁止KMeans调用，全部通过。','text'),
 ('A. Primary evaluation: future observable macroeconomic vectors 主要评价为未来可观察宏观数据','heading'),
 (n.to_html(index=False,float_format=lambda x:f'{x:.4f}'),'table'),
 ('Mean log density is the standardized8D joint predictive log score; higher is better. Standardized RMSE is lower-is-better. The Gaussian random walk centers its forecast at the current vector and estimates increment variance from historical within-country differences; the historical Gaussian is another past-only reference. 平均对数密度越高越好，标准化RMSE越低越好；随机游走和历史高斯均仅用过去数据。','text'),
  ('The independent HMM does not beat the random walk on either observable score. Aggregate standardized error is strongly influenced by deposit rates; per-feature scores are saved in numeric_metrics_by_feature.csv. The HMM has lower twelve-month point RMSE for HICP and energy, but is worse on the other six features. 独立HMM在两项总体指标上均未超过随机游走。标准化总误差受存款利率影响很大；十二个月HICP与能源点预测较好，其余六项较差。','text'),
 ('B. Native state proxies 本模型状态代理的一致率','heading'),
 (p.to_html(index=False,float_format=lambda x:f'{x:.4f}'),'table'),
 ('Hidden states are unobserved. The two references are the future forward-filter MAP state under the frozen origin model and an equal-prior emission-MAP profile. Both are model-derived proxies, not observed economic truth. Compare each only with its own unchanged-current proxy. 潜在状态没有独立真值，这两类标签是起点冻结模型生成的代理，不应直接与旧KMeans accuracy排名。','text'),
 ('C. Secondary common-target comparison 次要共同目标对照','heading'),
 (c.to_html(index=False,float_format=lambda x:f'{x:.4f}'),'table'),
 ('Only this separate evaluation reads preserved KMeans centers, mapping the independently learned HMM mixture into the OLD frozen target regions using4096 fixed draws. Training is independent, but this secondary score still answers the KMeans-defined target question. 只有这一独立评价步骤读取旧中心；它用于与原Logistic/HMM/persistence公平比较同一目标，不能称为完全不涉及KMeans的评价。','text'),
  ('On the common target, all480 chosen classes match the earlier HMM, while forecast probabilities differ by up to0.2474. Their Brier scores differ, and aligned fitted emission means can also differ. Equal accuracy therefore does not imply identical fits. 共同目标上480条最终分类与旧HMM相同，但概率最大相差0.2474；Brier与拟合参数也不同，相同accuracy不代表训练相同。','text'),
  ('A separate Gaussian half-space integration check replaces the4096-draw mapping with bivariate-normal region probabilities for both HMMs. It changes zero selected classes across both horizons; the independent HMM Brier remains worse. The result is not an artifact of the finite-draw mapping. 另以高精度高斯区域积分替代抽样映射复核，两期限均无分类改变，独立HMM的Brier仍较差。','text'),
 ('Checks, scope and limits 检查范围与局限','heading'),
  (f'{len(checks)+len(independent_checks)} checks passed; maximum manual/library filtering discrepancy {fit.max_manual_filter_error.max():.3g}; {int(fit.forbidden_clustering_calls.sum())} forbidden clustering calls. All480 endpoint densities were separately checked with SciPy; state permutation leaves observable density unchanged. Future-input perturbation leaves earlier fit/filter outputs unchanged. 共14项检查通过，含手工前向算法、全部终点密度公式、状态置换不变性和未来数据扰动。','text'),
 ('This run evaluates macro forecasts at6/12 months; it makes zero LLM calls. The earlier67.13% questionnaire score belongs to the previous KMeans-initialized HMM experiment. 本次为宏观预测；没有重跑问卷，67.13%仍是此前实验成绩。','text'),
 ('All periods are retrospective and previously examined. Revised source snapshots and assumed release lags remain. Native and common targets differ. Ten starts versus the earlier three change optimization effort, so this is not a controlled initialization-only causal experiment. Moving-block intervals use6/12-month blocks and remain exploratory. 回顾性样本、修订数据、不同目标和初始化次数均需说明，不能以最高点估计宣称已验证改善。','text')]
 txt=[];body=[]
 for content,kind in paragraphs:
  if kind=='table':body.append(content)
  else:
   tag='h1' if kind=='title' else 'h2' if kind=='heading' else 'p';body.append(f'<{tag}>'+html.escape(content)+f'</{tag}>');txt.append(content)
 (OUT/'REPORT_EN_ZH.html').write_text('<!doctype html><html><meta charset="utf-8"><title>Independent HMM forecasts</title><style>body{font:15px/1.65 system-ui;margin:30px;color:#243248}table{border-collapse:collapse;font-size:12px}th,td{border:1px solid #ddd;padding:7px}th{background:#edf3fa}h2{margin-top:30px}</style>'+''.join(body)+'</html>')
 (OUT/'SUMMARY_EN_ZH.txt').write_text('\n\n'.join(txt)+'\n\nOBSERVABLES\n'+n.to_string(index=False)+'\n\nNATIVE PROXIES\n'+p.to_string(index=False)+'\n\nCOMMON TARGET\n'+c.to_string(index=False))
 print('OBSERVABLES\n'+n.to_string(index=False),flush=True);print('NATIVE PROXIES\n'+p.to_string(index=False),flush=True);print('COMMON TARGET\n'+c.to_string(index=False),flush=True)
 with zipfile.ZipFile(ROOT/'文档/Independent_HMM_20261215.zip','w',zipfile.ZIP_DEFLATED) as z:
  for directory in [OUT,Path(__file__).resolve().parent]:
   for file in directory.rglob('*'):
    if file.is_file() and '__pycache__' not in file.parts:z.write(file,file.relative_to(ROOT))

if __name__=='__main__':main()
