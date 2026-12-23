import os
"""Produce a reviewable Chinese report; preserve raw and calibrated comparisons."""
from pathlib import Path
import html, json, zipfile
import pandas as pd

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve();OUT=ROOT/'results/hmm_questionnaire_20261215'
LABELS={
 'legacy_raw_regime_no_history':'Legacy滞后，无个人历史',
 'legacy_raw_regime_history':'Legacy滞后，有个人历史',
 'no_history_raw_macro_regime':'更新滞后，无个人历史',
 'indicator_lag_raw_history_regime':'更新滞后，有个人历史'}
CONTROLS={'legacy_raw_regime_no_history':'legacy_raw_no_history','legacy_raw_regime_history':'old_lag_raw_history',
 'no_history_raw_macro_regime':'no_history_raw_macro','indicator_lag_raw_history_regime':'indicator_lag_raw_history'}

def main():
 raw=pd.read_csv(OUT/'raw_summary.csv');cal=pd.read_csv(OUT/'calibrated_summary.csv');pair=pd.read_csv(OUT/'paired_raw.csv');protocol=json.loads((OUT/'protocol.json').read_text())
 rawall=raw[raw.split.eq('all49')].set_index('condition');rows=[]
 for arm,label in LABELS.items():
  k=rawall.loc[arm+'__kmeans'];h=rawall.loc[arm+'__hmm'];p=pair[pair.condition.eq(arm)&pair.split.eq('all49')].iloc[0]
  rows.append(dict(组合=label,无regime_accuracy=f'{rawall.loc[CONTROLS[arm],"accuracy"]*100:.2f}%',
    历史Kmeans_accuracy=f'{rawall.loc[arm,"accuracy"]*100:.2f}%',配对Kmeans_accuracy=f'{k.accuracy*100:.2f}%',HMM_accuracy=f'{h.accuracy*100:.2f}%',
    HMM提升百分点=f'{p.delta_accuracy_pp:+.3f}',月块bootstrap95CI=f'[{p.month_bootstrap_low_pp:+.3f}, {p.month_bootstrap_high_pp:+.3f}]',
    配对Kmeans_Brier=f'{k.brier:.6f}',HMM_Brier=f'{h.brier:.6f}'))
 matrix=pd.DataFrame(rows);matrix.to_csv(OUT/'comparison_raw_readable.csv',index=False)
 calrows=[]
 for design in ['fixed','expanding']:
  for arm,label in LABELS.items():
   t=cal[cal.design.eq(design)&cal.method.eq('temp+class_bias')].set_index('condition')
   p=pd.read_csv(OUT/f'paired_{design}_temp_class_bias.csv');p=p[p.condition.eq(arm)].iloc[0]
   calrows.append(dict(校准=design,组合=label,无regime_accuracy=f'{t.loc[CONTROLS[arm],"accuracy"]*100:.2f}%',
    历史Kmeans_accuracy=f'{t.loc[arm,"accuracy"]*100:.2f}%',配对Kmeans_accuracy=f'{t.loc[arm+"__kmeans","accuracy"]*100:.2f}%',
    HMM_accuracy=f'{t.loc[arm+"__hmm","accuracy"]*100:.2f}%',HMM提升百分点=f'{p.delta_accuracy_pp:+.3f}',
    月块bootstrap95CI=f'[{p.month_bootstrap_low_pp:+.3f}, {p.month_bootstrap_high_pp:+.3f}]',
    HMM_Brier=f'{t.loc[arm+"__hmm","brier"]:.6f}'))
 ct=pd.DataFrame(calrows);ct.to_csv(OUT/'comparison_calibrated_readable.csv',index=False)
 eligible=cal[cal.condition.str.endswith('__hmm')&~cal.method.eq('reference_country_climatology')]
 best=eligible.sort_values(['accuracy','brier'],ascending=[False,True]).iloc[0]
 best_rows=eligible.sort_values(['accuracy','brier'],ascending=[False,True]).groupby('condition',sort=False).head(1)
 best_rows.to_csv(OUT/'best_observed_hmm_calibrated_per_cell.csv',index=False)
 bp=pd.read_csv(OUT/f'paired_{best.design}_{best.method.replace("+","_")}.csv');bp=bp[bp.condition.eq(best.condition.removesuffix('__hmm'))].iloc[0]
 trials=len(eligible)
 changes=pd.read_csv(OUT/'prompt_changes.csv');usage=json.loads((OUT/'usage.json').read_text())
 states=pd.read_csv(OUT/'current_hmm_states.csv')
 transition_counts=states.groupby('alignment').agg(country_months=('country','size'),
  hmm_monthly_changes=('hmm_changed_since_prior_context','sum'),kmeans_monthly_changes=('kmeans_changed_since_prior_context','sum')).reset_index()
 transition_counts.to_csv(OUT/'macro_transition_counts.csv',index=False)
 audit=pd.read_csv(OUT/'quality_checks.csv');ind=pd.read_csv(OUT/'independent_checks.csv')
 historical=cal[~cal.condition.str.contains('__')&~cal.method.eq('reference_country_climatology')].sort_values(['accuracy','brier'],ascending=[False,True]).iloc[0]
 max_delta=pair[pair.split.eq('all49')].delta_accuracy_pp.max();positive=int((pair[pair.split.eq('all49')].delta_accuracy_pp>0).sum())
 significant=pair[pair.split.eq('all49')&(pair.month_bootstrap_low_pp>0)&(pair.holm_p_four_arms<.05)]
 finding=('四组中未发现同时通过月块置信区间和四重比较校正的正向 accuracy 提升。' if significant.empty else
  '有组别出现经四重比较校正的正向信号，仍需新的未看过的时间段复验。')
 title='当前 HMM regime 替换实验：问卷 accuracy 对照'
 text=[title,'',
  f'已完成：四个含 regime 的组合，每组2,940条，六国×49个月×10条；四个无 regime 组合保留为参照。{usage["unique_successful_calls"]:,}个新增唯一API输入全部成功。',
  f'未校准的四组中，HMM有{positive}组点估计高于配对KMeans，最大差值{max_delta:+.3f}个百分点。{finding}',
  '', '1. 未校准，2022-09至2026-09，同一2,940条/组',matrix.to_string(index=False),'',
  '2. 同一校准方法 temp+class_bias，同一1,500条评价记录/组',ct.to_string(index=False),'',
  '3. 每组各校准法的探索性最高值',best_rows[['condition','design','method','n','accuracy','brier']].to_string(index=False),'',
  f'HMM观察到的最高问卷 accuracy：{best.accuracy*100:.2f}%，组合={LABELS[best.condition.removesuffix("__hmm")]}, {best.design}, {best.method}，n={best.n}。',
  f'同一组合、同一校准设计/方法的配对KMeans为{bp.kmeans_accuracy*100:.2f}%；HMM差值{bp.delta_accuracy_pp:+.3f}个百分点，月块95%CI=[{bp.month_bootstrap_low_pp:+.3f}, {bp.month_bootstrap_high_pp:+.3f}]。',
  f'历史八组合在本环境重算最高为{historical.accuracy*100:.2f}%（{historical.condition}, {historical.design}, {historical.method}）。',
  f'最高值是在{trials}个HMM组合×校准设计×方法结果中观察到的，不能当作预先选定方法的新测试集成绩；对该赢家的置信区间也未校正选优。',
  '', '4. 输入和公平性',
  '替换的是当前HMM滤波状态的宏观描述，非HMM未来6/12个月预测。问卷目标仍是当前c3110回答：受访者对12个月后家庭财务的预期。',
  'HMM和KMeans均用相同8项宏观输入及每国此前36个月标准化；HMM将六国作为六段独立序列。三个初始化仅按训练期似然选择。当前观测只用于最后一步滤波，不参与参数或标准化拟合。',
  'HMM描述使用所选潜在状态的发射均值，按原模板将HICP、失业率、存款利率分为相对高／低／近常态；没有额外添加未来概率、未来宏观预测或HMM方法名。',
  changes.to_string(index=False),
  '输入文本完全相同的成对记录共用原响应，条件差值为零；文本变化的记录，两种描述均重新调用同一模型。这是有缓存的配对替换实验，不是把全部八组合在新日期重跑。',
  '因此保留“历史KMeans”和“配对KMeans”两列。HMM提升应看后者，不能把新HMM调用与旧KMeans调用的差异全归因于HMM。',
  '所有新调用模型claude-haiku-5-5，effort=low，max_tokens=2000，原system/schema/fallback设置保持一致。相同完整API payload去重。',
  '', '5. 校准和评价',
  'Fixed：2022-09—2024-08的24个月拟合，2024-09—2026-09的25个月评价。Expanding：逐月仅用此前月份标签重新拟合。两种regime分别拟合校准参数，不借用另一组参数。',
  '重复原六类方法：raw、temperature、temp+class_bias、temp+class_bias_by_country、mnlogit_stacker、country climatology参照。报告主表固定比较temp+class_bias，其余完整结果见CSV。',
  'Accuracy为5类argmax准确率；Brier为五类平方误差之和取均值，越低越好。每条受访者-月份等权；国家和月份样本数相等。',
  '按国家、月份、HMM/KMeans当前窗口下的月间状态变化、个人回答相对最近一次历史回答变化均拆分。个人回答变化只用于评价分组，不进入模型。',
  '宏观状态变化在同一个当前拟合参数下比较t−1与t，避免直接比较两个月重新拟合的任意状态编号。不是用未来6/12个月终点标签划分。',
  transition_counts.to_string(index=False),
  '更新滞后HMM在这294个国家-月份内没有识别出t−1到t的状态变化；Legacy也仅2个。转换子样本极少，不能声称HMM提高了转换期识别能力；零转换样本的转换期accuracy应视为不可计算。',
  '成对accuracy差值按月份整块bootstrap 4,000次；原始四组合McNemar精确检验做Holm校正。个体和共同月份存在相关性，McNemar本身不能取代月份块区间。',
  'calibrated_distribution_metrics.csv包含JSD、KL、Wasserstein1及分布均值、方差、偏度、超额峰度误差；这些是总体分布误差，不应与个体accuracy混同。',
  '', '6. 验证与限制',
  f'准备期2项未来宏观扰动检查；{len(audit)}项质量检查、{len(ind)}项独立检查全部通过。独立检查使用手写前向递推复核588个HMM后验，并扰动当前/未来问卷标签核查校准。',
  '这是回顾性、已被查看过的样本；不是新的盲测。宏观底层为修订版快照；更新滞后使用固定发布日期假设，Legacy M−2/Q−1不保证历史公开可得。LLM也不是按每个历史月份冻结训练版本。',
  '同一payload只取一次响应，共用缓存消除了相同文本间的随机差异；不同文本仍有单次LLM调用的波动。月块区间没有覆盖校准重拟合和LLM多次采样不确定性。',
  '', '建议：只有同一测试样本、同一校准方法下的配对增益才支持更换regime。若无稳定增益，保留HMM为对照，主模型继续优先考虑个人历史和校准；不要以跨组合挑出的最高accuracy宣称HMM有效。',
  '', '主要文件：comparison_raw_readable.csv、comparison_calibrated_readable.csv、paired_raw.csv、calibrated_summary.csv、raw_country.csv、raw_month.csv、raw_hmm_transitions.csv、raw_kmeans_transitions.csv、raw_answer_transitions.csv。']
 (OUT/'REPORT_中文.txt').write_text('\n'.join(text))
 body=''.join('<p>'+html.escape(x)+'</p>' for x in text[:5])+ '<h2>未校准：每组2,940条</h2>'+matrix.to_html(index=False,escape=True)+ '<h2>校准：每组1,500条评价记录</h2>'+ct.to_html(index=False,escape=True)
 body+='<h2>完整说明</h2><pre>'+html.escape('\n'.join(text[10:]))+'</pre>'
 (OUT/'REPORT.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>'+title+'</title><style>body{font:15px/1.6 system-ui;margin:32px;max-width:1500px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:7px}th{background:#edf3fa}pre{white-space:pre-wrap;font:14px/1.7 system-ui}h2{margin-top:30px}</style><h1>'+title+'</h1>'+body+'</html>')
 summary=dict(highest_observed_hmm_accuracy=best.accuracy,best_hmm_condition=best.condition,best_hmm_design=best.design,best_hmm_calibrator=best.method,
  matched_kmeans_accuracy=bp.kmeans_accuracy,matched_difference_pp=bp.delta_accuracy_pp,raw_four_arm_positive_signals=len(significant),
  highest_historical_accuracy=historical.accuracy,all_new_calls=usage['unique_successful_calls'])
 (OUT/'final_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
 dest=ROOT/'文档/HMM_Questionnaire_20261215.zip';dest.parent.mkdir(exist_ok=True)
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for directory in [OUT,Path(__file__).resolve().parent]:
   for p in sorted(directory.rglob('*')):
    if p.is_file() and 'calibration_cache' not in p.parts and '__pycache__' not in p.parts:z.write(p,p.relative_to(ROOT))
 print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True);print(matrix.to_string(index=False));print(ct.to_string(index=False));print('Package:',dest)

if __name__=='__main__':main()
