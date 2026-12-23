"""Independent checks, figures and a bilingual report for regime follow-up."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,html,json,subprocess,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments import ROOT,OUT,SOURCE,momentum_labels,hmm_momentum_probs,FEATURES,COUNTRIES

NAMES={'direct_logistic':'Direct logistic','boundary_logistic':'Boundary logistic','two_stage':'Two-stage',
       'balanced_two_stage':'Balanced two-stage','ridge_projection':'Ridge projection','hmm':'Gaussian HMM',
       'persistence':'Persistence','training_climatology':'Past class frequency','steady_inflation':'Always steady'}

def main():
    checks=[]
    def check(name,passed,detail=''):
        checks.append(dict(check=name,passed=bool(passed),detail=detail));assert passed,(name,detail)
    # Numerical ties belong to the inclusive steady interval.
    check('momentum_threshold_boundaries_are_inclusive',np.array_equal(momentum_labels([-.50001,-.5,-.5000000000000002,0,.5,.5000000000000002,.50001],.5),[0,1,1,1,1,1,2]))
    # Independent Monte Carlo cross-check of the analytic HMM difference law.
    rng=np.random.default_rng(20261215)
    A=np.array([[.85,.12,.03],[.10,.80,.10],[.04,.16,.80]])
    means=np.zeros((3,8));means[:,0]=[-1,0,1]
    variances=np.array([.2,.3,.4]);cov=np.array([np.eye(8)*v for v in variances])
    m=SimpleNamespace(transmat_=A,means_=means,covars_=cov)
    filtered=np.array([[.2,.3,.5]]);scale=1.7;h=6
    analytic=hmm_momentum_probs(m,filtered,[scale],h,.5)[0]
    joint=(filtered@np.linalg.matrix_power(A,h-3))[0,:,None]*np.linalg.matrix_power(A,3)
    pair=rng.choice(9,size=250000,p=joint.ravel());i,j=pair//3,pair%3
    draws=scale*(means[j,0]-means[i,0]+rng.normal(size=len(i))*np.sqrt(variances[i]+variances[j]))
    empirical=np.bincount(momentum_labels(draws,.5),minlength=3)/len(draws)
    check('HMM_momentum_integration_matches_250k_simulations',np.max(np.abs(analytic-empirical))<.004,f'maximum error {np.max(np.abs(analytic-empirical)):.5f}')
    ledger=pd.read_csv(OUT/'forecast_ledger.csv');scored=ledger[ledger.target_observed].copy()
    keys=['target','method','country','survey_period','horizon_months']
    check('all_forecast_keys_unique',not ledger.duplicated(keys).any())
    check('probabilities_valid_including_added_baselines',np.isfinite(ledger[['p1','p2','p3']]).all().all() and ledger[['p1','p2','p3']].ge(0).all().all() and np.allclose(ledger[['p1','p2','p3']].sum(axis=1),1))
    check('labels_identical_across_methods_for_each_target',scored.groupby(['target','country','survey_period','horizon_months']).actual_state.nunique().eq(1).all())
    check('primary_sample_sizes_match',scored.groupby(['target','horizon_months','method']).size().reset_index(name='n').eval('n == 258 or n == 222').all())
    old=pd.read_csv(ROOT/'results/improvement_20261214/regime/predictions.csv')
    a=scored[scored.target.eq('rolling_macro')&scored.method.eq('hmm')]
    j=a.merge(old[old.model.eq('hmm_gaussian')],on=['country','survey_period','horizon_months'],suffixes=('_new','_old'))
    check('existing_HMM_probabilities_reproduced',len(j)==480 and np.allclose(j[['p1_new','p2_new','p3_new']],j[['p1_old','p2_old','p3_old']],atol=1e-7))
    for name in ['model_checks.csv','evaluation_checks.csv','prior_reconstruction_checks.csv']:
        f=pd.read_csv(OUT/name);check(name+'_all_passed',f.passed.all(),str(len(f))+' underlying checks')
    selected=pd.read_csv(OUT/'selected_probability_models_later_period.csv');development=pd.read_csv(OUT/'development_metrics.csv')
    for r in selected.itertuples():
        best=development[development.target.eq(r.target)&development.horizon_months.eq(r.horizon_months)].multiclass_brier.min()
        check(r.target+str(r.horizon_months)+'_selected_on_development_Brier',np.isclose(r.development_brier,best))
    # Reference-period gap audit: t vs t-3 information sets need not be exactly 3 reference months apart.
    ctx=pd.read_csv(SOURCE);ctx=ctx[ctx.alignment.eq('indicator_fixed_days')].sort_values(['country','survey_period'])
    prior_ref=ctx.groupby('country').hicp_reference_period.shift(3)
    rows=[]
    for k,row in ctx.iterrows():
        if pd.notna(prior_ref.loc[k]) and pd.notna(row.hicp_reference_period):
            now=pd.Period(row.hicp_reference_period,'M');before=pd.Period(prior_ref.loc[k],'M')
            rows.append(dict(country=row.country,survey_period=row.survey_period,current_reference=str(now),prior_context_reference=str(before),reference_gap_months=(now-before).n))
    gaps=pd.DataFrame(rows);gaps.to_csv(OUT/'momentum_reference_period_gaps.csv',index=False)
    # Independent destination-coverage diagnosis on the original target only.
    coverage=scored[scored.target.eq('rolling_macro')&scored.method.eq('direct_logistic')].copy()
    coverage['actual_change']=coverage.actual_state.ne(coverage.current_state)
    coverage.groupby('horizon_months').agg(n=('country','size'),changes=('actual_change','sum'),
        unseen_targets=('target_class_absent','sum')).to_csv(OUT/'supervised_target_coverage.csv')
    pd.DataFrame(checks).to_csv(OUT/'independent_checks.csv',index=False)
    make_report(checks,gaps)
    print('Independent checks passed:',len(checks),flush=True)

def make_report(checks,gaps):
    overall=pd.read_csv(OUT/'all_observed_metrics.csv');later=pd.read_csv(OUT/'later_period_metrics.csv')
    chosen=pd.read_csv(OUT/'selected_probability_models_later_period.csv');gates=pd.read_csv(OUT/'selected_change_gates_later_period.csv')
    diag=json.loads((OUT/'diagnostic_summary.json').read_text())
    drift=pd.read_csv(OUT/'future_definition_sensitivity.csv')
    def row(target,h,method,table=overall):
        return table[table.target.eq(target)&table.horizon_months.eq(h)&table.method.eq(method)].iloc[0]
    def pct(v):return '—' if pd.isna(v) else f'{100*v:.2f}%'
    def result_table(target,methods,table=overall):
        lines=['期限 | 方法 | n | Accuracy | Brier↓ | 变化检出率 | 稳定期误报率 | 变化后的状态正确率']
        for h in [6,12]:
            for method in methods:
                r=row(target,h,method,table)
                lines.append(f'{h}月 | {NAMES[method]} | {int(r.n)} | {pct(r.accuracy)} | {r.multiclass_brier:.4f} | {pct(r.change_recall)} | {pct(r.stable_false_alarm_rate)} | {pct(r.exact_destination_accuracy)}')
        return '\n'.join(lines)
    # Static research figures: same-target results, clearly separate detection from direction.
    methods=['direct_logistic','hmm','two_stage','balanced_two_stage','ridge_projection']
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for h,ax in zip([6,12],axes):
        a=np.array([row('rolling_macro',h,m).change_recall for m in methods])*100
        b=np.array([row('rolling_macro',h,m).exact_destination_accuracy for m in methods])*100
        x=np.arange(len(methods));ax.bar(x-.18,a,.36,label='Change detected',color='#176b83');ax.bar(x+.18,b,.36,label='Correct destination',color='#b95f3b')
        ax.set_xticks(x,[NAMES[m].replace(' ','\n',1) for m in methods]);ax.set_ylim(0,105);ax.set_ylabel('% of actual changes')
        ax.set_title(f'{h}-month original profile: n={int(row("rolling_macro",h,"persistence").n_changes)} changes');ax.legend(fontsize=8)
    fig.savefig(OUT/'change_detection_vs_destination.png',dpi=170);plt.close(fig)
    features=diag['mean_feature_separation'];names=list(features)
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    axes[0].barh(names,[100*features[k] for k in names],color='#176b83');axes[0].set_xlabel('Mean share of squared centroid separation (%)')
    axes[0].set_title('Descriptive cluster geometry; not causal importance')
    centers=pd.read_csv(OUT/'centroid_profiles.csv');c=centers[centers.country.eq('BE')&centers.survey_period.eq('2024-06')].sort_values('state')
    z=c[[f'centroid_z_{f}' for f in FEATURES]].to_numpy();im=axes[1].imshow(z,cmap='RdBu_r',vmin=-2,vmax=2,aspect='auto')
    axes[1].set_yticks(range(3),['Local 1','Local 2','Local 3']);axes[1].set_xticks(range(8),FEATURES,rotation=50,ha='right')
    axes[1].set_title('June 2024 frozen standardized centroids');fig.colorbar(im,ax=axes[1],label='Country-relative z score')
    fig.savefig(OUT/'state_interpretation.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    ms=['direct_logistic','hmm','persistence','steady_inflation','training_climatology']
    for h,ax in zip([6,12],axes):
        a=np.array([row('inflation_momentum_050',h,m,later).accuracy for m in ms])*100
        ax.bar(range(5),a,color=['#176b83','#60a2ae','#a5b5bd','#b95f3b','#b7a672'])
        ax.set_xticks(range(5),[NAMES[m].replace(' ','\n',1) for m in ms]);ax.set_ylim(0,100);ax.set_ylabel('Accuracy (%)')
        ax.set_title(f'{h}-month inflation momentum: later origins only')
        for i,v in enumerate(a):ax.text(i,v+1,f'{v:.1f}',ha='center',fontsize=9)
    fig.savefig(OUT/'inflation_stronger_baselines.png',dpi=170);plt.close(fig)
    # A frozen-origin, six-country state history; colors are local to this single fit.
    run=pd.read_csv(OUT/'frozen_window_runs.csv');run=run[run.survey_period.eq('2024-06')]
    labels=np.zeros((6,36))
    for i,country in enumerate(COUNTRIES):
        for r in run[run.country.eq(country)].itertuples():
            start=(pd.Period(r.first,'M')-pd.Period('2021-06','M')).n
            labels[i,start:start+r.run_months]=r.state
    fig,ax=plt.subplots(figsize=(10,3.2),layout='constrained');im=ax.imshow(labels,cmap=plt.get_cmap('viridis',3),vmin=.5,vmax=3.5,aspect='auto')
    ax.set_yticks(range(6),COUNTRIES);ax.set_xticks(range(0,36,6),[str(pd.Period('2021-06','M')+i) for i in range(0,36,6)])
    ax.set_title('Training history under the June 2024 frozen fit; IDs are origin-local')
    fig.colorbar(im,ax=ax,ticks=[1,2,3],label='Local state ID')
    fig.savefig(OUT/'frozen_state_runs.png',dpi=170);plt.close(fig)
    ds=drift.groupby('horizon_months').future_label_changes_with_basis.mean()
    gdp_income=features['nominal_gdp']+features['household_income']
    orig12=row('rolling_macro',12,'direct_logistic');balanced12=row('rolling_macro',12,'balanced_two_stage')
    lines=[]
    for r in chosen.itertuples():
        lines.append(f'{r.target}，{r.horizon_months}月：开发期按Brier选中 {NAMES[r.method]}；后段n={r.n}、变化={r.n_changes}，accuracy={pct(r.accuracy)}，persistence={pct(r.persistence_accuracy)}，Brier={r.multiclass_brier:.4f}。')
    alternative='\n'.join(f'{h}月：direct logistic后段accuracy={pct(row("inflation_momentum_050",h,"direct_logistic",later).accuracy)}，始终平稳={pct(row("inflation_momentum_050",h,"steady_inflation",later).accuracy)}；Brier分别{row("inflation_momentum_050",h,"direct_logistic",later).multiclass_brier:.4f}和{row("inflation_momentum_050",h,"steady_inflation",later).multiclass_brier:.4f}。' for h in [6,12])
    text=f'''Regime 后续诊断与改进报告
2026-12-15

结论先行
已按顺序完成转换评价、状态解释、目标重定义诊断和固定目标模型比较。本轮没有找到可稳定替换现有方案的转换预测模型。
现有K-means更适合作“近期宏观信息profile”，不应直接叫复苏/衰退等经济周期。Logistic可保留为直接分类baseline，HMM及二阶段模型没有显示可靠的转换方向优势。
在原状态定义下，部分新方法的概率Brier有所改善，但不能据此说学会预测转折。新定义的通胀趋势目标更明确；超过persistence也未必超过更强的“始终平稳”基准。
已有问卷概率calibration的改善属于另一个任务，不能归因于本次regime改进。本轮未调用LLM、未新增下游LLM实验、未覆盖旧结果。

一、先纠正指标含义：是否变化 与 变化到哪里
真实变化：实际未来状态不等于当前状态。变化预警：预测未来状态不等于当前状态。
变化检出率=正确标出变化的样本数/实际变化数；稳定期误报率=稳定样本被预测变化的数量/实际稳定数。
“变化后的状态正确率”=实际发生变化且预测新状态正确的数量/实际变化数。它比只判断是否变化严格。
原12月logistic标出了{int(orig12.true_positive_changes)}/{int(orig12.n_changes)}次变化，检出率{pct(orig12.change_recall)}，但新状态全部错误。
具体为12条实际3→1、模型预测3→2；另外23条实际3→1却预测维持3，剩余2条变化也漏报。因此此前“没有捕捉到任何变化”的说法过强，准确表述应为“没有正确预测变化后的状态”。
原HMM在这些变化样本上确实没有发出变化预警。12月原logistic有27/222个真实未来类别未出现在该轮成熟监督目标中，其对应直接分类概率为0；无监督聚类里有这个簇，并不保证监督训练里包含这个未来标签。

二、现有状态究竟在表达什么
各国此前36个月估计均值/标准差，再将六国216条标准化宏观记录合并做3类K-means；每次前移1个月，相邻聚类窗口重叠35个月。三个月是变化特征的间隔。
三个编号是每次拟合内的本地ID。未来真值始终用预测起点冻结的标准化和中心定义；不拿未来重拟合的ID直接作真值。
GDP和家庭收入合计占中心平方分离度约{pct(gdp_income)}。这个几何量是各特征对中心间平方距离的份额，不是预测重要性或因果效应；它不支持“几乎全部由GDP和收入主导”的说法。
按簇分组可解释约{pct(diag['mean_time_eta_squared'])}的窗口内“月份位置”方差，说明状态与历史时间阶段密切相关。不能反过来说时间因果解释了80.9%的经济状态。
在同一冻结窗口中，连续状态段的中位长度为{diag['median_frozen_window_run_months']:.0f}个月；这些段被36月窗口截断，而且不同窗口高度重叠，不是独立完整的经济周期持续时间。
对同一当月宏观输入，比较相邻两次拟合并按中心匹配ID，只有{diag['n_same_input_refit_label_changes']}/{diag['n_refit_comparisons']}次归类变化。长期口径敏感性更大：未来输入改用未来重新拟合并匹配后的规则，6/12月约{pct(ds.loc[6])}/{pct(ds.loc[12])}归类不同。
后一项只说明标签定义有影响；匹配方式有假设，且未来模型在当时不可用，不能当作另一个可部署目标来宣称accuracy提升。

三、保留原目标，比较真正的改进候选
所有候选在同一原始标签、相同国家/起点/期限上评分。先前logistic结果逐条重现，HMM概率也与已有计算一致。
Direct logistic：8个标准化水平、8个三月变化、6个国家dummy，共22维。
Boundary logistic：再加入当前状态one-hot及边界距离，并仅在成熟训练样本上拟合额外标准化。
Two-stage：先预测是否变化，再对变化样本预测去向；条件目的地采用小幅历史转移平滑，允许缺失类有非零概率。
Balanced two-stage：二元阶段加入类别平衡权重。这会改变隐含类别权重，输出不能未经检验就称为校准概率。
Ridge projection：预测未来宏观向量，再投影到原聚类区域；用过去训练残差形成简化经验概率。残差来自拟合内，因此是研究性近似，不是正式校准分布。
HMM：3状态对角高斯，六国分别作为六段序列，过去36月拟合；3种子按训练似然选择；当前仅过滤到起点，用转移矩阵预测，并将未来高斯混合映射到原K-means区域。

全可观察回测（6月258条/43起点，12月222条/37起点；不是受访者数量）：
{result_table('rolling_macro',['persistence','direct_logistic','hmm','two_stage','balanced_two_stage','ridge_projection'])}

二阶段的教训：12月balanced版本检出率可到{pct(balanced12.change_recall)}，但稳定期误报率升至{pct(balanced12.stable_false_alarm_rate)}，变化后的状态正确率仍为0。检出更多变化并没有解决“变到哪里”。
12月Ridge概率Brier较低，是有限的概率评分改善；其变化方向仍不正确，不能作为已解决转折预测的证据。

四、定义更明确的替代目标，检验经济可解释性
保留原宏观profile作主比较；另定义“通胀趋势”，不是把它冒充同一个宏观周期：
Δπ(t)=当期信息集的HICP同比通胀率−三个名义调查月前信息集的HICP同比通胀率，单位为百分点。
状态1：Δπ<-0.5，降温；状态2：-0.5≤Δπ≤0.5，平稳；状态3：Δπ>0.5，再加速。
0.5pp是在新候选拟合前按解释性选定的研究阈值；另报告0.25和1.0pp敏感性，不按最高测试accuracy挑选阈值。精确阈值并列按1e-10数值容差处理，避免浮点误分。
因为wave截止和固定lag规则，两个信息集引用的参考月间隔不总是严格3个月；完整分布见momentum_reference_period_gaps.csv。因此它是信息集更新的通胀趋势，并非价格指数的三个月环比增速。
对应HMM比较按未来t+h和t+h−3两个潜状态的联合分布，解析积分HICP变化；未将任意HMM编号当成上述经济状态。
更强基准包括成熟训练标签的类别频率，以及始终预测通胀平稳。补充这两个基准是在看到首轮结果后进行，属于明确披露的探索性追加，不伪称预注册。

通胀趋势全期结果：
{result_table('inflation_momentum_050',['direct_logistic','hmm','persistence','steady_inflation','training_climatology'])}

后段同样本比较：
{alternative}
这说明“换定义后超过persistence”不等于模型已经有效。新任务也不能与旧簇任务的89%直接排名。

五、只用开发期选择方法，再看后段
选择截点为首个后段wave的实际开放日2024-09-05；开发标签的目标cutoff必须严格早于此日，最晚为2024-08-01。按开发Brier选方法，选择后固定方法类型，每月仍按原规则仅用已成熟目标重新训练。
后段起点从2024-09开始；6月能评分至2026-03，共114条/19个月，原宏观目标仅3次变化；12月至2025-09，共78条/13个月，原宏观目标仅2次变化。
训练/标准化/概率拟合始终只用当时窗口内历史记录；未成熟目标不参与训练。所有历史数据此前已查看，这不是新的未触碰盲测。
{chr(10).join(lines)}
新通胀目标在开发期按Brier选出的HMM，并未在后段保持优势；这比直接从后段挑最高分模型更能暴露不稳定性。
另外在开发期以变化F1最大且稳定期误报≤10%选预警阈值；后段另表报告实际误报。原宏观6月阈值只找到1/3次变化并产生3次误报；12月没有找到2次变化中的任何一次。通胀6月预警的后段误报超过开发预算；通胀12月阈值不发预警，不能称为有效变化识别。
样本短、六国共享冲击、预测窗口重叠，因此未把每行当作独立样本宣称显著改进。原宏观后段仅3/2个事件，尤其不能凭一个事件判断模型胜负。

六、建议在最终报告如何处理
1. 保留K-means为描述性宏观profile，并明确“本地状态编号、修订快照、固定lag”。
2. 保留direct logistic与persistence为主要预测对照；HMM、两阶段、Ridge作为透明的改进实验，不替换为“已验证更优”的主模型。
3. 单列是否变化、稳定误报与去向正确率，纠正此前转换期0%的解释。报告训练目标类覆盖。
4. 通胀趋势作为更清楚的替代预测任务/敏感性分析，配齐始终平稳和历史频率基准；不与原任务跨标签比较accuracy。
5. 目前不把新HMM或两阶段信号直接提供给LLM并声称问卷预测改善。需要新的同样本下游对照才能回答这一问题。
6. 本轮停止在旧结果上继续挑模型来追求高accuracy。若继续，先冻结经济目标与损失，再增加独立转换事件和历史vintage支持；当前最终报告重点仍可放在已独立复核的问卷概率校准结果。

验证与复现
主要两个目标的所有模型通过“改动起点之后的宏观输入，当前预测不变”的干预核查；原logistic标签和预测、旧HMM概率复现；98组历史类别计数独立核对通过。
额外独立核查{len(checks)}项，包括解析HMM趋势概率与25万次模拟交叉核对、阈值边界、样本键、标签一致性、开发期选择规则。详见各checks表。
宏观输入仍为后期修订快照，实际历史数值版本与公布时间未认证；通过代码时间切分检查不等于证明严格实时可用。
脚本与输入hash随包保存；无LLM API调用，没有改动原有预测或GitHub代码。
'''
    (OUT/'REPORT_中文.txt').write_text(text)
    sections=[('原宏观状态：全期比较',overall[overall.target.eq('rolling_macro')]),
              ('通胀趋势：后段评价',later[later.target.eq('inflation_momentum_050')]),
              ('开发期选择后的后段表现',chosen),('变化预警阈值：后段表现',gates)]
    cols=['horizon_months','method','n','n_changes','accuracy','multiclass_brier','change_recall','stable_false_alarm_rate','exact_destination_accuracy']
    tables=''.join('<h2>'+html.escape(title)+'</h2><div class="table">'+frame[cols].to_html(index=False,float_format=lambda v:f'{v:.4f}')+'</div>' for title,frame in sections)
    headline='''<h1>Regime 后续诊断与改进报告</h1><p class="subtitle">2026-12-15 · 国家×预测起点回测 · 探索性时间验证</p>
<div class="takeaway"><strong>结论：</strong>本次没有找到稳定改善状态转换预测的替换方案。部分概率评分改善可以报告；高总体 accuracy 不能代替转换能力。</div>
<div class="flow"><div>过去36个月宏观信息<br>标准化＋K-means</div><span>→</span><div>当前信息＋已成熟训练目标<br>Logistic／两阶段／Ridge／HMM</div><span>→</span><div>未来状态概率<br>与 persistence 和更强基准比较</div></div>
<p>先问是否变化，再问变到哪里；旧宏观簇与新通胀趋势是不同目标。</p>'''
    images=''.join('<img src="'+name+'" alt="'+alt+'">' for name,alt in [
        ('change_detection_vs_destination.png','变化检出与去向正确率'),('state_interpretation.png','中心几何与经济解释'),
        ('frozen_state_runs.png','同一冻结模型下的状态段'),('inflation_stronger_baselines.png','通胀趋势与更强基准')])
    links='''<h2>关键明细</h2><p><a href="all_observed_metrics.csv">全期完整指标</a> · <a href="later_period_metrics.csv">后段指标</a> · <a href="current_actual_predicted_confusion.csv">变化去向明细</a> · <a href="training_audit.csv">训练边界</a> · <a href="threshold_sensitivity.csv">阈值敏感性</a> · <a href="protocol_locked.json">初始方案</a></p>'''
    css='''body{font:16px/1.7 system-ui,-apple-system,sans-serif;color:#19313b;max-width:1180px;margin:40px auto;padding:0 24px}h1{font-size:30px}h2{margin-top:32px}.subtitle{color:#567}.takeaway{padding:18px 22px;background:#eaf3f5;border-left:5px solid #176b83}.flow{display:flex;align-items:center;gap:12px;margin:24px 0}.flow div{flex:1;padding:14px;background:#f1f4f5;text-align:center;border-radius:6px}img{width:100%;margin:22px 0}.table{overflow-x:auto}table{border-collapse:collapse;font-size:12px;white-space:nowrap}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:right}pre{white-space:pre-wrap;font:15px/1.8 system-ui}a{color:#176b83}@media print{body{margin:0;max-width:none}.flow{break-inside:avoid}img{break-inside:avoid}h2{break-after:avoid}}'''
    (OUT/'REPORT.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Regime follow-up — 2026-12-15</title><style>'+css+'</style>'+headline+images+tables+links+'<h2>完整方法、解释和局限</h2><pre>'+html.escape(text)+'</pre></html>')
    english=f'''Regime follow-up — 15 December 2026

We separated change detection from destination accuracy. The original 12-month logistic model flagged 12 of 37 actual changes, but predicted none of their destinations correctly. The HMM flagged none. Therefore “0% transition accuracy” should not be described as “no changes detected” for logistic regression.

The existing K-means states are origin-local macro-information profiles, not established business-cycle phases. GDP and household income account for {100*gdp_income:.1f}% of squared centroid separation, not almost all of it. State assignments strongly separate historical eras. Forecast labels remain on the origin-frozen basis.

We compared direct and boundary-augmented logistic models, two-stage change/destination classifiers, balanced two-stage models, a ridge projection and a Gaussian HMM. Increasing change recall introduced false alarms and did not solve destination errors. No stable replacement was identified.

An explicitly defined inflation-momentum target improves interpretability, but it is a different task. Forecasts must also beat an always-steady baseline and past class frequencies. Development-selected HMM performance did not transfer reliably to later origins; selecting the best model on those later outcomes would be misleading.

All comparisons are retrospective: revised snapshots, assumed lags, previously examined outcomes, overlapping horizons and few later macro-regime changes. No new LLM calls or downstream performance claims were made. Keep the original regime as a descriptive baseline and report the negative comparison evidence transparently.
'''
    (OUT/'SUMMARY_EN.txt').write_text(english)
    inputs=[SOURCE,ROOT/'results/predictive_regime_20261201/state_centroids.csv',ROOT/'results/predictive_regime_20261201/forecast_ledger.csv',ROOT/'results/improvement_20261214/regime/predictions.csv']
    (OUT/'source_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},indent=2))

if __name__=='__main__':main()
