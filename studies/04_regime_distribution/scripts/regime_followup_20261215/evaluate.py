import os
"""Separate change detection, destination accuracy and probability quality."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve()
OUT=ROOT/'results/regime_followup_20261215'

def metrics(g,prediction='predicted_state'):
    actual=g.actual_state.to_numpy(int);current=g.current_state.to_numpy(int);pred=g[prediction].to_numpy(int)
    p=g[['p1','p2','p3']].to_numpy(float);score=g.change_probability.to_numpy(float)
    event=actual!=current;alarm=pred!=current
    tp=int((event&alarm).sum());fp=int((~event&alarm).sum());fn=int((event&~alarm).sum());tn=int((~event&~alarm).sum())
    correct=int((event&(pred==actual)).sum());n=len(g)
    return dict(n=n,origin_months=g.survey_period.nunique(),n_changes=int(event.sum()),n_stable=int((~event).sum()),
        accuracy=float((pred==actual).mean()),persistence_accuracy=float((~event).mean()),
        multiclass_brier=float(((p-np.eye(3)[actual-1])**2).sum(1).mean()),persistence_multiclass_brier=float(2*event.mean()),
        change_probability_brier=float(((score-event)**2).mean()),
        true_positive_changes=tp,false_positive_changes=fp,false_negative_changes=fn,true_negative_stable=tn,
        change_precision=tp/(tp+fp) if tp+fp else 0.,change_recall=tp/(tp+fn) if tp+fn else np.nan,
        change_F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        stable_false_alarm_rate=fp/(fp+tn) if fp+tn else np.nan,
        change_balanced_accuracy=.5*(tp/(tp+fn)+tn/(fp+tn)) if tp+fn and fp+tn else np.nan,
        change_average_precision=float(average_precision_score(event,score)) if event.any() else np.nan,
        change_ROC_AUC=float(roc_auc_score(event,score)) if len(np.unique(event))==2 else np.nan,
        exact_destination_correct=correct,exact_destination_accuracy=correct/int(event.sum()) if event.any() else np.nan,
        destination_accuracy_given_detected_change=correct/tp if tp else np.nan,
        first_origin=g.survey_period.min(),last_origin=g.survey_period.max())

def grouped(d,keys,path,prediction='predicted_state'):
    rows=[]
    for key,g in d.groupby(keys):
        if not isinstance(key,tuple):key=(key,)
        rows.append(dict(zip(keys,key),**metrics(g,prediction)))
    result=pd.DataFrame(rows);result.to_csv(OUT/path,index=False);return result

def gated(g,threshold):
    out=g.copy();p=out[['p1','p2','p3']].to_numpy().copy();current=out.current_state.to_numpy(int)
    p[np.arange(len(p)),current-1]=-1
    destination=p.argmax(1)+1
    out['gate_prediction']=np.where(out.change_probability.to_numpy()>=threshold,destination,current)
    return out

def main():
    d=pd.read_csv(OUT/'forecast_ledger.csv');d=d[d.target_observed].copy()
    d['is_change']=d.current_state.ne(d.actual_state)
    d.to_csv(OUT/'scored_predictions.csv',index=False)
    overall=grouped(d,['target','horizon_months','method'],'all_observed_metrics.csv')
    grouped(d,['target','horizon_months','method','country'],'by_country.csv')
    grouped(d,['target','horizon_months','method','survey_period'],'by_origin_month.csv')
    confusion=[]
    for (target,h,method),g in d.groupby(['target','horizon_months','method']):
        for (c,a,p),gg in g.groupby(['current_state','actual_state','predicted_state']):
            confusion.append(dict(target=target,horizon_months=h,method=method,current_state=c,actual_state=int(a),predicted_state=p,n=len(gg)))
    pd.DataFrame(confusion).to_csv(OUT/'current_actual_predicted_confusion.csv',index=False)
    # Selection uses actual wave-opening time, never nominal month-start if later.
    cutoff=json.loads((OUT/'protocol_amendment_cutoff.json').read_text())['actual_selection_cutoff']
    dev=d[d.target_cutoff_date.lt(cutoff)&d.survey_cutoff_date.lt(cutoff)]
    test=d[d.survey_period.ge('2024-09')]
    primary=['rolling_macro','inflation_momentum_050']
    dev=dev[dev.target.isin(primary)];test=test[test.target.isin(primary)]
    devmetrics=grouped(dev,['target','horizon_months','method'],'development_metrics.csv')
    testmetrics=grouped(test,['target','horizon_months','method'],'later_period_metrics.csv')
    selections=[];selected_rows=[];gate_candidates=[];gate_results=[];selected_gate_rows=[]
    for (target,h),g in dev.groupby(['target','horizon_months']):
        scores=devmetrics[devmetrics.target.eq(target)&devmetrics.horizon_months.eq(h)]
        winner=scores.sort_values(['multiclass_brier','method']).iloc[0]
        chosen=test[test.target.eq(target)&test.horizon_months.eq(h)&test.method.eq(winner.method)]
        record=dict(target=target,horizon_months=h,method=winner.method,selection_cutoff=cutoff,
            latest_development_target_cutoff=g.target_cutoff_date.max(),development_n=int(winner.n),
            development_changes=int(winner.n_changes),development_brier=float(winner.multiclass_brier),**metrics(chosen))
        selections.append(record);selected_rows.append(chosen)
        candidates=[]
        n_events=int(g[g.method.eq('persistence')].is_change.sum())
        if n_events>=5:
            for method,gg in g.groupby('method'):
                if method=='persistence':continue
                for threshold in np.arange(.1,1.,.1):
                    score=metrics(gated(gg,threshold),'gate_prediction')
                    candidate=dict(target=target,horizon_months=h,method=method,threshold=float(threshold),**score)
                    gate_candidates.append(candidate)
                    if score['stable_false_alarm_rate']<=.10+1e-12:candidates.append(candidate)
        if candidates:
            win=sorted(candidates,key=lambda r:(r['change_F1'],r['change_precision'],-r['false_positive_changes'],r['threshold']),reverse=True)[0]
            chosen=test[test.target.eq(target)&test.horizon_months.eq(h)&test.method.eq(win['method'])]
            chosen=gated(chosen,win['threshold'])
            gate_results.append(dict(target=target,horizon_months=h,method=win['method'],threshold=win['threshold'],
                development_change_F1=win['change_F1'],development_false_alarm_rate=win['stable_false_alarm_rate'],
                selection_cutoff=cutoff,**metrics(chosen,'gate_prediction')))
            selected_gate_rows.append(chosen)
    pd.DataFrame(selections).to_csv(OUT/'selected_probability_models_later_period.csv',index=False)
    pd.concat(selected_rows).to_csv(OUT/'selected_probability_model_rows.csv',index=False)
    pd.DataFrame(gate_candidates).to_csv(OUT/'development_gate_candidates.csv',index=False)
    pd.DataFrame(gate_results).to_csv(OUT/'selected_change_gates_later_period.csv',index=False)
    if selected_gate_rows:pd.concat(selected_gate_rows).to_csv(OUT/'selected_gate_rows.csv',index=False)
    sensitivity=overall[overall.target.str.startswith('inflation_momentum')&overall.method.isin(['direct_logistic','persistence'])]
    sensitivity.to_csv(OUT/'threshold_sensitivity.csv',index=False)
    # Probability reliability without fitting or choosing bins on outcomes.
    bins=[]
    for (target,h,method),g in d[d.target.isin(primary)].groupby(['target','horizon_months','method']):
        idx=np.minimum((g.change_probability.to_numpy()*5).astype(int),4)
        for k in range(5):
            gg=g[idx==k]
            if len(gg):bins.append(dict(target=target,horizon_months=h,method=method,bin_left=.2*k,bin_right=.2*(k+1),
                n=len(gg),mean_predicted_change=gg.change_probability.mean(),observed_change_rate=gg.is_change.mean()))
    pd.DataFrame(bins).to_csv(OUT/'change_probability_reliability.csv',index=False)
    audit=pd.read_csv(OUT/'training_audit.csv')
    checks=[dict(check='development_targets_before_first_later_origin',passed=bool(dev.target_cutoff_date.lt(cutoff).all())),
        dict(check='primary_methods_identical_scored_keys',passed=bool(d[d.target.isin(primary)].groupby(['target','horizon_months','method']).size().groupby(level=[0,1]).nunique().eq(1).all())),
        dict(check='training_targets_mature',passed=bool(audit.latest_training_target_cutoff.lt(audit.forecast_cutoff).all())),
        dict(check='original_12m_change_detection_is_not_destination_accuracy',passed=bool(
            overall.query("target=='rolling_macro' and horizon_months==12 and method=='direct_logistic'").iloc[0].true_positive_changes==12
            and overall.query("target=='rolling_macro' and horizon_months==12 and method=='direct_logistic'").iloc[0].exact_destination_correct==0))]
    pd.DataFrame(checks).to_csv(OUT/'evaluation_checks.csv',index=False);assert all(c['passed'] for c in checks)
    print('ALL OBSERVED\n',overall[overall.target.isin(primary)][['target','horizon_months','method','n','n_changes','accuracy','multiclass_brier','change_recall','stable_false_alarm_rate','exact_destination_accuracy']].to_string(index=False))
    print('SELECTED PROBABILITY MODELS\n',pd.DataFrame(selections).to_string(index=False))
    print('SELECTED CHANGE GATES\n',pd.DataFrame(gate_results).to_string(index=False))

if __name__=='__main__':main()
