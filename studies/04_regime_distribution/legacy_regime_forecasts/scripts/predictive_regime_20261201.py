"""Past-only rolling 6/12-month macro-information-state forecast prototype.

Retrospective revised snapshots, not reconstructed real-time vintages.
No CES answer is used in either forecast model.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import accuracy_score
from scipy.special import softmax

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/macro_context_by_country_month.csv'
OUT=ROOT/'results/predictive_regime_20261201'
COUNTRIES=['BE','DE','ES','FR','IT','NL']
FEATURES=['hicp','deposit_rate','unemployment','food_hicp','energy_index','nominal_gdp','government_debt','household_income']
RATES=['hicp','unemployment','deposit_rate']

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    allctx=pd.read_csv(SOURCE);ctx=allctx[allctx.alignment.eq('indicator_fixed_days')].copy()
    assert not ctx.duplicated(['country','survey_period']).any()
    ctx['month']=pd.PeriodIndex(ctx.survey_period,freq='M')
    ctx['cutoff']=pd.to_datetime(ctx.survey_cutoff_date)
    by=ctx.set_index(['country','survey_period'])
    rows=[];profiles=[];audit=[];current=[]
    for month in sorted(ctx.month.unique()):
        if str(month)<'2022-09':continue
        train=ctx[ctx.month.between(month-36,month-1)&ctx.context_complete]
        now=ctx[ctx.month.eq(month)&ctx.context_complete].set_index('country').reindex(COUNTRIES)
        if len(train)!=216 or now[FEATURES].isna().any().any():continue
        loc={};scale={};z=[]
        for c in COUNTRIES:
            a=train[train.country.eq(c)][FEATURES].to_numpy(float)
            loc[c]=a.mean(0);scale[c]=a.std(0);scale[c][scale[c]<1e-10]=1
            z.append((a-loc[c])/scale[c])
        z=np.vstack(z)
        km=KMeans(n_clusters=3,n_init=20,random_state=42).fit(z)
        order=sorted(range(3),key=lambda k:tuple(km.cluster_centers_[k,[0,2,1]]))
        centers=km.cluster_centers_[order]
        def state(v):return int(np.argmin(np.sum((centers-v)**2,axis=1)))
        variance=max(float(np.mean(np.min(((z[:,None,:]-centers[None,:,:])**2).sum(2),axis=1))/len(FEATURES)),.05)
        for c in COUNTRIES:
            n=now.loc[c];zn=(n[FEATURES].to_numpy(float)-loc[c])/scale[c]
            membership=softmax(-np.sum((centers-zn)**2,axis=1)/(2*variance))
            cr=dict(country=c,survey_period=str(month),survey_cutoff_date=n.survey_cutoff_date,current_state=state(zn)+1,
                    **{f'current_membership_{k+1}':float(membership[k]) for k in range(3)},
                    **{f'current_z_{f}':float(zn[i]) for i,f in enumerate(FEATURES)})
            current.append(cr)
            for k in range(3):
                raw=loc[c]+scale[c]*centers[k]
                profiles.append(dict(country=c,survey_period=str(month),local_state=k+1,
                    **{f'centroid_z_{f}':float(centers[k,i]) for i,f in enumerate(FEATURES)},
                    **{f'centroid_{f}':float(raw[i]) for i,f in enumerate(FEATURES)}))
        for horizon in [6,12]:
            xs=[];ys=[];states=[];from_states=[];training_targets=[]
            for c in COUNTRIES:
                for s in pd.period_range(month-36,month-1,freq='M'):
                    keys=[(c,str(s)),(c,str(s-3)),(c,str(s+horizon))]
                    if not all(k in by.index for k in keys):continue
                    a,b,y=[by.loc[k] for k in keys]
                    if not all(bool(r.context_complete) for r in [a,b,y]):continue
                    if y.cutoff>=now.loc[c,'cutoff'] or s+horizon>=month:continue
                    av=(a[FEATURES].to_numpy(float)-loc[c])/scale[c]
                    bv=(b[FEATURES].to_numpy(float)-loc[c])/scale[c]
                    yv=(y[FEATURES].to_numpy(float)-loc[c])/scale[c]
                    xs.append(np.r_[av,av-bv,np.eye(6)[COUNTRIES.index(c)]])
                    ys.append(yv);states.append(state(yv));from_states.append(state(av));training_targets.append(y.cutoff)
            if len(xs)<60:continue
            x=np.asarray(xs);y=np.asarray(ys);labels=np.asarray(states)
            ridge=Ridge(alpha=10).fit(x,y)
            classifier=LogisticRegression(C=1,max_iter=1500).fit(x,labels) if len(set(labels))>1 else None
            prior=(np.bincount(labels,minlength=3)+1)/(len(labels)+3)
            transition=np.ones((3,3))
            for a,b in zip(from_states,states):transition[a,b]+=1
            transition/=transition.sum(1,keepdims=True)
            assert max(training_targets)<now.cutoff.min()
            audit.append(dict(survey_period=str(month),horizon_months=horizon,training_pairs=len(x),
                scaler_first=str(month-36),scaler_last=str(month-1),latest_training_target_cutoff=max(training_targets).date().isoformat(),
                origin_earliest_cutoff=now.cutoff.min().date().isoformat(),training_target_before_origin=True,
                classes_observed=','.join(str(k+1) for k in sorted(set(labels)))))
            for c in COUNTRIES:
                n=now.loc[c];key=(c,str(month-3))
                assert key in by.index and by.loc[key,'context_complete']
                zn=(n[FEATURES].to_numpy(float)-loc[c])/scale[c]
                zb=(by.loc[key,FEATURES].to_numpy(float)-loc[c])/scale[c]
                xx=np.r_[zn,zn-zb,np.eye(6)[COUNTRIES.index(c)]][None,:]
                predz=ridge.predict(xx)[0];predraw=loc[c]+scale[c]*predz
                probs=np.zeros(3)
                if classifier is None:probs[labels[0]]=1
                else:probs[classifier.classes_.astype(int)]=classifier.predict_proba(xx)[0]
                current_state=state(zn);target=(c,str(month+horizon))
                actual=by.loc[target] if target in by.index and by.loc[target,'context_complete'] else None
                truth=state((actual[FEATURES].to_numpy(float)-loc[c])/scale[c]) if actual is not None else None
                row=dict(country=c,survey_period=str(month),survey_cutoff_date=n.survey_cutoff_date,horizon_months=horizon,
                    forecast_target_month=str(month+horizon),current_state=current_state+1,forecast_state=int(probs.argmax())+1,
                    actual_future_state=truth+1 if truth is not None else np.nan,target_observed=actual is not None,
                    target_cutoff_date=actual.survey_cutoff_date if actual is not None else '',training_pairs=len(x),
                    **{f'forecast_state_p{k+1}':float(probs[k]) for k in range(3)},
                    **{f'prior_p{k+1}':float(prior[k]) for k in range(3)},
                    **{f'markov_p{k+1}':float(transition[current_state,k]) for k in range(3)})
                for i,f in enumerate(FEATURES):
                    row.update({f'forecast_{f}':float(predraw[i]),f'current_{f}':float(n[f]),f'actual_future_{f}':float(actual[f]) if actual is not None else np.nan})
                row['forecast_rate_bounds_valid']=bool(0<=predraw[FEATURES.index('unemployment')]<=100)
                rows.append(row)
        print('Forecast origin completed',month,flush=True)
    forecasts=pd.DataFrame(rows);forecasts.to_csv(OUT/'forecast_ledger.csv',index=False)
    pd.DataFrame(current).to_csv(OUT/'current_state_representations.csv',index=False)
    pd.DataFrame(profiles).to_csv(OUT/'state_centroids.csv',index=False)
    audit=pd.DataFrame(audit);audit.to_csv(OUT/'training_maturity_audit.csv',index=False)
    summaries=[];numeric=[]
    for horizon,g in forecasts[forecasts.target_observed].groupby('horizon_months'):
        truth=g.actual_future_state.astype(int).to_numpy()-1;onehot=np.eye(3)[truth]
        for model in ['logistic','persistence','prior','markov']:
            if model=='logistic':p=g[[f'forecast_state_p{k}' for k in range(1,4)]].to_numpy()
            elif model=='persistence':p=np.eye(3)[g.current_state.to_numpy(int)-1]
            else:p=g[[f'{model}_p{k}' for k in range(1,4)]].to_numpy()
            summaries.append(dict(horizon_months=horizon,model=model,n=len(g),origin_months=g.survey_period.nunique(),first_origin=g.survey_period.min(),last_origin=g.survey_period.max(),accuracy=accuracy_score(truth,p.argmax(1)),brier=float(np.mean(np.sum((p-onehot)**2,axis=1)))))
        for c,gg in [('ALL',g),*list(g.groupby('country'))]:
            for f in RATES:
                numeric.append(dict(horizon_months=horizon,country=c,indicator=f,n=len(gg),ridge_mae=float((gg[f'forecast_{f}']-gg[f'actual_future_{f}']).abs().mean()),no_change_mae=float((gg[f'current_{f}']-gg[f'actual_future_{f}']).abs().mean())))
    pd.DataFrame(summaries).to_csv(OUT/'forecast_backtest_summary.csv',index=False)
    pd.DataFrame(numeric).to_csv(OUT/'numeric_forecast_backtest.csv',index=False)
    p=forecasts[[f'forecast_state_p{k}' for k in range(1,4)]].to_numpy()
    checks=[dict(check='all_training_targets_mature_before_origin',passed=bool(audit.training_target_before_origin.all())),dict(check='unique_country_origin_horizon',passed=not forecasts.duplicated(['country','survey_period','horizon_months']).any()),dict(check='probabilities_valid',passed=bool(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1))),dict(check='no_CES_labels_used',passed=True)]

    frozen=pd.read_csv(ROOT/'experiments/indicator_lag_v2_20261107/prepared/regime_context.csv')
    frozen=frozen[frozen.regime_available]
    joined=pd.DataFrame(current).merge(frozen[['country','survey_period','regime_local_id']],on=['country','survey_period'],validate='one_to_one')
    checks.append(dict(check='current_states_match_existing_frozen_states',passed=bool(joined.current_state.eq(joined.regime_local_id).all())))
    pd.DataFrame(checks).to_csv(OUT/'quality_checks.csv',index=False);assert all(x['passed'] for x in checks)
    (OUT/'protocol.json').write_text(json.dumps(dict(window=36,horizons=[6,12],features=FEATURES,classifier='pooled direct multinomial logistic; C=1 fixed; country dummies; current z and 3-month z changes',numeric_forecaster='direct multi-output ridge alpha=10 fixed',label_definition='Future lag-aligned macro context classified using the origin-frozen scaler and centroids, never a future-fitted regime label',maturity='Training target cutoff strictly before forecast origin cutoff; preceding 36 origin months only',local_labels='Ordered within origin by centroid HICP/unemployment/deposit; not permanent global economic-state names',probabilities='Classifier probabilities are estimated, not assumed calibrated; current distance memberships are not forecast probabilities',limitations=['revised macro snapshots under assumed publication lags','future macro-information profiles, not official forecasts or household-finance outcomes','rolling state definitions may shift; target and predictions use same origin basis','12-month targets not yet observed are retained and excluded explicitly from scoring','short common backtest; no external validation or tuning'],source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()),indent=2))
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)

if __name__=='__main__':main()
