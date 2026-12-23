import os
"""Interpret the existing rolling regime without assuming globally stable IDs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve()
OUT=ROOT/'results/regime_followup_20261215'
FEATURES=['hicp','deposit_rate','unemployment','food_hicp','energy_index','nominal_gdp','government_debt','household_income']
COUNTRIES=['BE','DE','ES','FR','IT','NL']

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ctx=pd.read_csv(ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/macro_context_by_country_month.csv')
    ctx=ctx[ctx.alignment.eq('indicator_fixed_days')].copy();ctx['month']=pd.PeriodIndex(ctx.survey_period,freq='M')
    by=ctx.set_index(['country','survey_period'])
    cc=pd.read_csv(ROOT/'results/predictive_regime_20261201/state_centroids.csv')
    fits={};separation=[];runs=[];time_association=[];profiles=[];drift=[];horizon_drift=[]
    for month,g in cc.groupby('survey_period',sort=True):
        t=pd.Period(month,'M');centers=g[g.country.eq('BE')].sort_values('local_state')[[f'centroid_z_{f}' for f in FEATURES]].to_numpy()
        gaps=np.vstack([(centers[i]-centers[j])**2 for i in range(3) for j in range(i)])
        parts=gaps.sum(0);parts/=parts.sum()
        separation.extend(dict(survey_period=month,feature=f,separation_share=float(v)) for f,v in zip(FEATURES,parts))
        fit=dict(centers=centers,loc={},scale={})
        pooled_states=[];pooled_time=[]
        for c in COUNTRIES:
            train=ctx[ctx.country.eq(c)&ctx.month.between(t-36,t-1)&ctx.context_complete].sort_values('month')
            a=train[FEATURES].to_numpy(float);assert len(a)==36
            loc=a.mean(0);scale=a.std(0);scale[scale<1e-10]=1;fit['loc'][c]=loc;fit['scale'][c]=scale
            z=(a-loc)/scale;labels=((z[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)
            pooled_states.extend(labels);pooled_time.extend(range(36))
            starts=np.r_[0,np.where(np.diff(labels)!=0)[0]+1];ends=np.r_[starts[1:],36]
            for start,end in zip(starts,ends):
                runs.append(dict(survey_period=month,country=c,state=int(labels[start])+1,
                    run_months=int(end-start),first=str(t-36+int(start)),last=str(t-36+int(end)-1),
                    left_censored=bool(start==0),right_censored=bool(end==36)))
            for k in range(3):
                profiles.append(dict(survey_period=month,country=c,state=k+1,
                    **{f'centroid_z_{f}':float(centers[k,i]) for i,f in enumerate(FEATURES)},
                    **{f'centroid_raw_{f}':float(loc[i]+scale[i]*centers[k,i]) for i,f in enumerate(FEATURES)}))
        s=np.asarray(pooled_states);v=np.asarray(pooled_time,float);total=((v-v.mean())**2).sum()
        between=sum((s==k).sum()*(v[s==k].mean()-v.mean())**2 for k in range(3) if (s==k).any())
        time_association.append(dict(survey_period=month,training_time_eta_squared=float(between/total),
            meaning='fraction of within-window month-position variance explained by state; descriptive, in sample'))
        fits[month]=fit
    def state(fit,c,s):
        z=(by.loc[(c,str(s)),FEATURES].to_numpy(float)-fit['loc'][c])/fit['scale'][c]
        return int(((fit['centers']-z)**2).sum(1).argmin())
    for month,fit in fits.items():
        t=pd.Period(month,'M');prev=fits.get(str(t-1))
        if prev is None:continue
        cost=np.zeros((3,3))
        for c in COUNTRIES:
            # Both sets of centroids expressed in the previous origin's country scale.
            raw_new=fit['loc'][c]+fit['scale'][c]*fit['centers']
            common=(raw_new-prev['loc'][c])/prev['scale'][c]
            cost+=((common[:,None,:]-prev['centers'][None,:,:])**2).sum(2)/6
        ni,oi=linear_sum_assignment(cost);mapping=dict(zip(ni,oi))
        for c in COUNTRIES:
            old_previous=state(prev,c,t-1);old_current=state(prev,c,t);new_current=state(fit,c,t)
            drift.append(dict(survey_period=month,country=c,previous_state=old_previous+1,
                current_under_old_fit=old_current+1,current_under_new_fit=new_current+1,
                new_state_aligned_to_old=mapping[new_current]+1,
                input_induced_change=old_current!=old_previous,
                refit_only_change_after_alignment=mapping[new_current]!=old_current,
                naive_rolling_ID_change=new_current!=old_previous))
    for month,fit in fits.items():
        t=pd.Period(month,'M')
        for horizon in [6,12]:
            future=fits.get(str(t+horizon))
            if future is None:continue
            cost=np.zeros((3,3))
            for c in COUNTRIES:
                future_raw=future['loc'][c]+future['scale'][c]*future['centers']
                common=(future_raw-fit['loc'][c])/fit['scale'][c]
                cost+=((common[:,None,:]-fit['centers'][None,:,:])**2).sum(2)/6
            ni,oi=linear_sum_assignment(cost);mapping=dict(zip(ni,oi))
            for c in COUNTRIES:
                now=state(fit,c,t);frozen_future=state(fit,c,t+horizon);aligned_future=mapping[state(future,c,t+horizon)]
                horizon_drift.append(dict(survey_period=month,country=c,horizon_months=horizon,
                    current_origin_state=now+1,future_origin_basis_state=frozen_future+1,
                    future_refit_aligned_state=aligned_future+1,
                    future_label_changes_with_basis=frozen_future!=aligned_future,
                    unchanged_origin_basis=now==frozen_future,
                    unchanged_future_aligned_basis=now==aligned_future,
                    alignment_cost=float(cost[ni,oi].sum()),
                    caveat='Retrospective label-definition sensitivity under a specified centroid match, not an alternative deployable target or accuracy comparison.'))
    pd.DataFrame(separation).to_csv(OUT/'centroid_feature_separation.csv',index=False)
    pd.DataFrame(profiles).to_csv(OUT/'centroid_profiles.csv',index=False)
    pd.DataFrame(runs).to_csv(OUT/'frozen_window_runs.csv',index=False)
    pd.DataFrame(time_association).to_csv(OUT/'state_time_association.csv',index=False)
    pd.DataFrame(drift).to_csv(OUT/'rolling_definition_drift.csv',index=False)
    pd.DataFrame(horizon_drift).to_csv(OUT/'future_definition_sensitivity.csv',index=False)
    summary=dict(n_origins=len(fits),mean_feature_separation=pd.DataFrame(separation).groupby('feature').separation_share.mean().to_dict(),
        mean_time_eta_squared=float(pd.DataFrame(time_association).training_time_eta_squared.mean()),
        median_frozen_window_run_months=float(pd.DataFrame(runs).run_months.median()),
        mean_frozen_window_run_months=float(pd.DataFrame(runs).run_months.mean()),
        n_same_input_refit_label_changes=int(pd.DataFrame(drift).refit_only_change_after_alignment.sum()),
        n_refit_comparisons=len(drift),interpretation='Run lengths are window-truncated and heavily overlapping; not independent complete economic spells.')
    (OUT/'diagnostic_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
