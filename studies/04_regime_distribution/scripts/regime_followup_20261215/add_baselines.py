"""Add stronger non-fitted baselines without repeating already completed fits.

This supplemental evaluation was added after first examining candidate scores.
It prevents claims of skill over persistence alone; it is not preregistered.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from experiments import ROOT,OUT,FEATURES,COUNTRIES,TARGETS,load_contexts,momentum_labels

def main():
    d=pd.read_csv(OUT/'forecast_ledger.csv');d=d[~d.method.isin(['training_climatology','steady_inflation'])]
    ctx=load_contexts();by=ctx.set_index(['country','survey_period'])
    centers=pd.read_csv(ROOT/'results/predictive_regime_20261201/state_centroids.csv')
    old=pd.read_csv(ROOT/'results/predictive_regime_20261201/forecast_ledger.csv')
    extra=[];count_checks=[]
    for (month,h,target),g in d[d.method.eq('direct_logistic')].groupby(['survey_period','horizon_months','target']):
        t=pd.Period(month,'M');threshold=TARGETS[target];labels=[]
        cent=centers[centers.country.eq('BE')&centers.survey_period.eq(month)].sort_values('local_state')[[f'centroid_z_{f}' for f in FEATURES]].to_numpy()
        for c in COUNTRIES:
            train=ctx[ctx.country.eq(c)&ctx.month.between(t-36,t-1)&ctx.context_complete]
            a=train[FEATURES].to_numpy(float);loc=a.mean(0);scale=a.std(0);scale[scale<1e-10]=1
            cutoff=by.loc[(c,month),'survey_cutoff_date']
            for s in pd.period_range(t-36,t-1,freq='M'):
                keys=[(c,str(v)) for v in [s,s-3,s+h,s+h-3]]
                if not all(k in by.index and by.loc[k,'context_complete'] for k in keys):continue
                if s+h>=t or by.loc[keys[2],'survey_cutoff_date']>=cutoff:continue
                if threshold is None:
                    z=(by.loc[keys[2],FEATURES].to_numpy(float)-loc)/scale
                    label=int(((cent-z)**2).sum(1).argmin())
                else:label=int(momentum_labels(float(by.loc[keys[2],'hicp']-by.loc[keys[3],'hicp']),threshold))
                labels.append(label)
        counts=np.bincount(labels,minlength=3)
        if threshold is None:
            r=old[old.survey_period.eq(month)&old.horizon_months.eq(h)].iloc[0]
            expected=np.round(r[[f'prior_p{k}' for k in [1,2,3]]].to_numpy(float)*(r.training_pairs+3)-1).astype(int)
            count_checks.append(dict(survey_period=month,horizon_months=h,passed=np.array_equal(counts,expected)))
        prior=(counts+.5)/(len(labels)+1.5)
        b=g.copy();b['method']='training_climatology'
        b[['p1','p2','p3']]=np.tile(prior,(len(b),1));b['predicted_state']=int(prior.argmax())+1
        b['change_probability']=1-prior[b.current_state.to_numpy(int)-1];extra.append(b)
        if threshold is not None:
            b=g.copy();b['method']='steady_inflation';b[['p1','p2','p3']]=np.tile([0.,1.,0.],(len(b),1))
            b['predicted_state']=2;b['change_probability']=b.current_state.ne(2).astype(float);extra.append(b)
    result=pd.concat([d,*extra],ignore_index=True)
    result.to_csv(OUT/'forecast_ledger.csv',index=False)
    counts=pd.DataFrame(count_checks);counts.to_csv(OUT/'prior_reconstruction_checks.csv',index=False);assert counts.passed.all()
    (OUT/'protocol_amendment_stronger_baselines.json').write_text(json.dumps(dict(
        timing='added after examining candidate scores; supplemental exploratory evaluation',
        reason='Persistence is weak for rapidly changing inflation-momentum states; compare with a fixed steady forecast and matured past class frequencies as well.',
        frequency_prior='Jeffreys .5 per class over the exact mature rolling training pairs; no test labels',
        steady_inflation='always class2; specified by economic meaning rather than choosing the largest test class',
        selection='baseline included in development-only Brier comparison; no threshold changed'),indent=2))
    print('Added baselines; all',len(counts),'macro class-count reconstructions match')

if __name__=='__main__':main()
