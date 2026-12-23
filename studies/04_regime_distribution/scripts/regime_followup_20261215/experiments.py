import os
"""Causal rolling forecasts, two-stage change models and an interpretable target.

Research protocol: results/regime_followup_20261215/protocol_locked.json.
Only retrospective snapshot inputs; no new LLM calls.
"""
from pathlib import Path
import hashlib,json,logging,warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve()
OUT=ROOT/'results/regime_followup_20261215'
FEATURES=['hicp','deposit_rate','unemployment','food_hicp','energy_index','nominal_gdp','government_debt','household_income']
COUNTRIES=['BE','DE','ES','FR','IT','NL']
SOURCE=ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/macro_context_by_country_month.csv'
TARGETS={'rolling_macro':None,'inflation_momentum_050':.5,'inflation_momentum_025':.25,'inflation_momentum_100':1.}
logging.getLogger('hmmlearn').setLevel(logging.ERROR)
warnings.filterwarnings('ignore',category=FutureWarning)

def classifier(x,y,test,weights=None):
    q=np.zeros((len(test),3));classes=np.unique(y)
    if len(classes)==1:q[:,classes[0]]=1
    else:
        m=LogisticRegression(C=1,max_iter=2000,class_weight=weights).fit(x,y)
        q[:,m.classes_.astype(int)]=m.predict_proba(test)
    return q

def momentum_labels(d,threshold):
    # HICP inputs are decimal rates. Treat exact threshold ties as steady despite
    # binary subtraction such as 2.2-1.7 yielding 0.5000000000000002.
    return np.where(np.asarray(d)<-threshold-1e-10,0,np.where(np.asarray(d)>threshold+1e-10,2,1)).astype(int)

def two_stage(x,y,from_state,test,current,balanced=False):
    event=(y!=from_state).astype(int)
    if len(np.unique(event))==1:pe=np.full(len(test),(event.sum()+1)/(len(event)+2))
    else:
        m=LogisticRegression(C=1,max_iter=2000,class_weight='balanced' if balanced else None).fit(x,event)
        pe=m.predict_proba(test)[:,1]
    transitions=np.ones((3,3));np.fill_diagonal(transitions,0)
    for a,b in zip(from_state[event==1],y[event==1]):transitions[a,b]+=1
    transitions/=transitions.sum(1,keepdims=True)
    dest=classifier(x[event==1],y[event==1],test) if event.any() else np.zeros((len(test),3))
    shrink=5/(int(event.sum())+5)
    dest=(1-shrink)*dest+shrink*transitions[current]
    dest[np.arange(len(test)),current]=0;dest/=dest.sum(1,keepdims=True)
    q=pe[:,None]*dest;q[np.arange(len(test)),current]=1-pe
    return q

def hmm_momentum_probs(hmm,filtered,scale_hicp,horizon,threshold):
    """Integrate HICP(y)-HICP(y-3) analytically over pairs of latent states."""
    v=np.diagonal(hmm.covars_,axis1=1,axis2=2)[:,0]
    means=hmm.means_[:,0]
    near=filtered@np.linalg.matrix_power(hmm.transmat_,horizon-3)
    joint=near[:,:,None]*np.linalg.matrix_power(hmm.transmat_,3)[None,:,:]
    q=[]
    for i,scale in enumerate(scale_hicp):
        mean=scale*(means[None,:]-means[:,None])
        sd=scale*np.sqrt(v[:,None]+v[None,:])
        low=norm.cdf((-threshold-mean)/sd);high=norm.cdf((threshold-mean)/sd)
        weights=np.stack([low,high-low,1-high],axis=2)
        q.append((joint[i,:,:,None]*weights).sum((0,1)))
    return np.array(q)

def load_contexts():
    ctx=pd.read_csv(SOURCE);ctx=ctx[ctx.alignment.eq('indicator_fixed_days')].copy()
    ctx['month']=pd.PeriodIndex(ctx.survey_period,freq='M')
    return ctx

def fit_origin(ctx,t,include_sensitivity=True):
    by=ctx.set_index(['country','survey_period'])
    train=ctx[ctx.month.between(t-36,t-1)&ctx.context_complete].sort_values(['country','month'])
    now=ctx[ctx.month.eq(t)&ctx.context_complete].set_index('country').reindex(COUNTRIES)
    if len(train)!=216 or now[FEATURES].isna().any().any():return [],[],None
    loc={};scale={};zs=[]
    for c in COUNTRIES:
        a=train[train.country.eq(c)][FEATURES].to_numpy(float)
        loc[c]=a.mean(0);scale[c]=a.std(0);scale[c][scale[c]<1e-10]=1
        zs.append((a-loc[c])/scale[c])
    z=np.vstack(zs);km=KMeans(3,n_init=20,random_state=42).fit(z)
    order=sorted(range(3),key=lambda i:tuple(km.cluster_centers_[i,[0,2,1]]));centers=km.cluster_centers_[order]
    def zz(c,s):return (by.loc[(c,str(s)),FEATURES].to_numpy(float)-loc[c])/scale[c]
    def cluster(a):return ((np.atleast_2d(a)[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)
    def delta(c,s):return float(by.loc[(c,str(s)),'hicp']-by.loc[(c,str(s-3)),'hicp'])
    def label(c,s,threshold):return int(cluster(zz(c,s))[0]) if threshold is None else int(momentum_labels(delta(c,s),threshold))
    def base(c,s):
        a=zz(c,s);return np.r_[a,a-zz(c,s-3),np.eye(6)[COUNTRIES.index(c)]]
    def augmented(c,s,threshold):
        a=zz(c,s);current=label(c,s,threshold)
        if threshold is None:
            distances=np.sqrt(((centers-a)**2).sum(1));ordered=np.sort(distances)
            boundary=np.r_[distances,ordered[1]-ordered[0]]
        else:
            d=delta(c,s)/threshold;boundary=np.array([d,abs(d-1),abs(d+1)])
        return np.r_[base(c,s),np.eye(3)[current],boundary]
    candidates=[]
    for seed in [42,1729,2026]:
        h=GaussianHMM(3,covariance_type='diag',n_iter=150,tol=1e-4,min_covar=.01,
            transmat_prior=1.1,startprob_prior=1.1,random_state=seed,init_params='st')
        h.means_=centers.copy();h.covars_=np.vstack([np.maximum(z[cluster(z)==k].var(0),.05) for k in range(3)])
        h.fit(z,lengths=[36]*6);ll=h.score(z,lengths=[36]*6)
        if np.isfinite(ll):candidates.append((ll,seed,h))
    ll,seed,hmm=max(candidates,key=lambda a:a[0])
    filtered=np.vstack([hmm.predict_proba(np.vstack([zs[i],zz(c,t)]))[-1] for i,c in enumerate(COUNTRIES)])
    draws=np.random.default_rng(20261214).normal(size=(4096,8))
    variances=np.diagonal(hmm.covars_,axis1=1,axis2=2)
    mapping=np.vstack([np.bincount(cluster(hmm.means_[k]+draws*np.sqrt(variances[k])),minlength=3)/4096 for k in range(3)])
    test=np.array([base(c,t) for c in COUNTRIES]);output=[];audit=[]
    targetitems=list(TARGETS.items()) if include_sensitivity else list(TARGETS.items())[:2]
    for horizon in [6,12]:
        pairs=[]
        for c in COUNTRIES:
            for s in pd.period_range(t-36,t-1,freq='M'):
                keys=[(c,str(v)) for v in [s,s-3,s+horizon,s+horizon-3]]
                if not all(k in by.index and by.loc[k,'context_complete'] for k in keys):continue
                if s+horizon>=t or by.loc[keys[2],'survey_cutoff_date']>=now.loc[c,'survey_cutoff_date']:continue
                pairs.append((c,s))
        x=np.array([base(c,s) for c,s in pairs]);numeric=np.array([zz(c,s+horizon) for c,s in pairs])
        for target,threshold in targetitems:
            y=np.array([label(c,s+horizon,threshold) for c,s in pairs])
            before=np.array([label(c,s,threshold) for c,s in pairs]);current=np.array([label(c,t,threshold) for c in COUNTRIES])
            prior=(np.bincount(y,minlength=3)+.5)/(len(y)+1.5)
            methods={'direct_logistic':classifier(x,y,test),'persistence':np.eye(3)[current],
                     'training_climatology':np.tile(prior,(len(COUNTRIES),1))}
            if threshold is not None:methods['steady_inflation']=np.tile([0.,1.,0.],(len(COUNTRIES),1))
            if target in ['rolling_macro','inflation_momentum_050']:
                xa=np.array([augmented(c,s,threshold) for c,s in pairs]);ta=np.array([augmented(c,t,threshold) for c in COUNTRIES])
                scaler=StandardScaler().fit(xa);xa=scaler.transform(xa);ta=scaler.transform(ta)
                methods['boundary_logistic']=classifier(xa,y,ta)
                methods['two_stage']=two_stage(xa,y,before,ta,current)
                methods['balanced_two_stage']=two_stage(xa,y,before,ta,current,balanced=True)
                if threshold is None:
                    ridge=Ridge(alpha=10).fit(x,numeric);future=ridge.predict(test);residuals=numeric-ridge.predict(x)
                    methods['ridge_projection']=np.vstack([(np.bincount(cluster(pred+residuals),minlength=3)+.5)/(len(residuals)+1.5) for pred in future])
                    methods['hmm']=(filtered@np.linalg.matrix_power(hmm.transmat_,horizon))@mapping
                else:
                    changes=np.array([delta(c,s+horizon) for c,s in pairs]);ridge=Ridge(alpha=10).fit(x,changes)
                    residuals=changes-ridge.predict(x);future=ridge.predict(test)
                    methods['ridge_projection']=np.vstack([(np.bincount(momentum_labels(pred+residuals,threshold),minlength=3)+.5)/(len(residuals)+1.5) for pred in future])
                    methods['hmm']=hmm_momentum_probs(hmm,filtered,[scale[c][0] for c in COUNTRIES],horizon,threshold)
            dates=[by.loc[(c,str(s+horizon)),'survey_cutoff_date'] for c,s in pairs]
            audit.append(dict(survey_period=str(t),horizon_months=horizon,target=target,n_training_pairs=len(pairs),
                n_training_changes=int((y!=before).sum()),classes_observed=','.join(map(str,np.unique(y)+1)),
                training_origin_first=str(min(s for _,s in pairs)),training_origin_last=str(max(s for _,s in pairs)),
                latest_training_target_cutoff=max(dates),forecast_cutoff=now.survey_cutoff_date.min(),
                scaler_first=str(t-36),scaler_last=str(t-1),hmm_selected_seed=seed))
            for method,q in methods.items():
                q=np.maximum(q,0);q/=q.sum(1,keepdims=True)
                for i,c in enumerate(COUNTRIES):
                    key=(c,str(t+horizon));observed=key in by.index and by.loc[key,'context_complete']
                    truth=label(c,t+horizon,threshold) if observed else np.nan
                    output.append(dict(target=target,method=method,country=c,survey_period=str(t),
                        survey_cutoff_date=now.loc[c,'survey_cutoff_date'],horizon_months=horizon,forecast_target_month=str(t+horizon),
                        target_observed=bool(observed),target_cutoff_date=by.loc[key,'survey_cutoff_date'] if observed else '',
                        current_state=int(current[i])+1,actual_state=int(truth)+1 if observed else np.nan,
                        predicted_state=int(q[i].argmax())+1,p1=q[i,0],p2=q[i,1],p3=q[i,2],
                        change_probability=float(1-q[i,current[i]]),target_class_absent=bool(truth not in set(y)) if observed else False))
    hmm_diagnostic=dict(survey_period=str(t),seed=seed,log_likelihood=ll,iterations=hmm.monitor_.iter,
        last_increment=list(hmm.monitor_.history)[-1]-list(hmm.monitor_.history)[-2])
    return output,audit,hmm_diagnostic

def main():
    protocol=json.loads((OUT/'protocol_locked.json').read_text())
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==protocol['source_sha256']
    ctx=load_contexts();forecasts=[];audits=[];hmms=[]
    for t in pd.period_range('2022-09','2026-09',freq='M'):
        rows,a,h=fit_origin(ctx,t);forecasts.extend(rows);audits.extend(a);hmms.append(h)
        print('Completed origin',t,flush=True)
    d=pd.DataFrame(forecasts);d.to_csv(OUT/'forecast_ledger.csv',index=False)
    pd.DataFrame(audits).to_csv(OUT/'training_audit.csv',index=False)
    pd.DataFrame(hmms).to_csv(OUT/'hmm_fit_audit.csv',index=False)
    # A genuine future-input intervention: forecasts at t must not change.
    t=pd.Period('2024-06','M');altered=ctx.copy();mask=altered.month>t
    altered.loc[mask,FEATURES]=altered.loc[mask,FEATURES]*3+99
    changed,_,_=fit_origin(altered,t,include_sensitivity=False)
    a=d[d.survey_period.eq(str(t))&d.target.isin(['rolling_macro','inflation_momentum_050'])]
    b=pd.DataFrame(changed);keys=['target','method','country','survey_period','horizon_months']
    a=a.sort_values(keys);b=b.sort_values(keys)
    checks=[dict(check='future_input_intervention_does_not_change_forecasts',passed=bool(np.allclose(a[['p1','p2','p3']],b[['p1','p2','p3']],atol=1e-12))),
        dict(check='all_training_targets_strictly_before_origin',passed=bool((pd.DataFrame(audits).latest_training_target_cutoff<pd.DataFrame(audits).forecast_cutoff).all())),
        dict(check='probabilities_valid',passed=bool(np.isfinite(d[['p1','p2','p3']]).all().all() and np.allclose(d[['p1','p2','p3']].sum(1),1))),
        dict(check='forecast_keys_unique',passed=not d.duplicated(keys).any())]
    old=pd.read_csv(ROOT/'results/improvement_20261214/regime/predictions.csv')
    new=d[d.target.eq('rolling_macro')&d.method.eq('direct_logistic')&d.target_observed]
    j=new.merge(old[old.model.eq('original')],on=['country','survey_period','horizon_months'],suffixes=('_new','_old'),validate='one_to_one')
    checks.append(dict(check='original_logistic_labels_and_predictions_reproduced',passed=bool(len(j)==480 and j.actual_state_new.eq(j.actual_state_old).all() and j.predicted_state_new.eq(j.predicted_state_old).all())))
    pd.DataFrame(checks).to_csv(OUT/'model_checks.csv',index=False)
    print(checks,flush=True);assert all(c['passed'] for c in checks)

if __name__=='__main__':main()
