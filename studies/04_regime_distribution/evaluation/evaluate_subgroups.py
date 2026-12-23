import os
"""Evaluate frozen calibrated questionnaire predictions by demographic group.

No model fitting or API calls. All four arms use the same later-period records.
Circular moving-month blocks preserve contemporaneous country dependence. The
intervals condition on fitted predictions and cannot cover model-selection or
calibrator-estimation uncertainty. Small groups retain estimates but not CIs.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve()
OUT=ROOT/'results/final_report_latex_20261222'
PC=[f'p{i}' for i in range(1,6)]
ARMS={'raw':('indicator_lag_raw_history','raw'),
      'calibrated':('indicator_lag_raw_history','temp+class_bias'),
      'climatology':('indicator_lag_raw_history','reference_country_climatology'),
      'current_hmm':('indicator_lag_raw_history_regime__hmm','temp+class_bias')}
SCOPES={'pooled':[], 'country':['country'], 'month':['survey_period'],
        'country_month':['country','survey_period'],'age':['age_group'],
        'income':['income_quintile'],'country_age':['country','age_group'],
        'country_income':['country','income_quintile']}


def pmf_metrics(p,q):
    """Vectorized PMF distances and moment/tail errors; last dimension is class."""
    p=np.asarray(p);q=np.asarray(q);mid=(p+q)/2
    def kl(a,b):
        with np.errstate(divide='ignore',invalid='ignore'):
            return np.where(a>0,a*np.log(a/b),0).sum(-1)
    cp=np.concatenate([np.zeros((*p.shape[:-1],1)),p.cumsum(-1)],axis=-1)
    cq=np.concatenate([np.zeros((*q.shape[:-1],1)),q.cumsum(-1)],axis=-1)
    cost=0.
    for i in range(5):
        for j in range(5):
            cost=cost+np.maximum(0,np.minimum(cp[...,i+1],cq[...,j+1])-np.maximum(cp[...,i],cq[...,j]))*(i-j)**2
    x=np.arange(1,6);mp=(p*x).sum(-1);mq=(q*x).sum(-1)
    vp=(p*(x-mp[...,None])**2).sum(-1);vq=(q*(x-mq[...,None])**2).sum(-1)
    with np.errstate(invalid='ignore',divide='ignore'):
        sp=(p*(x-mp[...,None])**3).sum(-1)/vp**1.5
        sq=(q*(x-mq[...,None])**3).sum(-1)/vq**1.5
        kp=(p*(x-mp[...,None])**4).sum(-1)/vp**2-3
        kq=(q*(x-mq[...,None])**4).sum(-1)/vq**2-3
    result=dict(jsd_bits=(kl(p,mid)+kl(q,mid))/(2*np.log(2)),
        kl_observed_predicted_nats=kl(p,q),wasserstein_1=np.abs(cp[...,1:-1]-cq[...,1:-1]).sum(-1),
        wasserstein_2=np.sqrt(np.maximum(cost,0)),observed_mean=mp,predicted_mean=mq,mean_error=mq-mp,
        observed_variance=vp,predicted_variance=vq,variance_error=vq-vp,
        skewness_error=sq-sp,excess_kurtosis_error=kq-kp,
        share_1_error=q[...,0]-p[...,0],share_5_error=q[...,4]-p[...,4])
    for k in range(5):
        result[f'observed_share_{k+1}']=p[...,k];result[f'predicted_share_{k+1}']=q[...,k]
    return result


def score(y,probs,weights=None):
    """Evaluate a model from records, optionally with replicate-by-record weights."""
    truth=np.eye(5)[y];w=np.ones((1,len(y))) if weights is None else weights
    den=w.sum(1);p=(w@truth)/den[:,None];q=(w@probs)/den[:,None]
    result=pmf_metrics(p,q)
    result['accuracy']=(w@(probs.argmax(1)==y))/den
    result['brier']=(w@((probs-truth)**2).sum(1))/den
    result['abs_mean_error']=np.abs(result['mean_error'])
    result['abs_variance_error']=np.abs(result['variance_error'])
    result['abs_share_1_error']=np.abs(result['share_1_error'])
    result['abs_share_5_error']=np.abs(result['share_5_error'])
    return result


def month_weights(rng,b,t,block):
    """Counts for circular moving blocks, with identical weights across arms."""
    starts=rng.integers(0,t,(b,int(np.ceil(t/block))))
    ids=((starts[...,None]+np.arange(block))%t).reshape(b,-1)[:,:t]
    counts=np.zeros((b,t),int)
    np.add.at(counts,(np.arange(b)[:,None],ids),1)
    return counts


def load():
    """Recover and validate a matched four-arm later-period probability panel."""
    path=ROOT/'results/hmm_questionnaire_20261215/calibrated_predictions.csv'
    d=pd.read_csv(path,low_memory=False)
    arms=[]
    for name,(condition,method) in ARMS.items():
        g=d[(d.design=='fixed')&(d.condition==condition)&(d.method==method)].copy()
        g['arm']=name;arms.append(g)
    d=pd.concat(arms,ignore_index=True)
    meta=pd.read_csv(ROOT/'experiments/indicator_lag_v2_20261107/prepared/fixed_evaluation_inputs.csv',dtype={'a0010':str})
    cols=['row_id','a0010','age_group','income_quintile']
    assert meta.row_id.is_unique
    d=d.merge(meta[cols],on='row_id',validate='many_to_one',indicator=True)
    assert d['_merge'].eq('both').all();d=d.drop(columns='_merge')
    assert len(d)==6000 and not d.duplicated(['arm','row_id']).any()
    assert d.groupby('row_id')[['c3110','country','survey_period']].nunique().eq(1).all().all()
    ids=[set(g.row_id) for _,g in d.groupby('arm')];assert all(v==ids[0] for v in ids)
    assert d.survey_period.between('2024-09','2026-09').all()
    probs=d[PC].to_numpy();assert np.isfinite(probs).all() and (probs>=0).all() and np.allclose(probs.sum(1),1,atol=1e-10)
    assert d[['age_group','income_quintile','a0010']].notna().all().all()
    return d


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws',type=int,default=2000);parser.add_argument('--seed',type=int,default=20261222)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args();OUT=args.output_dir;start=time.time();OUT.mkdir(parents=True,exist_ok=True)
    d=load();d.to_csv(OUT/'selected_matched_predictions.csv',index=False)
    records=[]
    for scope,keys in SCOPES.items():
        for arm,g in d.groupby('arm'):
            subsets=[((),g)] if not keys else g.groupby(keys,dropna=False,observed=True)
            for key,sub in subsets:
                key=key if isinstance(key,tuple) else (key,)
                result={k:float(v[0]) for k,v in score(sub.c3110.to_numpy(int)-1,sub[PC].to_numpy()).items()}
                records.append(dict(scope=scope,arm=arm,**dict(zip(keys,key)),n=len(sub),
                    unique_people=sub.a0010.nunique(),months=sub.survey_period.nunique(),small_group=len(sub)<30,**result))
    metrics=pd.DataFrame(records);metrics.to_csv(OUT/'subgroup_metrics.csv',index=False)
    # Check independent vectorized transport against earlier scalar implementation.
    spec=importlib.util.spec_from_file_location('scalar',Path(__file__).with_name('verify_cached_results.py'))
    scalar=importlib.util.module_from_spec(spec);spec.loader.exec_module(scalar)
    rng=np.random.default_rng(args.seed);error=0.
    for _ in range(100):
        p=rng.dirichlet(np.ones(5));q=rng.dirichlet(np.ones(5));v=pmf_metrics(p,q)
        for k,z in scalar.distances(p,q).items():error=max(error,abs(float(v[k])-z))
    assert error<1e-12
    greedy_error=0.
    for _ in range(100):
        p=rng.dirichlet(np.ones(5));q=rng.dirichlet(np.ones(5));left=p.copy();right=q.copy();i=j=0;cost=0.
        while i<5 and j<5:
            mass=min(left[i],right[j]);cost+=mass*(i-j)**2
            left[i]-=mass;right[j]-=mass
            if left[i]<1e-14:i+=1
            if right[j]<1e-14:j+=1
        greedy_error=max(greedy_error,abs(float(pmf_metrics(p,q)['wasserstein_2'])-np.sqrt(cost)))
    assert greedy_error<1e-12
    # Reset bootstrap generator so added checks never change the declared draws.
    rng=np.random.default_rng(args.seed)
    for _ in range(100):
        rng.dirichlet(np.ones(5));rng.dirichlet(np.ones(5))
    all_months=sorted(d.survey_period.unique());month_id={m:i for i,m in enumerate(all_months)}
    intervals=[];keys_metrics=['accuracy','brier','wasserstein_2','jsd_bits','abs_mean_error','abs_variance_error','abs_share_1_error','abs_share_5_error']
    contrasts=[('calibrated','raw'),('calibrated','climatology'),('current_hmm','calibrated')]
    # Monthly sufficient statistics make every resampled comparison exactly paired.
    for block in [3,1,6]:
        counts=month_weights(rng,args.draws,len(all_months),block)
        for scope,keys in SCOPES.items():
            if scope in ['month','country_month']:continue
            base=d[d.arm=='raw']
            groups=[((),base)] if not keys else base.groupby(keys,dropna=False,observed=True)
            for key,g in groups:
                key=key if isinstance(key,tuple) else (key,)
                if len(g)<30 or g.survey_period.nunique()<6:continue
                selected=d[d.row_id.isin(g.row_id)]
                point={};boot={}
                for arm,sub in selected.groupby('arm'):
                    sub=sub.sort_values('row_id');mi=sub.survey_period.map(month_id).to_numpy()
                    y=sub.c3110.to_numpy(int)-1;probs=sub[PC].to_numpy();truth=np.eye(5)[y]
                    count=np.bincount(mi,minlength=25);den=counts@count
                    tsum=np.zeros((25,5));psum=np.zeros((25,5));acc=np.zeros(25);brier=np.zeros(25)
                    np.add.at(tsum,mi,truth);np.add.at(psum,mi,probs)
                    np.add.at(acc,mi,probs.argmax(1)==y);np.add.at(brier,mi,((probs-truth)**2).sum(1))
                    valid=den>0
                    vals=pmf_metrics((counts[valid]@tsum)/den[valid,None],(counts[valid]@psum)/den[valid,None])
                    vals.update(accuracy=(counts[valid]@acc)/den[valid],brier=(counts[valid]@brier)/den[valid])
                    for name in ['mean','variance','share_1','share_5']:vals['abs_'+name+'_error']=np.abs(vals[name+'_error'])
                    boot[arm]=vals;point[arm]=score(y,probs)
                for a,b in contrasts:
                    for metric in keys_metrics:
                        delta=boot[a][metric]-boot[b][metric]
                        lo,hi=np.quantile(delta,[.025,.975])
                        intervals.append(dict(scope=scope,**dict(zip(keys,key)),n=len(g),months=g.survey_period.nunique(),
                            a=a,b=b,metric=metric,delta=float(point[a][metric][0]-point[b][metric][0]),
                            lo95=lo,hi95=hi,block_months=block,draws=len(delta),nominal_draws=args.draws,
                            direction='positive favors A' if metric=='accuracy' else 'negative favors A'))
    ci=pd.DataFrame(intervals);ci.to_csv(OUT/'paired_block_intervals.csv',index=False)
    cell=metrics[metrics.scope=='country_month']
    cells=cell.groupby('arm')[['wasserstein_2','jsd_bits','brier']].mean().reset_index()
    cells.to_csv(OUT/'country_month_mean_metrics.csv',index=False)
    # Paired intervals for mean cell W2, distinct from pooled W2.
    rows=[]
    for block in [3,1,6]:
        weights=month_weights(rng,args.draws,25,block)
        sums={arm:g.groupby('survey_period').wasserstein_2.mean().reindex(all_months).to_numpy() for arm,g in cell.groupby('arm')}
        for a,b in contrasts:
            dif=sums[a]-sums[b];bs=weights@dif/25;lo,hi=np.quantile(bs,[.025,.975])
            rows.append(dict(a=a,b=b,metric='mean_country_month_W2',delta=float(dif.mean()),lo95=lo,hi95=hi,block_months=block,draws=args.draws,months_improved=int((dif<0).sum()),months=25))
    pd.DataFrame(rows).to_csv(OUT/'paired_country_month_mean_intervals.csv',index=False)
    # Ensure top-level metrics reproduce preserved primary tables.
    old=pd.read_csv(ROOT/'results/final_meeting_progress_20261215/all_calibration_configurations_full_metrics.csv')
    for arm,(condition,method) in ARMS.items():
        ref=old[(old.design=='fixed')&(old.condition==condition)&(old.method==method)].iloc[0]
        new=metrics[(metrics.scope=='pooled')&(metrics.arm==arm)].iloc[0]
        for k in ['accuracy','brier','wasserstein_2','jsd_bits','mean_error','variance_error']:
            assert abs(ref[k]-new[k])<1e-10,(arm,k)
    # Reproducibility of block generation and degenerate transport edge cases.
    assert np.array_equal(month_weights(np.random.default_rng(9),10,25,3),month_weights(np.random.default_rng(9),10,25,3))
    assert (counts.sum(1)==25).all()
    assert abs(float(pmf_metrics(np.eye(5)[0],np.eye(5)[4])['wasserstein_2'])-4)<1e-12
    status=dict(draws=args.draws,seed=args.seed,primary_block_months=3,sensitivity_blocks=[1,6],
        validation=['6000 matched rows; four arms x1500; no missing demographics','same labels and country/month per ID','same later-period sample in all arms','100 random PMF cross-checks plus100 independent greedy transport checks','pooled metrics match historical tables','deterministic block sampler; 25 months per draw'],
        transport_max_error=error,independent_greedy_W2_max_error=greedy_error,elapsed_seconds=time.time()-start,
        environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
        limits=['Intervals condition on fitted predictions; no calibration refits in bootstrap.','25 evaluation months; circular blocks assume approximate local stationarity.','Shared month blocks preserve country co-movement but do not fully model repeated-person dependence across blocks.','Subgroup intervals are descriptive and not multiplicity-adjusted.','n<30 or fewer than6 represented months: point estimate only; no group CI.','No company acceptance tolerances assumed.','No new model/API calls; independent HMM is not used in questionnaire arms.'])
    inputs=['results/hmm_questionnaire_20261215/calibrated_predictions.csv','experiments/indicator_lag_v2_20261107/prepared/fixed_evaluation_inputs.csv']
    status['sources']=[dict(path=p,sha256=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()) for p in inputs]
    (OUT/'analysis_protocol.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2));print(cells.to_string(index=False))

if __name__=='__main__':main()
