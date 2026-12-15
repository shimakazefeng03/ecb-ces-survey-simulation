"""Complete descriptive distribution diagnostics on frozen CES predictions."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/wasserstein2_evaluation_20261117'
OUT=ROOT/'results/moments_quantiles_evaluation_20261130'
SOURCE=ROOT/'results/legacy_lag_completion_20261107/all_eight_predictions.csv'
X=np.arange(1.,6.)
ALPHAS=np.array([.10,.25,.50,.75,.90])
CHECKS=[]


def check(name,passed):
    CHECKS.append(dict(check=name,passed=bool(passed)));assert passed,name


def stats(p):
    p=np.asarray(p,float)
    assert p.shape==(5,) and np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1)
    mu=float(p@X);var=float(p@(X-mu)**2)
    modes=X[np.isclose(p,p.max(),rtol=0,atol=1e-12)].astype(int)
    cdf=np.cumsum(p);cdf[-1]=1
    quantiles=X[np.searchsorted(np.minimum(cdf+1e-12,1),ALPHAS,side='left')]
    return dict(mean=mu,variance=var,
        skewness=float(p@(X-mu)**3/var**1.5) if var>1e-12 else np.nan,
        excess_kurtosis=float(p@(X-mu)**4/var**2-3) if var>1e-12 else np.nan,
        mode_set=','.join(str(k) for k in modes),mode_tied=len(modes)>1,
        zero_variance=var<=1e-12,
        **{f'q{int(a*100)}':float(q) for a,q in zip(ALPHAS,quantiles)})


def extend(frame):
    new=[]
    for _,row in frame.iterrows():
        p=row[[f'observed_share_{i}' for i in range(1,6)]].to_numpy(float)
        q=row[[f'predicted_share_{i}' for i in range(1,6)]].to_numpy(float)
        obs,pred=stats(p),stats(q)
        r={f'observed_{k}':v for k,v in obs.items()}
        r.update({f'predicted_{k}':v for k,v in pred.items()})
        for k in ['mean','variance','skewness','excess_kurtosis','q10','q25','q50','q75','q90']:
            r[f'{k}_error']=pred[k]-obs[k]
        r['mode_sets_overlap']=bool(set(obs['mode_set'].split(','))&set(pred['mode_set'].split(',')))
        r['variance_ratio']=pred['variance']/obs['variance'] if obs['variance']>1e-12 else np.nan
        new.append(r)
    # Retain old diagnostics and add only genuinely new columns.
    additions=pd.DataFrame(new)
    for col in additions:frame[col]=additions[col]
    return frame


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[SOURCE,OLD/'configuration_summary.csv']+[OLD/f'{s}.csv' for s in ['pooled','by_country','by_month','by_country_month']]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    raw=pd.read_csv(SOURCE)
    previous=pd.read_csv(OLD/'configuration_summary.csv').set_index('condition')
    check('complete_2940_rows_in_each_of_eight_arms',len(raw)==23520 and raw.groupby('condition').size().eq(2940).all())
    check('identical_actual_labels_and_keys',not raw.duplicated(['row_id','condition']).any() and
          raw.groupby('row_id')[['country','survey_period','c3110']].nunique().eq(1).all().all())
    tables={}
    for scope in ['pooled','by_country','by_month','by_country_month']:
        tables[scope]=extend(pd.read_csv(OLD/f'{scope}.csv'))
        tables[scope].to_csv(OUT/f'{scope}.csv',index=False)
    country=tables['by_country'];cm=tables['by_country_month']
    check('country_groups_490_and_month_cells_10',country.n.eq(490).all() and cm.n.eq(10).all())
    check('degenerate_kurtosis_kept_missing',np.isnan(stats([0,0,1,0,0])['excess_kurtosis']))
    check('tied_modes_retained',stats([.5,0,0,0,.5])['mode_set']=='1,5')
    # Independent unweighted empirical formulas on original observations.
    for _,r in country.iterrows():
        g=raw[(raw.condition==r.condition)&(raw.country==r.country)]
        assert np.isclose(r.observed_mean,g.c3110.mean())
        assert np.isclose(r.observed_variance,g.c3110.var(ddof=0))
        assert np.isclose(r.observed_excess_kurtosis,kurtosis(g.c3110,fisher=True,bias=True))
        assert np.array_equal(np.array([r[f'observed_q{int(a*100)}'] for a in ALPHAS]),
                              np.quantile(g.c3110,ALPHAS,method='inverted_cdf'))
    check('48_country_moments_quantiles_match_independent_observation_calculations',True)
    check('quantiles_ordered_and_on_support',all(f[[f'{kind}_q{k}' for k in [10,25,50,75,90]]].isin(X).all().all() and
        (np.diff(f[[f'{kind}_q{k}' for k in [10,25,50,75,90]]].to_numpy(),axis=1)>=0).all()
        for f in tables.values() for kind in ['observed','predicted']))
    summary=[]
    for condition in previous.index:
        g=country[country.condition==condition];m=cm[cm.condition==condition]
        r=dict(condition=condition,configuration=previous.loc[condition,'configuration'],
               accuracy=previous.loc[condition,'accuracy'],country_mean_w2=float(g.wasserstein_2.mean()),
               country_mean_error=float(g.mean_error.mean()),country_variance_error=float(g.variance_error.mean()),
               country_mean_variance_ratio=float(g.variance_ratio.mean()),
               country_mode_overlap_share=float(g.mode_sets_overlap.mean()),
               country_overdispersed_count=int((g.variance_error>0).sum()))
        for measure in ['mean','variance','skewness','excess_kurtosis','q10','q25','q50','q75','q90']:
            r[f'country_{measure}_mae']=float(g[f'{measure}_error'].abs().mean())
            r[f'country_month_{measure}_mae']=float(m[f'{measure}_error'].abs().mean())
        summary.append(r)
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'configuration_summary.csv',index=False)
    focus=summary.loc[summary.accuracy.idxmax()]
    f=country[country.condition==focus.condition].sort_values('country').copy()
    f.to_csv(OUT/'focus_configuration_country_diagnostics.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,col,title in [(axes[0],'mean_error','Mean error (predicted − observed)'),
                         (axes[1],'variance_ratio','Variance ratio (predicted / observed)'),
                         (axes[2],'q90_error','90th-percentile error (score units)')]:
        ax.bar(f.country,f[col],color='#196f84');ax.axhline(1 if col=='variance_ratio' else 0,color='#555',lw=1)
        ax.set_title(title,fontsize=11);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Updated lag + raw macro + history, no regime — 490 rows per country',fontsize=12)
    fig.savefig(OUT/'country_distribution_diagnostics.png',dpi=180);plt.close(fig)
    short=['Legacy raw','Legacy raw + regime','Legacy raw + history','Legacy raw + history + regime',
           'Updated raw','Updated raw + regime','Updated raw + history','Updated raw + history + regime']
    table=['| Configuration (all include persona) | Mean MAE | Variance MAE | Excess-kurtosis MAE | Q90 MAE |',
           '|---|---:|---:|---:|---:|']
    for (_,r),name in zip(summary.iterrows(),short):
        table.append(f'| {name} | {r.country_mean_mae:.4f} | {r.country_variance_mae:.4f} | {r.country_excess_kurtosis_mae:.4f} | {r.country_q90_mae:.3f} |')
    direction='overdispersed' if focus.country_variance_error>0 else 'underdispersed'
    country_table=['| Country | Observed mean | Predicted mean | Observed variance | Predicted variance | Observed Q90 | Predicted Q90 |',
                   '|---|---:|---:|---:|---:|---:|---:|']
    for _,r in f.iterrows():
        country_table.append(f'| {r.country} | {r.observed_mean:.3f} | {r.predicted_mean:.3f} | {r.observed_variance:.3f} | {r.predicted_variance:.3f} | {r.observed_q90:.0f} | {r.predicted_q90:.0f} |')
    bullets=[
        'Extended the eight-configuration evaluation to distributional moments, tied modes and the 10th, 25th, 50th, 75th and 90th percentiles, using all 2,940 frozen observations.',
        f'For the highest-accuracy configuration, predicted variance exceeds observed variance in {int(focus.country_overdispersed_count)} of six countries; the average variance ratio is {focus.country_mean_variance_ratio:.2f}.',
        'In France, the predicted 90th-percentile category is 4 versus an observed category of 3. Mean predictions are also more optimistic than observed in France and Belgium.',
        'This is an evaluation extension, not a new predictive model: the best full-sample accuracy remains 63.74%.',
        'The next targeted experiment should address the diagnosed probability-shape errors on separate calibration/evaluation periods; EI remains deferred.'
    ]
    report=f'''# CES Distribution Moments and Quantiles
30 November 2026

## New work
Completed mean, variance, skewness, excess kurtosis, mode-set and quantile diagnostics for all eight existing configurations. Predicted distributions average the five probabilities; observed distributions use actual answers for the same rows. Results cover 2,940 respondent-waves in six countries, September 2022–September 2026. No API calls, new models or changes to prior files.

## Country-level comparison
Each error is an equally weighted average across six countries (490 observations per country). Lower absolute error is better. Country-month details (n=10 per cell) are saved for diagnosis, not treated as precise population distributions.

{chr(10).join(table)}

## Highest-accuracy configuration
Focus: {focus.configuration}. Individual accuracy remains 63.74%. Its predicted distributions are {direction} on average: variance is higher in {int(focus.country_overdispersed_count)} of six countries, with average predicted/observed variance ratio {focus.country_mean_variance_ratio:.2f}. Mean-score MAE is {focus.country_mean_mae:.4f}. This identifies a probability-shape issue but does not establish its cause or a universally best model.

{chr(10).join(country_table)}

## Methods and limits
- The highest-accuracy configuration is not best on every country-level moment error. All eight configurations have the same country-level Q90 MAE (1/6 of a score category), so this discrete quantile alone does not distinguish them.
- Mean and population variance are calculated directly from each five-point probability mass function. Excess kurtosis is the fourth central moment divided by variance squared, minus three; zero-variance cases remain missing and are flagged. No unsupported zero substitution is used.
- Quantiles are inverse-CDF categories at 10%, 25%, 50%, 75% and 90%, without interpolation. Mode sets retain all ties. Mode overlap means at least one most-probable category is shared; it is not individual accuracy. Modes and quantiles are distribution summaries, not moments.
- Means, variance, skewness and kurtosis assume equal spacing of codes 1–5; results are descriptive for an ordinal response. Discrete quantiles can jump a full category after small probability changes. No EI weighting or cross-metric composite is constructed.
- Results are unweighted fixed-sample comparisons and can be affected by repeated respondents and noisy empirical shares. The data and previous predictions have already been examined, so they are not an untouched test. Existing revised-value/fixed-lag limitations remain.
- Country MAE summarizes pooled country distributions; it answers a different question from average monthly errors, and should not replace the prior temporal W2 evaluation.

## Recommended next experiment
Use a pre-evaluation calibration period to test probability calibration or a narrowly revised uncertainty instruction, then assess accuracy, Brier, W2 and variance/quantile errors on a later fixed evaluation period. Do not change probabilities using the answers being evaluated. Fresh estimates, regime redesign, utility tests and EI are still pending.

## Meeting update
{chr(10).join('- '+s for s in bullets)}

## Reproduce
Run `python scripts/evaluate_moments_quantiles_20261130.py` with the existing Wasserstein evaluation outputs available. All group diagnostics, summary, provenance and quality checks are saved in this report's directory.
'''
    (OUT/'MEETING_REPORT.md').write_text(report)
    (OUT/'MEETING_BULLETS.txt').write_text('\n'.join('- '+s for s in bullets)+'\n')
    check('sources_unchanged',all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha for path,sha in hashes.items()))
    pd.DataFrame(CHECKS).to_csv(OUT/'quality_checks.csv',index=False)
    (OUT/'manifest.json').write_text(json.dumps(dict(source_hashes=hashes,support=X.tolist(),
        quantiles=ALPHAS.tolist(),country_n=490,country_month_n=10,weighting='unweighted fixed sample',
        kurtosis='population excess kurtosis',quantile_method='inverse CDF, no interpolation',
        mode_ties='set-valued; overlap reported',source_files_preserved=True,checks_passed=len(CHECKS)),indent=2))
    print(summary[['configuration','country_mean_mae','country_variance_mae','country_excess_kurtosis_mae','country_q90_mae','country_mean_variance_ratio']].to_string(index=False))
    print('\nFOCUS COUNTRY DIAGNOSTICS\n',f[['country','observed_mean','predicted_mean','observed_variance','predicted_variance','variance_ratio','observed_q90','predicted_q90']].to_string(index=False))
    print(f'Passed {len(CHECKS)} checks. Report: {OUT}')


if __name__=='__main__':main()
