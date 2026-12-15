"""Exact discrete 1-D W2 evaluation of frozen CES predictions; no model/API changes."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / 'results/distribution_evaluation_20261117'
OUT = ROOT / 'results/wasserstein2_evaluation_20261117'
SOURCE = ROOT / 'results/legacy_lag_completion_20261107/all_eight_predictions.csv'
SUPPORT = np.arange(1., 6.)
CHECKS = []


def check(name, passed):
    CHECKS.append(dict(check=name, passed=bool(passed)))
    assert passed, name


def distances(p, q):
    """Integrate quantile displacement exactly using overlapping mass intervals."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    assert p.shape == q.shape == (5,)
    assert np.all(p >= 0) and np.all(q >= 0)
    assert np.isclose(p.sum(), 1) and np.isclose(q.sum(), 1)
    pr, qr = np.cumsum(p), np.cumsum(q)
    pl, ql = np.r_[0, pr[:-1]], np.r_[0, qr[:-1]]
    overlap = np.maximum(0, np.minimum(pr[:, None], qr[None, :]) -
                         np.maximum(pl[:, None], ql[None, :]))
    cost = np.abs(SUPPORT[:, None] - SUPPORT[None, :])
    assert np.allclose(overlap.sum(axis=1), p, atol=1e-12)
    assert np.allclose(overlap.sum(axis=0), q, atol=1e-12)
    w1 = float(np.sum(overlap * cost))
    w2_squared = float(np.sum(overlap * cost**2))
    return dict(wasserstein_1=w1, wasserstein_2=np.sqrt(w2_squared),
                wasserstein_2_squared=w2_squared)


def lp_squared(p, q):
    # Independent 25-variable transport optimization with squared ground costs.
    constraints = np.zeros((10, 25))
    for i in range(5):
        constraints[i, i*5:(i+1)*5] = 1
        constraints[5+i, i::5] = 1
    result = linprog(((SUPPORT[:,None]-SUPPORT[None,:])**2).ravel(),
                     A_eq=constraints, b_eq=np.r_[p,q], bounds=(0,None), method='highs')
    assert result.success
    return result.fun


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [SOURCE, PREVIOUS/'configuration_summary.csv'] + [
        PREVIOUS/f'{name}.csv' for name in ['pooled','by_country','by_month','by_country_month']]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    d = pd.read_csv(SOURCE)
    summary = pd.read_csv(PREVIOUS/'configuration_summary.csv')
    conditions = summary.condition.tolist()
    check('23520_prediction_rows', len(d)==8*2940)
    check('no_duplicate_row_condition', not d.duplicated(['row_id','condition']).any())
    check('identical_frozen_sample', d.groupby('row_id').condition.nunique().eq(8).all() and
          d.groupby('row_id')[['country','survey_period','c3110']].nunique().eq(1).all().all())
    base_probs=d[[f'p{i}' for i in range(1,6)]].to_numpy()
    check('valid_probabilities', np.isfinite(base_probs).all() and (base_probs>=0).all() and
          np.allclose(base_probs.sum(axis=1),1,atol=1e-12,rtol=0))
    check('w2_identity', np.isclose(distances([.1,.2,.4,.2,.1],[.1,.2,.4,.2,.1])['wasserstein_2'],0))
    check('w2_maximum_4', np.isclose(distances([1,0,0,0,0],[0,0,0,0,1])['wasserstein_2'],4))
    # This case distinguishes W2 from sqrt(W1) and from unsquared W1.
    check('partial_mass_known_w2', np.isclose(distances([1,0,0,0,0],[.5,0,0,0,.5])['wasserstein_2'],np.sqrt(8)))
    check('kl_asymmetry_example', not np.isclose(np.sum(np.array([.8,.2])*np.log(np.array([.8,.2])/[.5,.5])),
                                               np.sum(np.array([.5,.5])*np.log(np.array([.5,.5])/[.8,.2]))))
    tables={}
    for scope in ['pooled','by_country','by_month','by_country_month']:
        f=pd.read_csv(PREVIOUS/f'{scope}.csv')
        additions=[]
        for _,r in f.iterrows():
            p=r[[f'observed_share_{i}' for i in range(1,6)]].to_numpy(float)
            q=r[[f'predicted_share_{i}' for i in range(1,6)]].to_numpy(float)
            result=distances(p,q); additions.append(result)
            assert np.isclose(result['wasserstein_2'],distances(q,p)['wasserstein_2'],atol=1e-12)
            assert np.isclose(result['wasserstein_1'],wasserstein_distance(SUPPORT,SUPPORT,p,q),atol=1e-12)
            assert result['wasserstein_1']-1e-12<=result['wasserstein_2']<=4+1e-12
            if scope=='pooled':
                assert np.isclose(result['wasserstein_2_squared'],lp_squared(p,q),atol=1e-10)
                g=d[d.condition==r.condition]
                assert np.allclose(q,g[[f'p{i}' for i in range(1,6)]].mean().to_numpy())
                assert np.allclose(p,np.bincount(g.c3110,minlength=6)[1:]/len(g))
        check(f'{scope}_w2_symmetry_w1_crosscheck_bounds',True)
        if scope=='pooled':check('all_8_pooled_w2_verified_by_independent_transport_LP',True)
        f=pd.concat([f,pd.DataFrame(additions)],axis=1);tables[scope]=f
        f.to_csv(OUT/f'{scope}.csv',index=False)
    rng=np.random.default_rng(20261117)
    for _ in range(12):
        p,q=rng.dirichlet(np.ones(5),size=2)
        assert np.isclose(distances(p,q)['wasserstein_2_squared'],lp_squared(p,q),atol=1e-10)
    check('12_random_distributions_verified_by_transport_LP',True)

    ss=summary.set_index('condition')
    for scope,f in tables.items():
        means=f.groupby('condition')[['wasserstein_1','wasserstein_2','wasserstein_2_squared']].mean()
        for col in means: ss[f'{scope}_mean_{col}']=means[col]
    for condition,g in d.groupby('condition'):
        acc=float((g[[f'p{i}' for i in range(1,6)]].to_numpy().argmax(axis=1)+1==g.c3110).mean())
        check(f'{condition}_accuracy_unchanged',np.isclose(acc,ss.loc[condition,'accuracy'],atol=1e-12))
    ss=ss.loc[conditions];ss.to_csv(OUT/'configuration_summary.csv')
    pairs=[('Legacy: add regime, no history','legacy_raw_no_history','legacy_raw_regime_no_history'),
           ('Legacy: add regime, history','old_lag_raw_history','legacy_raw_regime_history'),
           ('Updated: add regime, no history','no_history_raw_macro','no_history_raw_macro_regime'),
           ('Updated: add regime, history','indicator_lag_raw_history','indicator_lag_raw_history_regime'),
           ('Legacy: add history, no regime','legacy_raw_no_history','old_lag_raw_history'),
           ('Updated: add history, no regime','no_history_raw_macro','indicator_lag_raw_history')]
    w=tables['by_country_month'].pivot(index=['country','survey_period'],columns='condition',values='wasserstein_2')
    contrasts=[]
    for name,before,after in pairs:
        delta=w[after]-w[before]
        contrasts.append(dict(comparison=name,before=before,after=after,
            delta_mean_country_month_w2=float(delta.mean()),
            fraction_country_months_w2_improved=float((delta<0).mean()),
            accuracy_change_pp=float((ss.loc[after,'accuracy']-ss.loc[before,'accuracy'])*100)))
    contrasts=pd.DataFrame(contrasts);contrasts.to_csv(OUT/'paired_contrasts.csv',index=False)

    short=['Legacy raw','Legacy raw + regime','Legacy raw + history','Legacy raw + history + regime',
           'Updated raw','Updated raw + regime','Updated raw + history','Updated raw + history + regime']
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,col,title in [(axes[0],'by_country_month_mean_wasserstein_2','Mean country-month W2 (lower is better)'),
                         (axes[1],'pooled_mean_wasserstein_2','Pooled W2 (lower is better)')]:
        values=ss[col].to_numpy();ax.barh(np.arange(8),values,color='#196f84')
        ax.set_yticks(np.arange(8),short);ax.invert_yaxis();ax.set_title(title)
        ax.set_xlim(0,max(values)*1.2);ax.set_xlabel('Distance in c3110 score units (1–5 coding)')
        for i,v in enumerate(values):ax.text(v+max(values)*.015,i,f'{v:.4f}',va='center',fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'wasserstein2_comparison.png',dpi=180);plt.close(fig)
    table=['| Configuration | Accuracy | Pooled W2 | Mean country-month W2 |',
           '|---|---:|---:|---:|']
    for _,r in ss.iterrows():
        table.append(f'| {r.configuration} | {r.accuracy:.2%} | {r.pooled_mean_wasserstein_2:.5f} | {r.by_country_month_mean_wasserstein_2:.5f} |')
    primary=ss.by_country_month_mean_wasserstein_2.idxmin();pooled=ss.pooled_mean_wasserstein_2.idxmin()
    effects=[]
    for _,r in contrasts.iloc[:4].iterrows():
        effects.append(f'- {r.comparison}: W2 change {r.delta_mean_country_month_w2:+.5f} (negative means improved distribution fit).')
    report=f'''# Wasserstein-2 Evaluation of CES Predictions
17 November 2026

## What was done
Reused all eight saved configurations and the same 2,940 respondent-waves. Within each group, averaged the five predicted probabilities and compared them with actual category shares for those same respondents. Reported pooled, country, month and country-month results. No data collection, fitting, filtering, API calls, or EI construction.

## Metric clarification
- KL is generally asymmetric: KL(P || Q) differs from KL(Q || P). Existing KL is observed-to-predicted, in nats. JSD and Wasserstein-2 are symmetric.
- The request to “use 2” is interpreted as Wasserstein order p=2, pending confirmation; it does not mean log base 2 or a request to add all moment metrics.
- Exact one-dimensional W2 = square root of the integral from 0 to 1 of squared differences between the observed and predicted quantile functions. Computed by intersecting their probability-mass intervals, without simulating answers.
- Codes 1–5 define the ordered support. W2 uses equal adjacent-category spacing, an explicit modeling convention; its range here is 0–4, not automatically 0–1. W2-squared is saved separately (range 0–16). W1 is included as a sensitivity measure, not mislabeled W2.
- Reported primary temporal statistic is the arithmetic mean of 294 country-month W2 distances, not the square root of the mean squared distance. Each cell has 10 respondents.

## Results
{chr(10).join(table)}

- Best country-month W2: **{ss.loc[primary,'configuration']}** ({ss.loc[primary,'by_country_month_mean_wasserstein_2']:.5f}).
- Best pooled W2: **{ss.loc[pooled,'configuration']}** ({ss.loc[pooled,'pooled_mean_wasserstein_2']:.5f}). Pooled and temporal rankings answer different questions.
- Accuracy is unchanged; the highest remains 63.74%. A new evaluation metric does not change the predictions.
{chr(10).join(effects)}

## Limitations and next step
These are descriptive, unweighted fixed-sample results, not population estimates or significance claims. Country-month empirical distributions are noisy (n=10), whereas pooled differences can cancel. No persona-only arm is present, so raw macro's incremental value cannot be isolated. Prior revised-snapshot/fixed-lag limitations remain. EI and further moments/quantiles are deferred. Confirm the intended meaning of “2” with the TA, then use pre-specified metrics on new held-out data for future model changes.

## Verification and reproduction
Verified W2 symmetry, identity, maximum-distance and partial-mass examples; cross-checked W1 with SciPy and W2-squared against independent linear-programming transport solutions for all eight pooled distributions and 12 random examples. Recomputed all accuracies and verified source files are unchanged.
Run `python scripts/evaluate_wasserstein2_20261117.py` after the previous distribution-evaluation outputs exist. Detailed results and provenance are saved alongside this report.

References: [Peyré and Cuturi, Computational Optimal Transport](https://arxiv.org/abs/1803.00567); [SciPy's Wasserstein function computes W1](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html).
'''
    (OUT/'WASSERSTEIN2_REPORT.md').write_text(report)
    check('all_source_files_unchanged', all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha for path,sha in hashes.items()))
    pd.DataFrame(CHECKS).to_csv(OUT/'quality_checks.csv',index=False)
    (OUT/'manifest.json').write_text(json.dumps(dict(source_sha256=hashes,
        interpretation_of_two='Wasserstein p=2; not confirmed with TA',
        support=SUPPORT.tolist(),primary='mean of country-month W2',
        weight='unweighted fixed sample',checks_passed=len(CHECKS)),indent=2))
    print(ss[['configuration','accuracy','pooled_mean_wasserstein_2','by_country_month_mean_wasserstein_2']].to_string(index=False))
    print(contrasts.to_string(index=False))
    print(f'Passed {len(CHECKS)} checks. Report: {OUT}')


if __name__=='__main__': main()
