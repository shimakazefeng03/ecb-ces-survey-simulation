"""Re-evaluate frozen LLM probabilities; no fitting or API calls."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/legacy_lag_completion_20261107/all_eight_predictions.csv'
OUT = ROOT / 'results/distribution_evaluation_20261117'
LABELS = {
    'legacy_raw_no_history': 'Legacy: persona + raw macro',
    'legacy_raw_regime_no_history': 'Legacy: persona + raw macro + regime',
    'old_lag_raw_history': 'Legacy: persona + raw macro + history',
    'legacy_raw_regime_history': 'Legacy: persona + raw macro + history + regime',
    'no_history_raw_macro': 'Updated: persona + raw macro',
    'no_history_raw_macro_regime': 'Updated: persona + raw macro + regime',
    'indicator_lag_raw_history': 'Updated: persona + raw macro + history',
    'indicator_lag_raw_history_regime': 'Updated: persona + raw macro + history + regime',
}
PCOLS = [f'p{k}' for k in range(1, 6)]
CHECKS = []


def check(name, value):
    CHECKS.append({'check': name, 'passed': bool(value)})
    assert value, name


def compare(p, q):
    """p is observed, q predicted; base-2 JSD, base-e KL(p||q)."""
    m = (p + q) / 2
    jsd = float((rel_entr(p, m).sum() + rel_entr(q, m).sum()) / (2 * np.log(2)))
    check_value = float(jensenshannon(p, q, base=2) ** 2)
    assert np.isclose(jsd, check_value, atol=1e-12)
    levels = np.arange(1., 6.)
    pm, qm = float(p @ levels), float(q @ levels)
    pv, qv = float(p @ (levels - pm)**2), float(q @ (levels - qm)**2)
    return dict(js_divergence=jsd, kl_observed_to_predicted_nats=float(rel_entr(p, q).sum()),
                total_variation=float(np.abs(p-q).sum()/2),
                category_share_mae_pp=float(np.abs(p-q).mean()*100),
                observed_mean=pm, predicted_mean=qm, mean_error=qm-pm,
                observed_variance=pv, predicted_variance=qv, variance_error=qv-pv,
                pessimistic_share_error_pp=float((q[:2].sum()-p[:2].sum())*100),
                neutral_share_error_pp=float((q[2]-p[2])*100),
                optimistic_share_error_pp=float((q[3:].sum()-p[3:].sum())*100))


def evaluate(d, cols):
    rows = []
    for key, g in d.groupby(['condition']+cols, sort=True):
        if not isinstance(key, tuple): key = (key,)
        q = g[PCOLS].to_numpy().mean(axis=0)
        counts = np.bincount(g.c3110.to_numpy(), minlength=6)[1:]
        p = counts / len(g)
        row = dict(zip(['condition']+cols, key), n=len(g), **compare(p, q))
        row.update({f'observed_share_{k}': float(p[k-1]) for k in range(1,6)})
        row.update({f'predicted_share_{k}': float(q[k-1]) for k in range(1,6)})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    initial_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    d = pd.read_csv(SOURCE)
    check('23520_saved_row_condition_predictions', len(d) == 23520)
    check('eight_expected_conditions', set(d.condition) == set(LABELS))
    check('unique_row_condition_keys', not d.duplicated(['row_id','condition']).any())
    check('valid_actual_categories', d.c3110.isin(range(1,6)).all())
    a = d[PCOLS].to_numpy()
    check('finite_probabilities_in_unit_interval', np.isfinite(a).all() and (a>=0).all() and (a<=1).all())
    check('probabilities_sum_to_one_without_adjustment', np.allclose(a.sum(axis=1),1,atol=1e-12,rtol=0))
    check('identical_country_month_labels_across_conditions',
          d.groupby('row_id')[['country','survey_period','c3110']].nunique().eq(1).all().all())
    check('all_conditions_same_2940_rows', d.groupby('condition').row_id.nunique().eq(2940).all())
    check('six_countries_49_months', d.country.nunique()==6 and d.survey_period.nunique()==49)
    check('ten_rows_per_country_month_condition', d.groupby(['condition','country','survey_period']).size().eq(10).all())
    check('jsd_identity', compare(np.array([.1,.2,.4,.2,.1]),np.array([.1,.2,.4,.2,.1]))['js_divergence']==0)
    check('jsd_disjoint_maximum', np.isclose(compare(np.array([1.,0,0,0,0]),np.array([0.,0,0,0,1.]))['js_divergence'],1))

    frames = {}
    for name, cols in [('pooled',[]),('by_country',['country']),('by_month',['survey_period']),
                       ('by_country_month',['country','survey_period'])]:
        frames[name] = evaluate(d, cols)
        frames[name].to_csv(OUT/f'{name}.csv',index=False)
    check('all_jsd_bounded_0_1', all(f.js_divergence.between(0,1).all() for f in frames.values()))
    check('no_zero_predicted_group_probabilities', all((f[[f'predicted_share_{k}' for k in range(1,6)]]>0).all().all() for f in frames.values()))

    summary = frames['pooled'].set_index('condition').copy()
    old = pd.read_csv(ROOT/'results/legacy_lag_completion_20261107/all_eight_summary.csv').set_index('condition')
    for condition, g in d.groupby('condition'):
        probs = g[PCOLS].to_numpy(); actual = g.c3110.to_numpy()
        acc = accuracy_score(actual, probs.argmax(axis=1)+1)
        brier = np.mean(np.sum((probs-np.eye(5)[actual-1])**2,axis=1))
        check(f'{condition}_accuracy_brier_reproduced', np.isclose(acc,old.loc[condition,'accuracy']) and np.isclose(brier,old.loc[condition,'brier']))
        summary.loc[condition,'accuracy'] = acc
        summary.loc[condition,'macro_f1'] = f1_score(actual,probs.argmax(axis=1)+1,average='macro')
        summary.loc[condition,'brier'] = brier
    for scope in ['by_country','by_month','by_country_month']:
        means = frames[scope].groupby('condition').agg(
            mean_jsd=('js_divergence','mean'),
            mean_abs_mean_error=('mean_error',lambda x: x.abs().mean()),
            mean_abs_pessimistic_error_pp=('pessimistic_share_error_pp',lambda x: x.abs().mean()))
        for col in means:
            summary[f'{scope}_{col}'] = means[col]
    summary['configuration'] = pd.Series(LABELS)
    summary = summary.loc[list(LABELS)].reset_index()
    summary.to_csv(OUT/'configuration_summary.csv',index=False)

    # Paired exploratory bootstrap of 49 whole survey months, retaining all six countries.
    month_jsd = frames['by_country_month'].groupby(['survey_period','condition']).js_divergence.mean().unstack()
    month_acc = d.assign(correct=d[PCOLS].to_numpy().argmax(axis=1)+1==d.c3110).groupby(['survey_period','condition']).correct.mean().unstack()
    pairs = [
        ('Legacy regime, no history','legacy_raw_no_history','legacy_raw_regime_no_history'),
        ('Legacy regime, history','old_lag_raw_history','legacy_raw_regime_history'),
        ('Updated regime, no history','no_history_raw_macro','no_history_raw_macro_regime'),
        ('Updated regime, history','indicator_lag_raw_history','indicator_lag_raw_history_regime'),
        ('Updated lag, no history/no regime','legacy_raw_no_history','no_history_raw_macro'),
        ('Updated lag, no history/regime','legacy_raw_regime_no_history','no_history_raw_macro_regime'),
        ('Updated lag, history/no regime','old_lag_raw_history','indicator_lag_raw_history'),
        ('Updated lag, history/regime','legacy_raw_regime_history','indicator_lag_raw_history_regime')]
    rng=np.random.default_rng(20261117)
    indices=rng.integers(0,49,size=(4000,49)); contrasts=[]
    for label,before,after in pairs:
        dif=(month_jsd[after]-month_jsd[before]).to_numpy()
        lo,hi=np.quantile(dif[indices].mean(axis=1),[.025,.975])
        contrasts.append(dict(comparison=label,before=before,after=after,
            delta_mean_country_month_jsd=float(dif.mean()),ci95_low=float(lo),ci95_high=float(hi),
            fraction_country_months_jsd_improved=float((frames['by_country_month'].query('condition==@after').js_divergence.to_numpy()<frames['by_country_month'].query('condition==@before').js_divergence.to_numpy()).mean()),
            accuracy_change_pp=float((month_acc[after]-month_acc[before]).mean()*100)))
    contrasts=pd.DataFrame(contrasts);contrasts.to_csv(OUT/'paired_contrasts.csv',index=False)

    # Two panels make the distinction between classification and distribution fit explicit.
    fig, axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    short=['Legacy raw','Legacy raw + regime','Legacy raw + history','Legacy raw + history + regime',
           'Updated raw','Updated raw + regime','Updated raw + history','Updated raw + history + regime']
    history_conditions={'old_lag_raw_history','legacy_raw_regime_history',
                        'indicator_lag_raw_history','indicator_lag_raw_history_regime'}
    colors=['#196f84' if c in history_conditions else '#889eac' for c in summary.condition]
    for ax,col,title in [(axes[0],'accuracy','Individual accuracy (higher is better)'),
                         (axes[1],'by_country_month_mean_jsd','Mean country-month JSD (lower is better)')]:
        vals=summary[col].to_numpy()*(100 if col=='accuracy' else 1)
        ax.barh(np.arange(8),vals,color=colors);ax.set_yticks(np.arange(8),short);ax.invert_yaxis()
        ax.set_title(title);ax.set_xlim(0,max(vals)*1.23)
        for i,v in enumerate(vals):ax.text(v+max(vals)*.015,i,f'{v:.2f}%' if col=='accuracy' else f'{v:.4f}',va='center',fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'accuracy_and_distribution.png',dpi=180);plt.close(fig)

    s=summary.set_index('condition');winner=summary.loc[summary.by_country_month_mean_jsd.idxmin()]
    table=['| Configuration | Accuracy | Pooled JSD | Mean country-month JSD |',
           '|---|---:|---:|---:|']
    for _,r in summary.iterrows():table.append(f'| {r.configuration} | {r.accuracy:.2%} | {r.js_divergence:.5f} | {r.by_country_month_mean_jsd:.5f} |')
    regime_lines=[]
    for _,r in contrasts.iloc[:4].iterrows():
        direction='improved' if r.delta_mean_country_month_jsd<0 else 'worsened'
        regime_lines.append(f'- {r.comparison}: mean country-month JSD {direction} by {abs(r.delta_mean_country_month_jsd):.5f}; exploratory 95% CI for the change [{r.ci95_low:.5f}, {r.ci95_high:.5f}].')
    report=f'''# Distributional Evaluation of CES Predictions
17 November 2026

## Method
- Reused all eight frozen configurations on the same 2,940 respondent-waves (six countries, September 2022–September 2026). No new training, prompts, API calls, filtering, or macro merges.
- Averaged each respondent's five predicted probabilities within a group and compared them with the actual five-category shares for the same respondents.
- Calculated base-2 Jensen–Shannon divergence (JSD, 0–1, lower is better), KL(observed || predicted) in nats, category-share errors, and mean/variance differences. JSD is the squared SciPy Jensen–Shannon distance. No smoothing was required: all predicted group probabilities are positive.
- Primary temporal comparison: equally weighted mean JSD over 294 country-month groups; also reported pooled, country, and month distributions. Accuracy, Macro-F1, and Brier were recalculated as complementary individual metrics.

## Results
{chr(10).join(table)}

- Best individual accuracy remains **63.74%**, with updated lags, raw macro and history, without regime. Accuracy is unchanged because this is a new evaluation of existing predictions, not a new predictive model.
- Lowest mean country-month JSD: **{winner.configuration}**, {winner.by_country_month_mean_jsd:.5f}.
- History improves temporal distribution fit: under Legacy lags, mean country-month JSD falls from {s.loc['legacy_raw_no_history','by_country_month_mean_jsd']:.5f} to {s.loc['old_lag_raw_history','by_country_month_mean_jsd']:.5f}; under updated lags, it falls from {s.loc['no_history_raw_macro','by_country_month_mean_jsd']:.5f} to {s.loc['indicator_lag_raw_history','by_country_month_mean_jsd']:.5f}. Country-month absolute mean-score error falls from approximately 0.23 to 0.19, and absolute pessimistic-share error from approximately 13.4–13.5 to 10.9–11.0 percentage points.
- The pooled winner differs: Legacy raw macro without history has the lowest pooled JSD (0.00977), whereas history configurations lead the country-month comparison. This shows why a single pooled distribution is insufficient.
{chr(10).join(regime_lines)}

## Interpretation and limits
- Judge distributional gains separately from classification accuracy; a better aggregate distribution does not establish better predictions for particular individuals. Pooled errors can cancel across countries and months.
- Each country-month contains only 10 sampled respondents, making empirical category shares noisy; country summaries contain 490 rows and monthly summaries 60. These are unweighted fixed-sample comparisons, not population-representative CES estimates. No demographic subdivision is attempted here.
- Confidence intervals resample 49 whole months (4,000 paired draws, seed 20261117), keeping six countries together. They are exploratory, do not account for serial dependence across months or all repeated-respondent dependence, and are not adjusted for multiple comparisons.
- Means and variances treat categories as scores 1–5 for description; equal spacing is not established. JSD compares shares without imposing equal score spacing, but does not use category order.
- Existing retrospective revised-value/fixed-lag assumptions remain. There is no persona-only arm in this matched comparison, so it cannot isolate the incremental effect of raw macro relative to persona alone. The metric is JSD, not a claimed identification of the professor's unconfirmed “EI” measure.

## Next step
Use these results to select a pre-specified distributional evaluation protocol for new held-out data, then test prompt and fixed-regime changes; avoid tuning on this repeatedly examined sample.

## Reproducibility
Input: `results/legacy_lag_completion_20261107/all_eight_predictions.csv`.
Run: `python scripts/evaluate_distributions_20261117.py` with numpy, pandas, scipy, scikit-learn and matplotlib installed.
Details: `configuration_summary.csv`, `by_country.csv`, `by_month.csv`, `by_country_month.csv`, `pooled.csv`, `paired_contrasts.csv`, `quality_checks.csv`, and `manifest.json` in this report's directory.
Method references: [SciPy Jensen–Shannon distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html), [SciPy KL/entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html).
'''
    (OUT/'DISTRIBUTION_EVALUATION_REPORT.md').write_text(report)
    brief='''# CES Distributional Evaluation — Short Report
17 November 2026

**Method.** Reused the saved five-category probabilities from eight LLM configurations on the same 2,940 respondent-waves across six countries (September 2022–September 2026). Compared average predicted probabilities with observed response shares, overall and by country/month. No new model training or API calls were made.

**Evaluation.** Used Jensen–Shannon divergence (JSD, base 2, 0–1; lower is better), with KL divergence, mean/variance differences and category-share errors as supporting measures. Primary temporal comparison averages JSD across 294 country-month groups.

| Lag specification | History | Regime | Accuracy | Mean country-month JSD |
|---|---|---|---:|---:|
'''
    for _,r in summary.iterrows():
        brief+=f"| {'Legacy' if r.condition.startswith('legacy') or r.condition=='old_lag_raw_history' else 'Updated'} | {'Yes' if r.condition in history_conditions else 'No'} | {'Yes' if 'regime' in r.condition else 'No'} | {r.accuracy:.2%} | {r.by_country_month_mean_jsd:.5f} |\n"
    brief+='''
**Findings.** Accuracy did not change: the highest remains 63.74% (updated lag, raw macro and history, no regime). History also improves country-month distribution fit. The lowest mean country-month JSD is 0.09862 (Legacy lag, raw macro and history, no regime). Adding regime worsens this measure with history; without history, changes are small and exploratory confidence intervals include zero.

**Aggregation matters.** Legacy raw macro without history has the best pooled JSD (0.00977), but not the best temporal fit. Pooled results can mask differences across countries and months.

**Limits and next step.** Each country-month has only 10 observations, so empirical distributions are noisy. Results are unweighted sample comparisons, not population estimates. The revised-data/fixed-lag limitation remains. Use a pre-specified distributional protocol on new held-out data before testing prompt or fixed-regime changes.
'''
    (OUT/'SHORT_REPORT.md').write_text(brief)
    check('original_predictions_unchanged', hashlib.sha256(SOURCE.read_bytes()).hexdigest()==initial_hash)
    pd.DataFrame(CHECKS).to_csv(OUT/'quality_checks.csv',index=False)
    (OUT/'manifest.json').write_text(json.dumps(dict(input_sha256=initial_hash,
        source=str(SOURCE.relative_to(ROOT)),rows=2940,conditions=8,condition_rows=len(d),
        jsd_log_base=2,kl_log_base='e',weighting='unweighted fixed sample',
        bootstrap_draws=4000,bootstrap_seed=20261117,checks_passed=len(CHECKS),
        package_versions=dict(numpy=np.__version__,pandas=pd.__version__)),indent=2))
    print(summary[['configuration','accuracy','js_divergence','by_country_month_mean_jsd']].to_string(index=False))
    print(contrasts.to_string(index=False))
    print(f'Checks passed: {len(CHECKS)}; report: {OUT}')


if __name__=='__main__':main()
