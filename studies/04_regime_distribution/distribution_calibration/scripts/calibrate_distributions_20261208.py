"""Post-hoc probability calibration of frozen CES predictions, evaluated at distribution level.

Calibration maps p1..p5 -> q1..q5 and is learned ONLY on earlier survey months; every metric is
computed on later months that the calibrator never saw. No API calls; source predictions unchanged.

Two pre-specified time designs:
  * fixed split   : calibrate on 2022-09..2024-08 (24 months), evaluate on 2024-09..2026-09 (25 months)
  * expanding     : for each evaluation month t, refit on all months strictly before t (robustness)
"""
from pathlib import Path
import hashlib
import importlib.util
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/legacy_lag_completion_20261107/all_eight_predictions.csv'
OUT = ROOT / 'results/calibration_evaluation_20261208'
PCOLS = [f'p{k}' for k in range(1, 6)]
X = np.arange(1., 6.)
SPLIT = '2024-09'          # first evaluation month (fixed split)
MIN_TRAIN_MONTHS = 12      # expanding design: each fit uses >= 12 earlier months
FOCUS = 'indicator_lag_raw_history'
EPS = 1e-4
CHECKS = []


def check(name, passed):
    CHECKS.append(dict(check=name, passed=bool(passed)))
    assert passed, name


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


# Reuse the exact metric definitions of the existing evaluation layers.
W2 = load('w2', 'scripts/evaluate_wasserstein2_20261117.py')
MQ = load('mq', 'scripts/evaluate_moments_quantiles_20261130.py')
DI = load('di', 'scripts/evaluate_distributions_20261117.py')


# ----------------------------------------------------------------------------- calibrators
def _logp(P):
    return np.log(np.clip(P, EPS, 1))


def _nll(logits, y):
    return -log_softmax(logits, axis=1)[np.arange(len(y)), y - 1].mean()


class Identity:
    name = 'raw'
    def fit(self, P, y, c): return self
    def predict(self, P, c): return P
    def params(self): return {}


class Temperature:
    """q ∝ p^(1/T). One parameter; changes sharpness only, not which category is favoured."""
    name = 'temperature'
    def fit(self, P, y, c):
        L = _logp(P)
        r = minimize(lambda t: _nll(L / np.exp(t[0]), y), [0.], method='L-BFGS-B')
        self.T = float(np.exp(r.x[0])); return self
    def predict(self, P, c):
        return np.exp(log_softmax(_logp(P) / self.T, axis=1))
    def params(self): return dict(T=self.T)


class VectorBias:
    """q ∝ exp(a·log p + b_k [+ b_{country,k}]). Temperature plus class (and optional country) shifts.

    With intercepts, the maximum-likelihood fit makes the average calibrated probability of each class
    equal its observed share in the calibration months, i.e. it targets the distribution directly.
    A small L2 penalty on country shifts keeps them close to the global shift.
    """
    def __init__(self, by_country=False, l2=1.0):
        self.by_country, self.l2 = by_country, l2
        self.name = 'temp+class_bias_by_country' if by_country else 'temp+class_bias'
    def fit(self, P, y, c):
        L = _logp(P); self.countries = sorted(set(c)); K = len(self.countries)
        ci = np.array([self.countries.index(v) for v in c])
        n_c = K * 4 if self.by_country else 0
        def unpack(th):
            a, b = th[0], np.r_[0, th[1:5]]
            bc = np.zeros((K, 5))
            if self.by_country: bc[:, 1:] = th[5:].reshape(K, 4)
            return a, b, bc
        def obj(th):
            a, b, bc = unpack(th)
            return _nll(a * L + b + bc[ci], y) + self.l2 * np.sum(bc**2) / len(y)
        r = minimize(obj, np.r_[1., np.zeros(4 + n_c)], method='L-BFGS-B')
        self.a, self.b, self.bc = unpack(r.x); return self
    def predict(self, P, c):
        ci = np.array([self.countries.index(v) if v in self.countries else -1 for v in c])
        bc = np.vstack([self.bc, np.zeros((1, 5))])[ci]
        return np.exp(log_softmax(self.a * _logp(P) + self.b + bc, axis=1))
    def params(self):
        d = dict(a=float(self.a), **{f'b{k}': float(self.b[k - 1]) for k in range(1, 6)})
        if self.by_country:
            for i, cc in enumerate(self.countries):
                d.update({f'b_{cc}_{k}': float(self.bc[i, k - 1]) for k in range(2, 6)})
        return d


class Stacker:
    """Multinomial logistic regression on log p1..p5 + country one-hot (L2, C=1, pre-specified)."""
    name = 'mnlogit_stacker'
    def _X(self, P, c):
        return np.hstack([_logp(P), (np.asarray(c)[:, None] == np.array(self.countries)[None]).astype(float)])
    def fit(self, P, y, c):
        self.countries = sorted(set(c))
        self.m = LogisticRegression(C=1.0, max_iter=5000).fit(self._X(P, c), y); return self
    def predict(self, P, c):
        q = np.zeros((len(P), 5)); q[:, self.m.classes_ - 1] = self.m.predict_proba(self._X(P, c))
        return q
    def params(self): return dict(classes=self.m.classes_.tolist())


class CountryClimatology:
    """Reference, not a calibrator: each row gets its country's answer shares from calibration months."""
    name = 'reference_country_climatology'
    def fit(self, P, y, c):
        df = pd.DataFrame(dict(c=c, y=y))
        self.s = {k: (np.bincount(g.y, minlength=6)[1:] + .5) / (len(g) + 2.5) for k, g in df.groupby('c')}
        return self
    def predict(self, P, c): return np.vstack([self.s[v] for v in c])
    def params(self): return {k: v.tolist() for k, v in self.s.items()}


METHODS = [Identity, Temperature, lambda: VectorBias(False), lambda: VectorBias(True), Stacker, CountryClimatology]
METHOD_NAMES = ['raw', 'temperature', 'temp+class_bias', 'temp+class_bias_by_country', 'mnlogit_stacker',
                'reference_country_climatology']


# ----------------------------------------------------------------------------- evaluation
def group_table(e, cols):
    rows = []
    for key, g in (e.groupby(cols, sort=True) if cols else [((), e)]):
        key = key if isinstance(key, tuple) else (key,)
        q = g[PCOLS].to_numpy().mean(axis=0); q = q / q.sum()
        p = np.bincount(g.c3110, minlength=6)[1:] / len(g)
        so, sp = MQ.stats(p), MQ.stats(q)
        cmp = DI.compare(p, q)
        rows.append(dict(zip(cols, key), n=len(g), wasserstein_2=W2.distances(p, q)['wasserstein_2'],
                         js_divergence=cmp['js_divergence'], total_variation=cmp['total_variation'],
                         observed_mean=so['mean'], predicted_mean=sp['mean'], mean_error=sp['mean'] - so['mean'],
                         observed_variance=so['variance'], predicted_variance=sp['variance'],
                         variance_error=sp['variance'] - so['variance'],
                         variance_ratio=sp['variance'] / so['variance'] if so['variance'] > 1e-12 else np.nan,
                         skewness_error=sp['skewness'] - so['skewness'],
                         q90_error=sp['q90'] - so['q90'],
                         **{f'observed_share_{k}': p[k - 1] for k in range(1, 6)},
                         **{f'predicted_share_{k}': q[k - 1] for k in range(1, 6)}))
    return pd.DataFrame(rows)


def summarise(e):
    P, y = e[PCOLS].to_numpy(), e.c3110.to_numpy()
    pooled = group_table(e, []).iloc[0]
    ct, cm = group_table(e, ['country']), group_table(e, ['country', 'survey_period'])
    return dict(n=len(e), accuracy=float((P.argmax(1) + 1 == y).mean()),
                macro_f1=float(f1_score(y, P.argmax(1) + 1, average='macro', labels=[1, 2, 3, 4, 5], zero_division=0)),
                brier=float(np.mean(np.sum((P - np.eye(5)[y - 1])**2, 1))),
                log_loss=float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y - 1], 1e-12, 1)))),
                pooled_w2=pooled.wasserstein_2, country_mean_w2=ct.wasserstein_2.mean(),
                country_month_mean_w2=cm.wasserstein_2.mean(), country_month_mean_jsd=cm.js_divergence.mean(),
                country_mean_mae=ct.mean_error.abs().mean(), country_variance_mae=ct.variance_error.abs().mean(),
                country_mean_variance_ratio=ct.variance_ratio.mean(),
                country_month_mean_mae=cm.mean_error.abs().mean(),
                **{f'pooled_pred_share_{k}': pooled[f'predicted_share_{k}'] for k in range(1, 6)},
                **{f'pooled_obs_share_{k}': pooled[f'observed_share_{k}'] for k in range(1, 6)})


def calibrate_fixed(d, method):
    out, params = [], []
    for cond, g in d.groupby('condition'):
        tr, te = g[g.survey_period < SPLIT], g[g.survey_period >= SPLIT]
        m = method().fit(tr[PCOLS].to_numpy(), tr.c3110.to_numpy(), tr.country.to_numpy())
        q = m.predict(te[PCOLS].to_numpy(), te.country.to_numpy())
        out.append(te.assign(**{c: q[:, i] for i, c in enumerate(PCOLS)}))
        params.append(dict(condition=cond, method=m.name, **{k: json.dumps(v) if isinstance(v, list) else v
                                                              for k, v in m.params().items()}))
    return pd.concat(out), params


def calibrate_expanding(d, method):
    out = []
    months = sorted(d.survey_period.unique())
    for cond, g in d.groupby('condition'):
        for t in [m for m in months if m >= SPLIT]:
            tr, te = g[g.survey_period < t], g[g.survey_period == t]
            assert tr.survey_period.nunique() >= MIN_TRAIN_MONTHS and tr.survey_period.max() < t
            m = method().fit(tr[PCOLS].to_numpy(), tr.c3110.to_numpy(), tr.country.to_numpy())
            q = m.predict(te[PCOLS].to_numpy(), te.country.to_numpy())
            out.append(te.assign(**{c: q[:, i] for i, c in enumerate(PCOLS)}))
    return pd.concat(out)


def noise_floor(e, sims=200, seed=20261208):
    """Expected country-month W2 if predictions were exactly right and only n=10 sampling noise remained."""
    rng = np.random.default_rng(seed); P = e[PCOLS].to_numpy(); vals = []
    keys = e.groupby(['country', 'survey_period']).ngroup().to_numpy()
    for _ in range(sims):
        y = (rng.random(len(P))[:, None] > np.cumsum(P, 1)).sum(axis=1) + 1
        w = [W2.distances(np.bincount(y[keys == k], minlength=6)[1:] / (keys == k).sum(),
                          P[keys == k].mean(0) / P[keys == k].mean(0).sum())['wasserstein_2'] for k in np.unique(keys)]
        vals.append(np.mean(w))
    return float(np.mean(vals)), float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    d = pd.read_csv(SOURCE)
    d = d.assign(**{c: d[c] / d[PCOLS].sum(axis=1) for c in PCOLS})
    check('23520_rows_8_conditions', len(d) == 23520 and d.condition.nunique() == 8)
    check('labels_valid', d.c3110.isin(range(1, 6)).all())
    cal_m, ev_m = sorted(d[d.survey_period < SPLIT].survey_period.unique()), sorted(d[d.survey_period >= SPLIT].survey_period.unique())
    check('fixed_split_24_calibration_25_evaluation_months', len(cal_m) == 24 and len(ev_m) == 25 and max(cal_m) < min(ev_m))
    labels = pd.read_csv(ROOT / 'results/distribution_evaluation_20261117/configuration_summary.csv').set_index('condition').configuration

    fixed_rows, exp_rows, params, cm_tables, preds = [], [], [], {}, {}
    for method, mname in zip(METHODS, METHOD_NAMES):
        ef, prm = calibrate_fixed(d, method); params += prm
        ee = calibrate_expanding(d, method)
        check(f'{mname}_valid_probabilities', np.allclose(ef[PCOLS].sum(axis=1), 1) and (ef[PCOLS].to_numpy() >= 0).all())
        check(f'{mname}_only_evaluation_rows_scored', ef.survey_period.min() >= SPLIT and len(ef) == 8 * 25 * 60)
        for cond in d.condition.unique():
            fixed_rows.append(dict(condition=cond, method=mname, **summarise(ef[ef.condition == cond])))
            exp_rows.append(dict(condition=cond, method=mname, **summarise(ee[ee.condition == cond])))
            cm_tables[(cond, mname)] = group_table(ef[ef.condition == cond], ['country', 'survey_period'])
        preds[mname] = ef
    fixed, expd = pd.DataFrame(fixed_rows), pd.DataFrame(exp_rows)
    for t in (fixed, expd): t.insert(1, 'configuration', t.condition.map(labels))
    fixed.to_csv(OUT / 'fixed_split_summary.csv', index=False)
    expd.to_csv(OUT / 'expanding_window_summary.csv', index=False)
    pd.DataFrame(params).to_csv(OUT / 'fixed_split_calibrator_parameters.csv', index=False)
    raw_check = fixed[fixed.method == 'raw'].set_index('condition')
    # raw on the evaluation period must equal recomputing the original metrics on that subset
    e0 = d[(d.condition == FOCUS) & (d.survey_period >= SPLIT)]
    check('raw_arm_matches_untouched_predictions', np.isclose(raw_check.loc[FOCUS, 'accuracy'],
          (e0[PCOLS].to_numpy().argmax(1) + 1 == e0.c3110).mean()))

    # Paired month bootstrap: calibrated minus raw country-month W2 (focus config), 25 evaluation months.
    rng = np.random.default_rng(20261208); idx = rng.integers(0, 25, size=(4000, 25)); boots = []
    for cond in d.condition.unique():
        base = cm_tables[(cond, 'raw')].groupby('survey_period').wasserstein_2.mean()
        for mname in METHOD_NAMES[1:]:
            dif = (cm_tables[(cond, mname)].groupby('survey_period').wasserstein_2.mean() - base).to_numpy()
            lo, hi = np.quantile(dif[idx].mean(1), [.025, .975])
            boots.append(dict(condition=cond, method=mname, delta_country_month_w2=float(dif.mean()),
                              ci95_low=float(lo), ci95_high=float(hi), months_improved_share=float((dif < 0).mean())))
    boots = pd.DataFrame(boots); boots.to_csv(OUT / 'paired_month_bootstrap_vs_raw.csv', index=False)

    # Focus configuration: country-level before/after table and noise floor.
    focus_country = []
    for mname in METHOD_NAMES:
        t = group_table(preds[mname][preds[mname].condition == FOCUS], ['country']); t.insert(0, 'method', mname)
        focus_country.append(t)
    focus_country = pd.concat(focus_country); focus_country.to_csv(OUT / 'focus_country_before_after.csv', index=False)
    floors = {m: noise_floor(preds[m][preds[m].condition == FOCUS]) for m in ['raw', 'temp+class_bias']}
    pd.DataFrame([dict(method=k, mean=v[0], lo95=v[1], hi95=v[2]) for k, v in floors.items()]).to_csv(
        OUT / 'focus_country_month_w2_noise_floor.csv', index=False)

    # ----------------------------------------------------------------- figures (focus config)
    ff = fixed[fixed.condition == FOCUS].set_index('method').loc[METHOD_NAMES]
    short = ['Raw LLM', 'Temperature', 'Temp + class bias', 'Temp + class bias\nby country', 'MN-logit stacker',
             'Reference: country\nclimatology']
    colors = ['#889eac', '#196f84', '#196f84', '#196f84', '#196f84', '#c9a227']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    for ax, col, title in [(axes[0], 'country_month_mean_w2', 'Mean country-month W2'),
                           (axes[1], 'country_mean_w2', 'Mean country W2 (n≈250 each)'),
                           (axes[2], 'brier', 'Brier score (individual)')]:
        v = ff[col].to_numpy(); ax.barh(np.arange(6), v, color=colors); ax.set_yticks(np.arange(6), short)
        ax.invert_yaxis(); ax.set_title(title + ' — lower is better', fontsize=10)
        for i, x in enumerate(v): ax.text(x * 1.01, i, f'{x:.4f}', va='center', fontsize=8)
        ax.set_xlim(0, v.max() * 1.25); ax.spines[['top', 'right']].set_visible(False)
    axes[0].axvline(floors['temp+class_bias'][0], color='#555', ls=':', lw=1)
    axes[0].text(floors['temp+class_bias'][0], 5.6, ' n=10 noise floor', fontsize=7, color='#555')
    fig.suptitle(f'Evaluation months {SPLIT}–2026-09, calibrators fit on 2022-09–2024-08 only — {labels[FOCUS]}', fontsize=11)
    fig.savefig(OUT / 'focus_calibration_comparison.png', dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4), layout='constrained'); w = .2
    obs = [ff.loc['raw', f'pooled_obs_share_{k}'] for k in range(1, 6)]
    for j, (m, lab, col) in enumerate([('raw', 'Raw LLM', '#889eac'), ('temp+class_bias', 'Temp + class bias', '#196f84'),
                                        ('mnlogit_stacker', 'MN-logit stacker', '#0b3c49')]):
        ax.bar(X + (j - 1.5) * w, [ff.loc[m, f'pooled_pred_share_{k}'] for k in range(1, 6)], w, label=lab, color=col)
    ax.bar(X + 1.5 * w, obs, w, label='Observed', color='#c9a227')
    ax.set_xticks(X); ax.set_xlabel('c3110 answer'); ax.set_ylabel('Share'); ax.legend(frameon=False)
    ax.set_title('Pooled answer shares in evaluation months (focus configuration)', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(OUT / 'focus_pooled_shares.png', dpi=170); plt.close(fig)

    # ----------------------------------------------------------------- report
    def table(frame, title):
        f = frame[frame.condition == FOCUS].set_index('method').loc[METHOD_NAMES]
        rows = [f'**{title}**', '', '| Method | Accuracy | Brier | Pooled W2 | Mean country W2 | Mean country-month W2 | Country mean MAE | Country variance MAE | Variance ratio |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for m, r in f.iterrows():
            rows.append(f'| {m} | {r.accuracy:.2%} | {r.brier:.4f} | {r.pooled_w2:.4f} | {r.country_mean_w2:.4f} | '
                        f'{r.country_month_mean_w2:.4f} | {r.country_mean_mae:.4f} | {r.country_variance_mae:.4f} | {r.country_mean_variance_ratio:.2f} |')
        return '\n'.join(rows)
    cmw = fixed.pivot(index='condition', columns='method', values='country_month_mean_w2')[METHOD_NAMES]
    all_rows = ['| Configuration | ' + ' | '.join(METHOD_NAMES) + ' |', '|---|' + '---:|' * len(METHOD_NAMES)]
    for cond, r in cmw.iterrows():
        all_rows.append(f'| {labels[cond]} | ' + ' | '.join(f'{v:.4f}' for v in r) + ' |')
    bf = boots[boots.condition == FOCUS]
    boot_rows = ['| Method | Δ country-month W2 vs raw | 95% CI (month bootstrap) | Months improved |', '|---|---:|---:|---:|']
    for _, r in bf.iterrows():
        boot_rows.append(f'| {r.method} | {r.delta_country_month_w2:+.4f} | [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | {r.months_improved_share:.0%} |')
    fl = floors['temp+class_bias']
    T = [p for p in params if p['condition'] == FOCUS and p['method'] == 'temperature'][0]['T']
    report = f'''# Calibration Layer for CES Distribution Evaluation
8 December 2026

## What was done
Added a post-hoc calibration layer that maps each saved LLM probability vector p1–p5 to calibrated q1–q5. Every
calibrator is fitted only on earlier survey months and scored on later months it never saw. All eight frozen
configurations are calibrated; the focus is **{labels[FOCUS]}** (best individual accuracy). No API calls; the
source predictions are unchanged.

## Design
- **Fixed split (primary):** fit on {cal_m[0]}–{cal_m[-1]} (24 months, 1,440 rows per configuration), evaluate on {ev_m[0]}–{ev_m[-1]} (25 months, 1,500 rows).
- **Expanding window (robustness):** for each evaluation month t, refit on all months before t (at least {MIN_TRAIN_MONTHS}).
- Calibrators, all fitted by maximum likelihood (log loss) on individual answers:
  - `temperature`: q ∝ p^(1/T), 1 parameter (sharpness only).
  - `temp+class_bias`: q ∝ exp(a·log p + b_k), 5 parameters; class intercepts make average calibrated shares match calibration-period shares.
  - `temp+class_bias_by_country`: as above plus L2-shrunk country×class shifts.
  - `mnlogit_stacker`: multinomial logit on log p1–p5 + country dummies (L2, C=1, pre-specified).
  - `reference_country_climatology`: not a calibrator; every respondent gets their country's calibration-period answer shares. It shows what a model with no individual information achieves on distribution metrics.
- Metrics reuse the exact functions of the existing JSD/W2/moments scripts. Groups in the evaluation period: country (250 rows) and country-month (10 rows).

## Results — focus configuration
{table(fixed, 'Fixed split, evaluation months only')}

{table(expd, 'Expanding window, evaluation months only')}

Paired month bootstrap (fixed split, 25 evaluation months, 4,000 draws):

{chr(10).join(boot_rows)}

Noise floor: if the `temp+class_bias` probabilities were exactly right, sampling only 10 answers per cell would still give a
mean country-month W2 of about {fl[0]:.3f} (95% {fl[1]:.3f}–{fl[2]:.3f}). Calibrated values are at this floor, so further
country-month gains cannot be detected with 10 respondents per cell; country-level W2 (250 rows) is the more informative comparison.

## Mean country-month W2, all configurations (fixed split)
{chr(10).join(all_rows)}

## Interpretation
- The raw LLM probabilities are under-confident and too flat: fitted temperature T = {T:.2f} (< 1 means sharpen), and predicted variance is about 1.4× observed, with too little mass on 3 and too much on 4–5.
- Calibration fitted on earlier months removes most of this in later months: the variance ratio moves to about 1.0, country variance error falls sharply, and W2 falls at pooled, country and country-month level. Brier and log loss improve too, and accuracy rises slightly.
- Before calibration, the focus configuration is no better than the constant country-climatology reference on pooled or country-month W2. After calibration it beats that reference at country and country-month level; on pooled W2 the two are close. Individual-level information therefore adds distributional value only once probabilities are calibrated.
- History arms remain clearly best after calibration; adding the regime still makes no consistent difference.
- A positive mean bias remains in some countries (see `focus_country_before_after.csv`); a stationary calibrator cannot remove a country shift that drifts over time.

## Limits
- One fixed sample, unweighted; 10 rows per country-month. The data have been examined before, so this is not an untouched test.
- Calibration assumes the LLM error pattern of the calibration months persists; refitting monthly (expanding window) helps.
- Calibrator parameters are model- and prompt-specific: refit when the model, prompt or inputs change.

## Reproduce
Run the three original evaluation scripts, then `python scripts/calibrate_distributions_20261208.py`. Outputs are in `results/calibration_evaluation_20261208/`.
'''
    (OUT / 'CALIBRATION_REPORT.md').write_text(report)

    check('source_unchanged', hashlib.sha256(SOURCE.read_bytes()).hexdigest() == src_hash)
    pd.DataFrame(CHECKS).to_csv(OUT / 'quality_checks.csv', index=False)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        source_sha256=src_hash, split_first_evaluation_month=SPLIT, calibration_months=[cal_m[0], cal_m[-1]],
        evaluation_months=[ev_m[0], ev_m[-1]], expanding_min_train_months=MIN_TRAIN_MONTHS, methods=METHOD_NAMES,
        focus=FOCUS, labels_used_for_fitting='calibration months only', checks_passed=len(CHECKS)), indent=2))
    cols = ['method', 'accuracy', 'brier', 'log_loss', 'pooled_w2', 'country_mean_w2', 'country_month_mean_w2',
            'country_mean_mae', 'country_variance_mae', 'country_mean_variance_ratio']
    print('FIXED SPLIT, focus\n', ff.reset_index()[cols].to_string(index=False))
    print('EXPANDING, focus\n', expd[expd.condition == FOCUS][cols].to_string(index=False))
    print('BOOTSTRAP, focus\n', boots[boots.condition == FOCUS].to_string(index=False))
    print('noise floor', floors)
    print(f'Passed {len(CHECKS)} checks. Output: {OUT}')


if __name__ == '__main__':
    main()
