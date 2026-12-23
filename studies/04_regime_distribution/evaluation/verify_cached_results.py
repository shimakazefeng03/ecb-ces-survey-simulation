"""Independently check frozen questionnaire tables without API calls or model fitting.

Uses only Python's standard library. Recomputes pooled classification and PMF
metrics from the preserved raw and calibrated probability rows. This is a cached
results check, not certification of raw-data access or training reproducibility.
"""
import argparse
import os
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    """Yield CSV records while keeping large prediction files off the heap."""
    with path.open(newline='', encoding='utf-8-sig') as handle:
        yield from csv.DictReader(handle)


def distances(p, q):
    """Return JSD in bits, forward KL in nats, and exact ordinal W1 and W2."""
    def kl(a, b):
        return sum(x * math.log(x / y) if y else math.inf
                   for x, y in zip(a, b) if x)
    mid = [(x + y) / 2 for x, y in zip(p, q)]
    jsd = (kl(p, mid) + kl(q, mid)) / (2 * math.log(2))
    w1 = sum(abs(sum(p[:i]) - sum(q[:i])) for i in range(1, 5))
    # Quantile transport via intersections of cumulative-mass intervals.
    cp = [0.] + [sum(p[:i]) for i in range(1, 6)]
    cq = [0.] + [sum(q[:i]) for i in range(1, 6)]
    cost = sum(max(0., min(cp[i+1], cq[j+1]) - max(cp[i], cq[j]))
               * (i-j)**2 for i in range(5) for j in range(5))
    return dict(jsd_bits=jsd, kl_observed_predicted_nats=kl(p, q),
                wasserstein_1=w1, wasserstein_2=math.sqrt(cost))


def moments(p):
    """Return population moments on ordered scores 1 through 5."""
    mean = sum((i+1)*v for i, v in enumerate(p))
    variance = sum(v*(i+1-mean)**2 for i, v in enumerate(p))
    return dict(mean=mean, variance=variance,
                skewness=sum(v*(i+1-mean)**3 for i,v in enumerate(p))/variance**1.5 if variance > 1e-12 else math.nan,
                excess_kurtosis=sum(v*(i+1-mean)**4 for i,v in enumerate(p))/variance**2-3 if variance > 1e-12 else math.nan)


def recompute(path, keys):
    """Aggregate validated probabilities, labels and unique case IDs by arm."""
    groups = {}
    observed = {}
    for row in read_csv(path):
        key = tuple(row[k] for k in keys)
        if key not in groups:
            groups[key] = dict(n=0, correct=0, brier=0., counts=[0]*5,
                               sums=[0.]*5, ids=set())
        g = groups[key]
        case_id = row['row_id']
        if case_id in g['ids']:
            raise ValueError(f'Duplicate row {key} {case_id}')
        g['ids'].add(case_id)
        p = [float(row[f'p{i}']) for i in range(1,6)]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in p) or abs(sum(p)-1)>1e-8:
            raise ValueError(f'Invalid probabilities {key} {case_id}')
        signature = (row['c3110'], row['country'], row['survey_period'])
        if observed.setdefault(case_id, signature) != signature:
            raise ValueError(f'Inconsistent truth or context {case_id}')
        y = int(row['c3110'])-1
        if y not in range(5):
            raise ValueError(f'Invalid class {case_id}')
        g['n'] += 1
        g['counts'][y] += 1
        g['correct'] += max(range(5), key=p.__getitem__) == y
        g['brier'] += sum((v - (i == y))**2 for i,v in enumerate(p))
        g['sums'] = [a+b for a,b in zip(g['sums'],p)]
    output = {}
    for key,g in groups.items():
        n = g['n']; p = [v/n for v in g['counts']]; q = [v/n for v in g['sums']]
        metric = dict(n=n, accuracy=g['correct']/n, brier=g['brier']/n, **distances(p,q))
        a,b = moments(p),moments(q)
        metric.update({f'{k}_error': b[k]-a[k] for k in a})
        output[key] = metric
    id_sets = [g['ids'] for g in groups.values()]
    if not all(s == id_sets[0] for s in id_sets):
        raise ValueError('Configuration samples differ')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(os.environ.get('ECB_CES_WORKSPACE', str(next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())))))
    args = parser.parse_args(); root = args.root.resolve()
    out = root/'results/final_delivery_20261222'; out.mkdir(parents=True, exist_ok=True)
    checks = []; sources = []
    for p,q,w in [([1,0,0,0,0],[1,0,0,0,0],0),([1,0,0,0,0],[0,1,0,0,0],1),([1,0,0,0,0],[0,0,0,0,1],4)]:
        result = distances(p,q)
        assert abs(result['wasserstein_1']-w)<1e-12 and abs(result['wasserstein_2']-w)<1e-12
    assert distances([1,0,0,0,0],[0,1,0,0,0])['jsd_bits']==1
    assert math.isinf(distances([1,0,0,0,0],[0,1,0,0,0])['kl_observed_predicted_nats'])
    checks.append(dict(check='known_transport_and_zero_probability_cases', passed=True))
    for name,filename,table,keys,expected_count,n in [
        ('raw','all_predictions.csv','all_raw_configurations_full_metrics.csv',['condition'],16,2940),
        ('calibrated','calibrated_predictions.csv','all_calibration_configurations_full_metrics.csv',['design','method','condition'],192,1500)]:
        path = root/'results/hmm_questionnaire_20261215'/filename
        computed = recompute(path,keys)
        assert len(computed)==expected_count and all(v['n']==n for v in computed.values())
        reference = {tuple(r[k] for k in keys):r for r in read_csv(root/'results/final_meeting_progress_20261215'/table)}
        max_error = 0.
        for key,metrics in computed.items():
            for metric,value in metrics.items():
                error = abs(value-float(reference[key][metric])); max_error = max(error,max_error)
                assert error<1e-9, (key,metric,error)
        checks.append(dict(check=f'{name}_all_groups_and_common_samples_recomputed',passed=True,groups=len(computed),max_error=max_error))
        sources.append(dict(path=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    fit_rows = list(read_csv(root/'results/hmm_questionnaire_20261215/calibration_training_audit.csv'))
    assert fit_rows and all(r['fit_last'] < r['evaluation_month'] for r in fit_rows)
    checks.append(dict(check='saved_calibration_fit_cutoffs_precede_evaluation_months', passed=True, records=len(fit_rows), scope='saved audit ledger, not re-execution of fitting'))
    for name in ['checks.csv','independent_checks.csv']:
        data = list(read_csv(root/'results/independent_hmm_20261215'/name))
        assert len(data)==7 and all(r['passed'].lower()=='true' for r in data)
        checks.append(dict(check=f'independent_HMM_saved_{name}',passed=True,count=len(data),scope='saved check status, not a new fit'))
    stale = 'independent HMM remains future work' in (root/'results/final_meeting_progress_20261215/metric_definitions.json').read_text()
    report = dict(checks=checks,source_manifest=sources,
        documentation_findings=['Historical metric_definitions.json still calls independent HMM future work; the separate 15 December experiment is complete. Questionnaire HM results still refer to the KMeans-initialized model.'] if stale else [],
        limits=['Does not rerun training, API calls, or the 14 historical HMM checks.',
                'Three raw reference rows are not recomputed here; sixteen model arms and all 192 calibration arms are.',
                'The separate 660-row study has summary tables locally but no raw results directory in the organized checkout; its results need cache recovery and validation.',
                'Does not certify clean-environment end-to-end reproducibility.'])
    (out/'cached_results_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
