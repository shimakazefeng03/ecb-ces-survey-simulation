"""Verify public-result integrity and completed-experiment score arithmetic offline."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]

def table(study, result, name):
    return pd.read_csv(ROOT / 'studies' / study / 'published_results' / 'results' / result / name)

def main():
    manifest = json.loads((ROOT / 'publication_manifest.json').read_text())
    for item in manifest['files']:
        path = ROOT / item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], path
    for path in ROOT.rglob('*.csv'):
        frame = pd.read_csv(path)
        assert not {'row_id', 'a0010', 'raw_text', 'reasons_json', 'prompt'} & set(frame.columns), path
        if 'subgroup' in path.name:
            assert (frame['n'] >= 30).all(), path
    large = table('02_Prompt_Reasons_1440_Validation', 'large_reason_validation_20261201', 'metrics.csv').set_index('arm')
    assert large['n'].eq(1440).all()
    assert np.isclose(large.loc['original_probs_only', 'accuracy'], 864 / 1440)
    assert np.isclose(large.loc['original_with_reasons', 'accuracy'], 857 / 1440)
    regime = table('05_Regime_720_Validation', 'regime_representation_720_20261201', 'representation_metrics.csv').set_index('arm')
    assert len(regime) == 7 and regime['n'].eq(720).all()
    assert np.isclose(regime.loc['raw_control', 'accuracy'], 436 / 720)
    assert np.isclose(regime.loc['forecast_12m', 'accuracy'], 439 / 720)
    inference = table('05_Regime_720_Validation', 'regime_representation_720_20261201', 'paired_inference_with_intervals.csv')
    for row in inference.itertuples():
        arm = row.comparison.split(' minus ')[0]
        delta = regime.loc[arm, 'accuracy'] - regime.loc['raw_control', 'accuracy']
        assert np.isclose(row.accuracy_change, delta)
        assert np.isclose(delta, (row.wins - row.losses) / row.n)
        assert np.isclose(row.paired_exact_p, binomtest(row.wins, row.wins + row.losses, .5).pvalue)
    forecast = table('04_Regime_Subgroups_Reasons_Forecasts', 'predictive_regime_20261201', 'forecast_backtest_summary.csv')
    for horizon, frame in forecast.groupby('horizon_months'):
        expected_n = 258 if horizon == 6 else 222
        expected_months = 43 if horizon == 6 else 37
        assert frame['n'].eq(expected_n).all()
        assert frame['origin_months'].eq(expected_months).all()
        scores = frame.set_index('model')['accuracy']
        assert scores['logistic'] < scores['persistence']
    print(f"PASS: {len(manifest['files'])} artifact hashes; aggregate-only tables; paired arithmetic; forecast sample counts.")
    print('Scope: public artifacts only. This does not replace the private-data leakage or transition-performance audit.')

if __name__ == '__main__':
    main()
