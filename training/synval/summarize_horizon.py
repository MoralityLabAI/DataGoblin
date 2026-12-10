"""Aggregate paired SYNVAL-07 correlations without treating cells as independent seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
from horizon import REGIMES, audit


def corr(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else None


def effects(report, regime, k):
    rows = {r['arm']: r for r in report['regimes'][regime] if r['step'] == k}
    uniform = rows['uniform']
    probes = [rows[f'probe_{i}'] for i in range(16)]

    def delta(key):
        return np.asarray([r[key] for r in probes]) - np.asarray(uniform[key])

    return {'screen_ce': -delta('screen')[:, :, 0], 'test_ce': -delta('test')[:, :, 0],
            'test_acc': delta('test')[:, :, 1], 'projection': delta('projection')}


def summarize(reports):
    assert reports and len({r['seed'] for r in reports}) == len(reports)
    assert len({(r['warmup'], tuple(r['marks']), r['train_n'], r['eval_n']) for r in reports}) == 1
    total = sum(audit(r) for r in reports)
    results = []
    for regime in REGIMES:
        first = [effects(r, regime, 1) for r in reports]
        for k in reports[0]['marks']:
            now = [effects(r, regime, k) for r in reports]
            predictors = {'raw': [r['raw'] for r in reports], 'batch': [r['matched_sgd'] for r in reports],
                          'adam1': [r['projection'] for r in first], 'ce1': [r['screen_ce'] for r in first],
                          'retro': [r['projection'] for r in now]}
            for metric in ('screen_ce', 'test_ce', 'test_acc'):
                target = np.asarray([r[metric] for r in now])
                for name, predicted in predictors.items():
                    predicted = np.asarray(predicted)
                    values = [corr(x, y) for x, y in zip(predicted, target, strict=True)]
                    macro = [corr(x.mean(1), y.mean(1)) for x, y in zip(predicted, target, strict=True)]
                    valid = [v for v in values if v is not None]
                    valid_macro = [v for v in macro if v is not None]
                    results.append({'regime': regime, 'step': k, 'metric': metric, 'predictor': name,
                                    'per_seed': values, 'mean': float(np.mean(valid)) if valid else None,
                                    'mean_matrix': corr(predicted.mean(0), target.mean(0)),
                                    'macro': float(np.mean(valid_macro)) if valid_macro else None})
    return {'audited_rows': total, 'seeds': [r['seed'] for r in reports], 'results': results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports', nargs='+')
    a = p.parse_args()
    print(json.dumps(summarize([json.loads(Path(f).read_text()) for f in a.reports]), allow_nan=False))


if __name__ == '__main__':
    main()
