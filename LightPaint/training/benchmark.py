"""Compare alternatives with exactly the same data, group split and scoring.

One score per target, macro-averaged over authors. The visual feature experiment
freezes the convolutional backbone and fits a regularized head only.
"""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb

from fit import TARGETS, SEED, dedupe, partition, predict, sample_weights


def pack(rows, target, mobile):
    x = np.asarray([r['scene'] for r in rows], dtype=np.float64)
    y = np.asarray([r[target] for r in rows], dtype=np.float64)
    embeddings = np.stack([mobile[r['id']] for r in rows])
    return x, embeddings, y


def errors(rows, y, pred):
    authors = defaultdict(list)
    for row, err in zip(rows, abs(y-pred)):
        authors[row['author']].append(err)
    return np.stack([np.mean(err, axis=0) for err in authors.values()])


def compare(rows, branch, target, mobile):
    train, validation, test = [[r for r in rows if partition(r['author']) == k and target in r]
                               for k in ['train', 'validation', 'test']]
    weight = sample_weights(train)
    weight /= weight.mean()
    x, visual, y = pack(train, target, mobile)
    evaluation = validation + test
    z, vz, truth = pack(evaluation, target, mobile)
    baseline = np.array(branch['baseline'])
    scale = np.maximum(.5, baseline[:, 2]-baseline[:, 0])
    standard = (y-baseline[:, 1])/scale
    predictions = {
        'global': np.tile(baseline[:, 1], (len(z), 1)),
        'forest': np.vstack([predict(branch, row)[:, 1] for row in z])
    }
    features = StandardScaler().fit(x, sample_weight=weight)
    sx, sz = features.transform(x), features.transform(z)
    vectors = StandardScaler().fit(visual, sample_weight=weight)
    visual_x = vectors.transform(visual).clip(-5, 5)
    visual_z = vectors.transform(vz).clip(-5, 5)
    v_train = np.column_stack([sx, visual_x/np.sqrt(visual.shape[1]/x.shape[1])])
    v_eval = np.column_stack([sz, visual_z/np.sqrt(visual.shape[1]/x.shape[1])])
    for name, model, a, b in [
        ('ridge', Ridge(alpha=35), sx, sz),
        ('mobileRidge', Ridge(alpha=900), v_train, v_eval),
        ('extraTrees', ExtraTreesRegressor(n_estimators=80, min_samples_leaf=12, max_features=.85,
                                          n_jobs=2, random_state=SEED), x, z),
        ('mlp', MLPRegressor(hidden_layer_sizes=(48, 24), max_iter=450, batch_size=96,
                             alpha=1.5, learning_rate_init=.003, random_state=SEED, tol=.001,
                             n_iter_no_change=15), sx, sz)
    ]:
        fitted = model.fit(a, np.clip(standard, -5, 5), sample_weight=weight)
        predictions[name] = fitted.predict(b)*scale+baseline[:, 1]
    for name in ['histogram', 'lightGBM']:
        predictions[name] = []
        for j in range(y.shape[1]):
            if name == 'histogram':
                model = HistGradientBoostingRegressor(loss='absolute_error', max_leaf_nodes=9,
                    max_iter=72, min_samples_leaf=33, learning_rate=.065, l2_regularization=2.,
                    early_stopping=False, random_state=SEED)
            else:
                model = lgb.LGBMRegressor(objective='quantile', alpha=.5, n_estimators=84,
                    learning_rate=.055, num_leaves=9, min_child_samples=28, colsample_bytree=.85,
                    reg_lambda=1.2, random_state=SEED, n_jobs=2, verbosity=-1, deterministic=True,
                    force_col_wise=True)
            model.fit(x, y[:, j], sample_weight=weight)
            out = (model.booster_.predict(z, num_threads=2) if name == 'lightGBM' else model.predict(z))
            predictions[name].append(out)
        predictions[name] = np.stack(predictions[name], axis=1)
    predictions['deployed'] = predictions['forest'].copy()
    for j, name in enumerate(TARGETS[target]):
        if name not in branch['conditional']:
            predictions['deployed'][:, j] = predictions['global'][:, j]
    def measure(data, sl):
        err = {k: errors(data, truth[sl], forecast[sl]) for k, forecast in predictions.items()}
        denom = np.maximum(.001, err['global'].mean(0))
        result = {}
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(err['global']), (2000, len(err['global'])))
        for name, e in err.items():
            per_metric = 100*(1-e.mean(0)/denom)
            diff = (err['deployed']-e)/denom
            ci = np.percentile(diff.mean(1)[idx].mean(1)*100, [2.5, 97.5])
            result[name] = {
                'meanReduction': round(float(per_metric.mean()), 2),
                'vsDeployed95CI': np.round(ci, 2).tolist(),
                'MAE': dict(zip(TARGETS[target], np.round(e.mean(0), 3).tolist())),
                'reductions': dict(zip(TARGETS[target], np.round(per_metric, 2).tolist()))
            }
        return result
    result = {'validation': measure(validation, slice(0, len(validation)))}
    # Choose a single challenger for this family of targets on validation alone.
    eligible = {k: v for k, v in result['validation'].items() if k not in ['global', 'deployed']}
    result['challenger'] = max(eligible, key=lambda k: eligible[k]['meanReduction'])
    result['test'] = measure(test, slice(len(validation), None))
    return result


def main():
    p = argparse.ArgumentParser()
    for name in ('measurements', 'weights', 'embedding_cache', 'report'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    data = np.load(args.embedding_cache, allow_pickle=False)
    features = dict(zip(data['ids'], data['features'], strict=True))
    weights = json.loads(args.weights.read_text('utf8'))
    if weights['field'].get('kind') == 'histogram':
        raise ValueError('Expected the forest exported by fit.py. Use the upgrade.py model only for deployment.')
    rows = [json.loads(line) for line in args.measurements.read_text('utf8').splitlines()]
    rows = list(dedupe(r for r in rows if 'field' in r))
    if set(features) != {r['id'] for r in rows}:
        raise ValueError('Embedding set does not match observations')
    report = {'version': weights['version'], 'seed': SEED}
    for key in TARGETS:
        start = time.perf_counter()
        result = compare(rows, weights[key], key, features)
        report[key] = result
        print(key, 'validation pick', result['challenger'], 'seconds', round(time.perf_counter()-start, 1), flush=True)
        for name in ['validation', 'test']:
            print(name, {k: m['meanReduction'] for k, m in result[name].items()}, flush=True)
        print('test paired difference interval', result['test'][result['challenger']]['vsDeployed95CI'])
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
