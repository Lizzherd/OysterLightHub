"""Time an Odin XGBoost candidate on the training and validation authors only.

This is an experiment. It cannot modify the released scikit-learn weights.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import xgboost as xgb
import odin


def experiment(source, output, repeats=3, threads=4):
    import fit
    data = odin.read(source)
    train = [r for r in data if fit.partition(r['author']) == 'train']
    valid = [r for r in data if fit.partition(r['author']) == 'validation']
    if not train or not valid or set(r['author'] for r in train) & set(r['author'] for r in valid):
        raise ValueError("Expected disjoint authors")
    output.mkdir(exist_ok=True, parents=True)
    X, proxy = odin.sample(train, True)
    VX, offsets = odin.sample(valid, True)
    y = np.array([r['field'] for r in train]) - proxy
    weights = fit.sample_weights(train)
    weights /= weights.mean()
    params = dict(objective='reg:quantileerror', quantile_alpha=odin.QUANTILES,
                  grow_policy='lossguide', max_depth=6, max_leaves=8, min_child_weight=36,
                  tree_method='hist', learning_rate=.07, reg_lambda=2, seed=fit.SEED, nthread=threads)
    report = dict(version="1.4.0-rc.1", engine="xgboost", package=xgb.__version__, rounds=66,
                  train=fit.counts(train), validation=fit.counts(valid),
                  parameters=params, release=False, runs={})
    if not xgb.build_info().get('USE_CUDA'):
        raise RuntimeError('This XGBoost build has no CUDA support')

    def fit_all(device, warm=False):
        results, nets = [], []
        start = perf_counter()
        data = xgb.DMatrix(X, weight=weights, nthread=threads)
        test = xgb.DMatrix(VX, nthread=threads)
        for column in y.T[:1 if warm else len(odin.NAMES)]:
            data.set_label(column)
            model = xgb.train({**params,'device':device},data,num_boost_round=3 if warm else 66)
            actual = json.loads(model.save_config())['learner']['generic_param']['device']
            if actual.split(':')[0] != device:
                raise RuntimeError('Device fallback to '+actual)
            results.append(model.predict(test))
            nets.append(model)
        seconds = perf_counter() - start
        if warm:
            return
        pred = odin.clamp(np.stack(results, axis=1)+offsets[:,:,None])
        if not np.isfinite(pred).all():
            raise ArithmeticError('Invalid quantiles')
        run = report['runs'].setdefault(device, dict(device=actual, seconds=[]))
        run['seconds'].append(round(seconds,5))
        run['validation'] = odin.metrics(valid,pred)
        run['medianSeconds'] = median(run['seconds'])
        if len(run['seconds']) == 1:
            for name, net in zip(odin.NAMES,nets):
                net.save_model(output / (device+'-'+name+'.ubj'))
        print(actual, len(nets),'models',round(seconds,3),'s',run['validation']['mae'],flush=True)

    for device in ('cuda','cpu'):
        fit_all(device,True)
    for i in range(repeats):
        for device in (('cuda','cpu') if i%2==0 else ('cpu','cuda')):
            fit_all(device)
            odin.write(output/'experiment.json',report)
    reference = json.loads((odin.ASSETS/'odin.json').read_text(encoding='utf8'))
    ref = odin.metrics(valid,odin.triples(reference,valid))
    report['reference'] = dict(version=reference['version'],validation=ref)
    for run in report['runs'].values():
        for metric in ('mae','pinball'):
            delta = odin.reduce_mae(np.asarray(ref[metric]),np.asarray(run['validation'][metric]))
            run[metric+'GainPercent'] = odin.vector(delta)
    odin.write(output/'experiment.json',report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--repeats',type=int,choices=range(1,11),default=3)
    p.add_argument('--threads',type=int,choices=range(1,17),default=4)
    args = p.parse_args()
    experiment(args.source,args.output,args.repeats,args.threads)
