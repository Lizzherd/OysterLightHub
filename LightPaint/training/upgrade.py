"""Export a compact, numeric-only lighting prior. No training image leaves this process."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from fit import SEED, TARGETS, build, counts, dedupe, evaluate, partition, predict, sample_weights, tree_output

# R-B can span [-255, 255]; the split between bright and dark regions can be twice that.
LIMITS = [[0, 255], [0, 100], [-510, 510], [0, 255], [0, 255], [-255, 255], [0, 255]]


def fit_booster(x, y, weights, q):
    return HistGradientBoostingRegressor(
        loss='absolute_error' if q == .5 else 'quantile', quantile=None if q == .5 else q,
        max_leaf_nodes=9, max_iter=72, min_samples_leaf=33, learning_rate=.065,
        l2_regularization=2., early_stopping=False, random_state=SEED
    ).fit(x, y, sample_weight=weights)


def export_booster(model, check_x):
    # This is the only version-specific bridge. Check the exported values on every
    # row against sklearn before writing a candidate. No missing / categorical inputs.
    trees = []
    for stage in model._predictors:
        tree, = stage
        nodes = []
        for node in tree.nodes:
            if node['is_leaf']:
                nodes.append(round(float(node['value']), 10))
            else:
                if node['is_categorical']:
                    raise ValueError('Only numeric splits are supported')
                nodes.append([int(node['feature_idx']), float(node['num_threshold']),
                              int(node['left']), int(node['right'])])
        trees.append(nodes)
    base = float(model._baseline_prediction[0, 0])
    actual = [base + sum(tree_output(t, scene) for t in trees) for scene in check_x]
    diff = float(np.max(np.abs(model.predict(check_x)-actual)))
    if not np.isfinite(diff) or diff > 1e-6:
        raise ValueError(f'Tree export differs from sklearn by {diff}')
    return {'base': base, 'trees': trees}, diff


def train_head(rows, check, old):
    x = np.asarray([r['scene'] for r in rows])
    y = np.asarray([r['field'] for r in rows])
    check_x = np.asarray([r['scene'] for r in check])
    weights = sample_weights(rows)
    weights /= weights.mean()
    models, errors = [], []
    for col in y.T:
        triple = []
        for q in (.25, .5, .75):
            estimator = fit_booster(x, col, weights, q)
            data, diff = export_booster(estimator, check_x)
            triple.append(data)
            errors.append(diff)
        models.append(triple)
    return {'kind': 'histogram', 'models': models, 'limits': LIMITS, 'targets': old['targets'],
            'baseline': old['baseline'], 'count': len(rows)}, max(errors)


def average(metrics):
    return round(float(np.mean([m['reductionPercent'] for m in metrics.values()])), 2)


def side_evidence(train):
    # Cheeks vs. a narrow band at each side of the head. These patches can contain
    # hair, props, background or another light. Never infer a lamp from them alone.
    rows = [r for r in train if 'light' in r]
    def count(key):
        defined = [r[key] for r in rows if type(r.get(key)) is bool]
        return {'true': sum(defined), 'measured': len(defined)}
    return {'directionAgreement': count('directionAgreement'), 'edgeOpposed': count('edgeOpposed')}


def read_data(path):
    rows = [json.loads(r) for r in path.read_text('utf-8-sig').splitlines() if r.strip()]
    return [r for r in rows if 'field' in r and not r.get('excluded')]


def verify_holdout(all_rows, additional):
    if {r['author'] for r in all_rows} & {r['author'] for r in additional}:
        raise ValueError('External evaluation contains authors already in the main dataset')
    ids = {r['id'] for r in all_rows}
    if ids & {r['id'] for r in additional}:
        raise ValueError('External evaluation contains IDs already in the main dataset')
    return [r for r in dedupe(all_rows + additional) if r['id'] not in ids]


def check_vectors(model):
    # Synthetic inputs, never a recorded photograph's feature vector.
    rng = np.random.default_rng(SEED)
    records = []
    for i in range(20):
        features = np.rint(rng.uniform(*model['bounds'])).astype(int)
        features[:6].sort()
        scene = features.tolist()
        values = {target: predict(model[target], scene, deployed=True).round(7).tolist()
                  for target in TARGETS}
        records.append({'scene': scene, **values})
    return {'version': model['version'], 'samples': records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('observations', type=Path)
    p.add_argument('outdir', type=Path)
    p.add_argument('--external', type=Path)
    p.add_argument('--version', default='1.1.0')
    args = p.parse_args()
    observations = read_data(args.observations)
    model, forest_report = build(observations, args.version)
    rows = list(dedupe(observations))
    groups = {name: [r for r in rows if partition(r['author']) == name]
              for name in ('train', 'validation', 'test')}
    old = model['field']
    candidate, diff = train_head(groups['train'], rows, old)
    # No tuning on the test partition. Predictions there were only used for
    # a numeric round trip above. The trained forest remains the face branch.
    validation = evaluate(groups['validation'], candidate, 'field')
    candidate['conditional'] = [k for k, m in validation.items() if m['reductionPercent'] >= 3.]
    old_score = average(evaluate(groups['validation'], old, 'field', deployed=True))
    new_score = average(evaluate(groups['validation'], candidate, 'field', deployed=True))
    if new_score <= old_score:
        raise ValueError('Keep the forest: validation does not favor the histogram candidate')
    model['field'] = candidate
    model['sideEvidence'] = side_evidence(groups['train'])
    report = {'version': args.version, 'accepted': counts(rows), 'maxExportError': diff,
              'sideEvidence': model['sideEvidence'],
              'selection': {'oldValidation': old_score, 'newValidation': new_score,
                            'field': validation, 'light': forest_report['light']['validation']}}
    if args.external:
        groups['external'] = verify_holdout(rows, read_data(args.external))
        if counts(groups['external'])['authors'] < 4:
            raise ValueError('Insufficient external authors')
    for target in TARGETS:
        parts = {name: [r for r in group if target in r] for name, group in groups.items()}
        report[target] = branch = {'conditional': model[target]['conditional'],
                                   'splits': {k: counts(g) for k, g in parts.items()}}
        for name, group in parts.items():
            if name == 'train' or not group:
                continue
            scores = evaluate(group, model[target], target, deployed=True)
            branch[name] = scores
            branch[name+'MeanReduction'] = average(scores)
            if target == 'field':
                before = evaluate(group, old, target, deployed=True)
                branch[name+'ForestMeanReduction'] = average(before)
            print(target, name, counts(group), average(scores), flush=True)
    args.outdir.mkdir(exist_ok=True, parents=True)
    for stem, item in [('portrait-model', model), ('portrait-validation', report),
                       ('portrait-vectors', check_vectors(model))]:
        opts = {'separators': (',', ':')} if item is model else {'indent': 2}
        dest = args.outdir/(stem+'.json')
        dest.write_text(json.dumps(item, ensure_ascii=False, allow_nan=False, **opts)+'\n', encoding='utf8')
    print('Max export error:', diff)


if __name__ == '__main__':
    main()
