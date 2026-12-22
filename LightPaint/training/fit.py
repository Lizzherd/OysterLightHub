"""Fit portable lighting statistics from local measurements; keep pixels and IDs private."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

FORMAT = "OysterLightLab/PortraitLight/1"
SEED = 743
FEATURES = ['q05', 'q25', 'q50', 'q75', 'q95', 'q99', 'center', 'border',
            'topBottom', 'sideGap', 'redBlue', 'chroma', 'chroma90', 'colorSpread']
TARGETS = {
    'field': ['highlightSpan', 'brightPercent', 'warmSplit', 'shadowChroma', 'sideHighlights', 'verticalHighlights', 'localContrast'],
    'light': ['cheekGap', 'eyeContrast', 'edgeRange', 'sideDifference', 'faceWarmth', 'edgeColorDifference', 'faceSeparation', 'cheekReserve']
}


def dedupe(rows):
    """Hamming threshold on 64-bit difference hashes, including mirrored copies."""
    # With <= 4 changed bits, at least one of five nonoverlapping blocks
    # matches exactly. Always check full hashes before rejecting a candidate.
    blocks = [(0, 0xfff), (12, 0x1fff), (25, 0x1fff), (38, 0x1fff), (51, 0x1fff)]
    index = defaultdict(set)
    def keys(code):
        return ((pos, (code >> pos) & mask) for pos, mask in blocks)
    def matches(code):
        return any((code ^ h).bit_count() <= 4
                   for k in keys(code) for h in index.get(k, ()))
    seen = set()
    for sample in rows:
        if sample['bytesHash'] in seen:
            continue
        code, mirror = int(sample['hash'], 16), int(sample['mirror'], 16)
        if matches(code) or matches(mirror):
            continue
        # Equal neighbouring pixels break reflection symmetry in dHash.
        # Store both orientations, even if the current input looks symmetric.
        for h in {code, mirror}:
            for k in keys(h):
                index[k].add(h)
        seen.add(sample['bytesHash'])
        yield sample


def partition(author):
    bucket = int(hashlib.sha256(('portrait-v1/'+author).encode()).hexdigest()[:8], 16) % 100
    return 'test' if bucket < 20 else ('validation' if bucket < 35 else 'train')


def weighted_quantile(y, weights, qs=(.25, .5, .75)):
    result = []
    for col in y.T:
        order = np.argsort(col)
        w = weights[order]
        result.append(np.interp(qs, (np.cumsum(w)-.5*w)/w.sum(), col[order]))
    return np.array(result)


def interest(r):
    # Not an approval rate. Absolute visible likes are only compared within their source.
    return np.log1p(r['interest']) if not r.get('views') else (r['interest']+25)/(r['views']+500)


def sample_weights(rows):
    scores = defaultdict(list)
    post = Counter(x['work'] for x in rows)
    author = Counter(x['author'] for x in rows)
    seen = set()
    for r in rows:
        if r['work'] not in seen:
            scores[r['source']].append(interest(r))
            seen.add(r['work'])
    ranks = {k: np.sort(v) for k, v in scores.items()}
    def weight(r):
        src = ranks[r['source']]
        q = .5 if len(src) < 10 else np.searchsorted(src, interest(r))/len(src)
        return (.75+.50*q)/np.sqrt(post[r['work']]*max(1, author[r['author']]/12))
    return np.array([weight(r) for r in rows])


def fit(rows, target):
    x = np.asarray([r['scene'] for r in rows])
    y = np.asarray([r[target] for r in rows])
    w = sample_weights(rows)
    # Robust standardization keeps a wide-valued target from dominating split selection.
    baseline = weighted_quantile(y, w)
    scaled = (y-baseline[:, 1])/np.maximum(.5, baseline[:, 2]-baseline[:, 0])
    split = RandomForestRegressor(
        n_estimators=20, max_features=.70, min_samples_leaf=max(18, min(52, len(rows)//40)),
        max_depth=7, random_state=SEED, n_jobs=1
    ).fit(x, np.clip(scaled, -4, 4), sample_weight=w)
    trees = []
    # Ship numeric split thresholds and weighted quartiles only; no pickles / examples.
    for reg in split.estimators_:
        t, leaves = reg.tree_, reg.apply(x)
        nodes = []
        for i in range(t.node_count):
            if t.children_left[i] < 0:
                inside = leaves == i
                quantiles = weighted_quantile(y[inside], w[inside])
                nodes.append(np.round(quantiles, 3).ravel().tolist())
            else:
                nodes.append([int(t.feature[i]), round(float(t.threshold[i]), 4),
                              int(t.children_left[i]), int(t.children_right[i])])
        trees.append(nodes)
    return {'targets': TARGETS[target], 'trees': trees, 'baseline': np.round(baseline, 3).tolist()}


def tree_output(tree, scene):
    i = 0
    while isinstance(tree[i], list) and len(tree[i]) == 4:
        feature, threshold, left, right = tree[i]
        i = left if scene[feature] <= threshold else right
    return tree[i]


def predict(branch, scene, *, deployed=False):
    if branch.get('kind') == 'histogram':
        values = []
        for triple, limits in zip(branch['models'], branch['limits'], strict=True):
            lo, med, hi = [max(limits[0], min(limits[1], model['base'] +
                               sum(tree_output(t, scene) for t in model['trees']))) for model in triple]
            values.append([min(lo, med), med, max(med, hi)])
        est = np.asarray(values, dtype=float)
    else:
        est = np.mean([tree_output(tree, scene) for tree in branch['trees']], axis=0).reshape((-1, 3))
    if deployed:
        for i, key in enumerate(branch['targets']):
            if key not in branch['conditional']:
                est[i] = branch['baseline'][i]
    return est


def evaluate(rows, branch, target, *, deployed=False):
    y = np.asarray([r[target] for r in rows])
    forecasts = np.array([predict(branch, r['scene'], deployed=deployed) for r in rows])
    baseline = np.array(branch['baseline'])[:, 1]
    metrics = {}
    # Each author's mean absolute error has equal weight, regardless of portfolio size.
    authors, index = np.unique([r['author'] for r in rows], return_inverse=True)
    def mae(predicted):
        errors = np.abs(y - predicted)
        return np.mean([errors[index == i].mean(0) for i in range(len(authors))], 0)
    base, model = mae(baseline), mae(forecasts[:, :, 1])
    for j, name in enumerate(TARGETS[target]):
        coverage = np.mean((y[:, j] >= forecasts[:, j, 0]) & (y[:, j] <= forecasts[:, j, 2]))
        metrics[name] = {
            'globalMAE': round(float(base[j]), 3), 'learnedMAE': round(float(model[j]), 3),
            'reductionPercent': round(float(100*(base[j]-model[j])/max(.001, base[j])), 2),
            'bandCoverage': round(float(coverage), 4)
        }
    return metrics


def counts(rows):
    return {'images': len(rows), 'works': len({r['work'] for r in rows}),
            'authors': len({r['author'] for r in rows}), 'sources': dict(Counter(r['source'] for r in rows))}


def build(observations, version):
    if not observations or any(r.get('format') != 'OysterLightLab/Observations/1' for r in observations):
        raise ValueError('Unrecognized observations')
    if len({r['id'] for r in observations}) != len(observations):
        raise ValueError('Duplicate observation ID')
    eligible = [r for r in observations if not r.get('excluded')]
    rows = list(dedupe(eligible))
    authors = {}
    for r in rows:
        if not r['author'] or authors.setdefault(r['work'], r['author']) != r['author']:
            raise ValueError('All images from a work must share an author group')
        if len(r['scene']) != len(FEATURES) or not np.isfinite(r['scene']).all():
            raise ValueError('Invalid scene observations')
    model = {'format': FORMAT, 'name': 'Yggdrasil', 'version': version, 'features': FEATURES}
    scores = {'input': counts(observations), 'excluded': dict(Counter(r['excluded'] for r in observations if 'excluded' in r)),
              'duplicates': len(eligible)-len(rows), 'accepted': counts(rows)}
    for target in TARGETS:
        groups = {k: [r for r in rows if target in r and partition(r['author']) == k]
                  for k in ['train', 'validation', 'test']}
        if min(len(g) for g in groups.values()) < 35 or min(counts(g)['authors'] for g in groups.values()) < 4:
            raise ValueError('Not enough independent authors for '+target)
        train = groups['train']
        branch = fit(train, target)
        validation = evaluate(groups['validation'], branch, target)
        # Freeze the choice BEFORE opening the held-out test partition.
        branch['conditional'] = [name for name, m in validation.items() if m['reductionPercent'] >= 3.]
        branch['count'] = len(train)
        model[target] = branch
        scores[target] = {'splits': {k: counts(g) for k, g in groups.items()},
                          'validation': validation, 'test': evaluate(groups['test'], branch, target)}
        if target == 'field':
            x = np.array([r['scene'] for r in train])
            model['bounds'] = np.percentile(x, [1, 99], axis=0).round(2).tolist()
    return model, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('observations', type=Path)
    parser.add_argument('outdir', type=Path)
    parser.add_argument('--version', default='1.0.0')
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.observations.read_text('utf8').splitlines() if s.strip()]
    model, scores = build(rows, args.version)
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, obj in [('portrait-model', model), ('portrait-validation', scores)]:
        opts = {'separators': (',', ':')} if obj is model else {'indent': 2}
        (args.outdir/(name+'.json')).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, **opts)+'\n', encoding='utf8')
    print('Accepted', scores['accepted'])
    for key in TARGETS:
        print(key, scores[key]['splits']['train']['images'], model[key]['conditional'])
        print({k: v['reductionPercent'] for k, v in scores[key]['test'].items()})


if __name__ == '__main__':
    main()
