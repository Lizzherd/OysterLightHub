"""Train and audit the CPU-only indoor Phlegon confidence adapter.

Inputs are the read-only MIT-DMS46/v1 cache and the original mip2 ZIP files.
No base weights are loaded. Validation decides deployment before test scoring.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

# Set these before loading NumPy. The trainer never starts training workers.
for setting in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[setting] = '1'
import cv2 as cv
import numpy as np
from PIL import Image

cv.setNumThreads(1)
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / 'LightPaint' / 'training')]
from Apollo import phlegon as ph
from Apollo.labels import MATERIAL_KEYS
from material import LABELS

PROTOCOL = 'MIT-DMS46/v1'
VERSION = '1.0.0'
BUILDINGS = {
    'train': {'main': 196, 'elm': 174, 'willow': 148, 'kingston': 143,
              'summer': 60, 'fulkerson': 44, 'state': 34, 'memorial': 23},
    'validation': {'joy': 70, 'west': 63, 'marlborough': 30},
    'test': {'everett': 30},
}
POLICY = {
    'population': 'mapped interior pixels with old top p >= 0.35 and top ID != 9',
    'confidenceTarget': 'DMS46 original top ID matches mapped human label',
    'protectedIds': sorted(ph.PROTECTED),
    'minPixels': 4096, 'minCorrect': 128, 'minWrong': 128, 'minScenes': 20,
    'minBuildings': 3, 'l2': 128, 'slopeBounds': list(ph.SLOPE),
    'interceptBounds': list(ph.INTERCEPT), 'eceBins': 15, 'trustedAt': .80,
    'validationMinRelativeBrierGain': .02, 'validationMaxEceIncrease': 0.,
    'bootstrapDraws': 2000, 'seed': 743,
}
MAPPING = np.full(256, 255, np.uint8)
for original_id, key in LABELS.items():
    if key in MATERIAL_KEYS:
        MAPPING[original_id] = MATERIAL_KEYS.index(key) - 1


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
            + '\n').encode('utf8')


def replay(z, prefix, meta, key):
    """Independent reproduction of sample locations and human material targets."""
    seed = np.random.default_rng(int(key[:12], 16))
    dirs = seed.choice(25, 2, replace=False)
    w, h = 512, 342
    mask = z.read(prefix + 'materials_mip2.png')
    with Image.open(BytesIO(mask)) as im:
        check(im.mode == 'P' and im.size == (1500, 1000), 'Expected indexed MIT mip2')
        ids = MAPPING[np.asarray(im.resize((w, h), Image.Resampling.NEAREST))]
    for name in ('chrome', 'gray'):
        box = (meta.get(name) or {}).get('bounding_box')
        if box:
            x, y, a, b = (box[k] for k in ('x', 'y', 'w', 'h'))
            ids[max(0, int(y*h/4000)-4):int((y+b)*h/4000)+5,
                max(0, int(x*w/6000)-4):int((x+a)*w/6000)+5] = 255
    edge = np.ones((5, 5), np.uint8)
    stable = (ids != 255) & (cv.erode(ids, edge) == cv.dilate(ids, edge))
    loc = np.flatnonzero(stable)
    check(len(loc) > 0, 'No human target pixels')
    targets = np.hstack([ids.flat[seed.choice(loc, min(1536, len(loc)), replace=False)]
                          for _ in dirs])
    return dirs, targets, sha256(mask).digest()


def describe_index(cache, archives):
    """Verify all splits without estimating any validation or test quality."""
    records = {}
    digests = {}
    buildings = defaultdict(Counter)
    building_split = {}
    images, labels, sampled = set(), set(), set()
    for archive in ('train', 'test'):
        with ZipFile(archives / (archive + '.zip')) as z:
            names = sorted(p[:-9] for p in z.namelist() if p.endswith('/meta.json'))
            for prefix in names:
                key = sha256((PROTOCOL + prefix).encode()).hexdigest()
                check(key not in records, 'Duplicate scene ID across archives')
                meta = json.loads(z.read(prefix + 'meta.json'))
                b = meta['building']
                split = 'validation' if archive == 'train' and b in BUILDINGS['validation'] else archive
                check(building_split.setdefault(b, split) == split, 'Building shared across splits')
                check(b in BUILDINGS[split], 'Unknown building or split')
                buildings[split][b] += 1
                for direction in range(25):
                    info = z.getinfo(prefix + f'dir_{direction}_mip2.jpg')
                    signature = (info.CRC, info.file_size)
                    check(signature not in images, 'Duplicate frame size/CRC, inspect archives')
                    images.add(signature)
                dirs, targets, mask_hash = replay(z, prefix, meta, key)
                check(mask_hash not in labels, 'Duplicate annotation')
                labels.add(mask_hash)
                for direction in dirs:
                    digest = sha256(z.read(prefix + f'dir_{direction}_mip2.jpg')).digest()
                    check(digest not in sampled, 'Duplicate sampled lighting frame')
                    sampled.add(digest)
                records[key] = (split, b, dirs, targets)
    check(dict(buildings) == BUILDINGS, 'Incorrect scenes per building')
    check(set(records) == {p.stem for p in cache.glob('*.npz')}, 'Cache and MIT scenes disagree')
    views = set()
    split_hash = {s: sha256() for s in BUILDINGS}
    for key in sorted(records):
        split, b, dirs, expected = records[key]
        path = cache / (key + '.npz')
        raw = path.read_bytes()
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            check(str(z['protocol']) == PROTOCOL and str(z['split']) == split and
                  str(z['building']) == b and np.array_equal(z['directions'], dirs),
                  'Incompatible cached frame metadata')
            x, y = z['x'], z['y']
            check(y.dtype == np.uint8 and np.array_equal(y, expected),
                  'Labels differ from deterministic MIT mask replay')
            check(x.shape == (len(y), 46) and x.dtype == np.float16 and np.isfinite(x).all(),
                  'Bad DMS46 logits')
            for a in np.split(x, 2):
                signature = sha256(a.tobytes()).digest()
                check(signature not in views, 'Repeated cached prediction view')
                views.add(signature)
            digests[key] = sha256(raw).digest()
            stamp = split_hash[split]
            stamp.update(encode([key, b, dirs.tolist()]))
            stamp.update(x.tobytes())
            stamp.update(y.tobytes())
        records[key] = (split, b)
    report = {
        'protocol': PROTOCOL, 'scenes': len(records), 'buildingScenes': BUILDINGS,
        'distinctBuildings': len(building_split), 'uniqueAllFrameSizeCrcPairs': len(images),
        'uniqueSampledFrameSha256': len(sampled), 'uniqueMaskSha256': len(labels),
        'uniqueCachedViewSha256': len(views), 'allTargetsReplayed': True,
        'contentSha256': {s: h.hexdigest() for s, h in split_hash.items()},
    }
    return records, digests, report


def top_scores(x):
    """Cache logits are float16. Perform top-1 and softmax in float32."""
    scores = x.astype(np.float32)
    ids = scores.argmax(1).astype(np.uint8) + 1
    scores -= scores.max(1, keepdims=True)
    np.exp(scores, out=scores)
    return ids, 1 / scores.sum(1)


def accepted(ids, scores):
    return (ids != 9) & (scores >= ph.FLOOR)


def load_split(cache, index, split):
    records, digests, _ = index
    batches, buildings = [], []
    for key in sorted(records):
        part, building = records[key]
        if part != split:
            continue
        raw = (cache / (key + '.npz')).read_bytes()
        check(sha256(raw).digest() == digests[key], 'Cache changed during training')
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            ids, confidence = top_scores(z['x'])
            correct = ids == (z['y'] + 1)
        scene = np.full(len(ids), len(buildings), np.int32)
        buildings.append(building)
        batches.append((ids, confidence, correct, scene))
    return (*[np.concatenate(a) for a in zip(*batches)], np.array(buildings))

def solve(scores, correct):
    """Box-constrained logistic regression with an identity-centred L2 penalty."""
    x = ph.logit(scores)
    y = correct.astype(np.float64)
    initial = np.array([1., 0.])
    low, high = np.array([ph.SLOPE, ph.INTERCEPT]).T
    lam = POLICY['l2']

    def loss(t):
        z = t[0]*x + t[1]
        return np.sum(np.logaddexp(0., z) - y*z) + .5*lam*np.sum((t-initial)**2)

    coef = initial.copy()
    objective = loss(coef)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(coef[0]*x + coef[1])))
        diff, var = mu-y, mu*(1-mu)
        grad = np.array([x @ diff, diff.sum()]) + lam*(coef-initial)
        free = ~(((coef == low) & (grad > 0)) | ((coef == high) & (grad < 0)))
        if not free.any() or max(abs(grad[free])) <= 1e-8 * len(y):
            break
        off = x @ var
        hess = np.array([[(x*x) @ var + lam, off], [off, var.sum() + lam]])
        step = np.zeros(2)
        step[free] = np.linalg.solve(hess[np.ix_(free, free)], grad[free])
        for power in range(26):
            trial = np.clip(coef - step / (2**power), low, high)
            changed = loss(trial)
            if changed <= objective:
                break
        if changed > objective or max(abs(coef-trial)) < 1e-10:
            break
        coef, objective = trial, changed
    check(np.isfinite(coef).all() and objective <= loss(initial), 'Invalid calibration fit')
    return [round(float(v), 10) for v in coef]


def train(data, digest):
    ids, p, right, scenes, buildings = data
    retained = accepted(ids, p)
    rows, terms = {}, []
    for i, key in enumerate(MATERIAL_KEYS[1:], start=1):
        select = retained & (ids == i)
        n = int(select.sum())
        yes = int(right[select].sum())
        seen = np.unique(scenes[select])
        eligible = (i not in ph.PROTECTED and n >= POLICY['minPixels']
                    and yes >= POLICY['minCorrect'] and n-yes >= POLICY['minWrong']
                    and len(seen) >= POLICY['minScenes']
                    and len(set(buildings[seen])) >= POLICY['minBuildings'])
        rows[key] = {'id': i, 'predictions': n, 'correct': yes, 'scenes': len(seen),
                     'buildings': len(set(buildings[seen])), 'fitted': eligible}
        if eligible:
            a, b = solve(p[select], right[select])
            terms.append({'id': i, 'key': key, 'slope': a, 'intercept': b})
    model = {
        'format': ph.SCHEMA, 'version': VERSION, 'scope': 'indoor-background',
        'dmsSha256': ph.DMS_SHA256, 'labelSha256': ph.LABEL_SHA256,
        'rawFloor': ph.FLOOR, 'epsilon': ph.EPS, 'classes': terms,
        'trainingContentSha256': digest,
    }
    report = {'sampledPixels': len(p), 'acceptedPixels': int(retained.sum()),
              'fittedPixels': sum(r['predictions'] for r in rows.values() if r['fitted']),
              'fittedClasses': len(terms), 'classes': rows}
    return model, report


def ratio(n, total):
    return float(n/total) if total else None


def metrics(p, right, include_bins=False):
    """Equal-width bins [i/K,(i+1)/K), with 1 included in the last bin."""
    p = p.astype(np.float64, copy=False)
    n = len(right)
    check(n > 0, 'No measurable pixels')
    k = POLICY['eceBins']
    bin_id = np.minimum((p * k).astype(np.int32), k-1)
    count = np.bincount(bin_id, minlength=k)
    actual = np.bincount(bin_id, weights=right, minlength=k)
    expected = np.bincount(bin_id, weights=p, minlength=k)
    trusted = p >= POLICY['trustedAt']
    size = int(trusted.sum())
    out = {
        'brier': float(np.mean((p-right)**2)),
        'ece': float(np.sum(np.abs(actual-expected))/n),
        'meanScore': float(p.mean()), 'trustedPixels': size,
        'trustedCoverage': size/n, 'trustedAccuracy': ratio(right[trusted].sum(), size),
    }
    if include_bins:
        out['reliability'] = [
            {'n': int(c), 'accuracy': ratio(a, c), 'meanScore': ratio(e, c)}
            for c, a, e in zip(count, actual, expected)]
    return out


def compare(p, q, right, detailed=False):
    raw, cal = [metrics(v, right, detailed) for v in (p, q)]
    return {'pixels': len(p), 'top1Accuracy': float(right.mean()),
            'baseline': raw, 'candidate': cal,
            'relativeBrierGain': ratio(raw['brier']-cal['brier'], raw['brier']),
            'eceChange': cal['ece']-raw['ece']}


def decide(val):
    gain = val['relativeBrierGain']
    return bool(gain is not None and gain >= POLICY['validationMinRelativeBrierGain']
                and val['eceChange'] <= POLICY['validationMaxEceIncrease'])


def matched_coverage(p, q, right):
    """Post hoc ranking diagnostic. It never participates in model selection."""
    trusted = q >= POLICY['trustedAt']
    n = int(trusted.sum())
    baseline = np.argsort(-p, kind='stable')[:n]
    return {
        'pixels': n, 'coverage': ratio(n, len(p)),
        'baselineTopNAccuracy': ratio(right[baseline].sum(), n),
        'candidateAccuracy': ratio(right[trusted].sum(), n),
        'differenceCorrectPixels': int(right[trusted].sum()) - int(right[baseline].sum()),
    }


def scene_uncertainty(p, q, right, scenes):
    """Resample whole scenes, keeping paired light views and their pixels together."""
    s = np.unique(scenes)
    errors = np.stack([np.bincount(scenes, weights=(u.astype(float)-right)**2)[s]
                       for u in (p, q)])
    rng = np.random.default_rng(POLICY['seed'])
    idx = rng.integers(0, len(s), (POLICY['bootstrapDraws'], len(s)))
    before, after = errors[:, idx].sum(2)
    valid = before > 0
    if not valid.any():
        return None
    return np.percentile(1-after[valid]/before[valid], [2.5, 97.5]).tolist()


def evaluate(data, table):
    ids, p, right, scenes, buildings = data
    keep = accepted(ids, p)
    # Mimic inference's original unknown gate. Neither the gate nor the winning
    # IDs are recomputed after calibration.
    gated = np.where(keep, ids, 0).astype(np.uint8)
    q = ph.apply_table(gated, p, table)
    active = table[gated, 0] != 0
    check(np.array_equal(p[~active], q[~active]), 'Score changed outside eligible classes')
    stats = {
        'allMappedPixels': compare(p, q, right),
        'accepted': compare(p[keep], q[keep], right[keep], True),
        'postHocMatchedCoverage': matched_coverage(p[keep], q[keep], right[keep]),
        'calibratedPixels': int(active.sum()),
        'relativeBrierGainSceneBootstrap95': scene_uncertainty(
            p[keep], q[keep], right[keep], scenes[keep]),
        'buildings': {}, 'classes': {},
    }
    for b in sorted(set(buildings)):
        row = keep & (buildings == b)[scenes]
        stats['buildings'][str(b)] = compare(p[row], q[row], right[row])
    for i in np.flatnonzero(table[:, 0]):
        row = keep & (ids == i)
        if row.any():
            stats['classes'][MATERIAL_KEYS[i]] = compare(p[row], q[row], right[row])
    return stats


def summary(label, val):
    def fmt(m):
        x = val[m]
        return ('Brier %.6f ECE %.6f coverage %.5f accuracy %s' % (
            x['brier'], x['ece'], x['trustedCoverage'],
            'n/a' if not x['trustedPixels'] else f"{x['trustedAccuracy']:.5f}"))
    print(label, val['pixels'], 'raw', fmt('baseline'), 'candidate', fmt('candidate'), flush=True)


def run(cache, archives):
    index = describe_index(cache, archives)
    print('Cache and original label replay passed:', index[2]['scenes'], 'scenes', flush=True)
    model, train_stats = train(load_split(cache, index, 'train'), index[2]['contentSha256']['train'])
    frozen = encode(model)
    table = ph.compile_adapter(json.loads(frozen))
    print('Training:', train_stats['fittedClasses'], 'classes,', train_stats['fittedPixels'],
          'fitted pixels. Frozen candidate', sha256(frozen).hexdigest(), flush=True)
    validation = evaluate(load_split(cache, index, 'validation'), table)
    passed = decide(validation['accepted'])
    summary('Validation', validation['accepted'])
    print('Decision frozen before test:', 'accept' if passed else 'retain base', flush=True)
    test = evaluate(load_split(cache, index, 'test'), table)
    summary('Test', test['accepted'])
    report = {
        'format': 'OysterLightLab/Apollo/PhlegonValidation/1', 'version': VERSION,
        'audit': index[2], 'policy': POLICY, 'training': train_stats,
        'candidateSha256': sha256(frozen).hexdigest(), 'adopted': passed,
        'validation': validation, 'test': test,
    }
    return frozen, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('archives', type=Path)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--publish', action='store_true', help='Publish report and eligible weights')
    flags.add_argument('--check', action='store_true', help='Reproduce report and weights without writing')
    args = parser.parse_args()
    cache, archives = args.cache.resolve(strict=True), args.archives.resolve(strict=True)
    weights, report = run(cache, archives)
    result = encode(report)
    lab = cache.parent / 'phlegon-lab'
    model_file, report_file = lab / 'phlegon-adapter.json', lab / 'phlegon-validation.json'
    public_report = HERE / 'phlegon-validation.json'
    if args.check:
        reference = ph.ASSET if report['adopted'] else model_file
        check(reference.read_bytes() == weights, 'Candidate weights differ')
        check(public_report.read_bytes() == result, 'Validation report differs')
        if report['adopted']:
            check(ph.available(), 'Deployment rejects the reproduced adapter')
        print('Reproduced candidate and report byte for byte.')
        return
    lab.mkdir(exist_ok=True)
    model_file.write_bytes(weights)
    report_file.write_bytes(result)
    if args.publish:
        if report['adopted']:
            ph.ASSET.write_bytes(weights)
        public_report.write_bytes(result)
        print('Report published. Weight deployment:', report['adopted'])


if __name__ == '__main__':
    main()
