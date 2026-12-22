"""Find visually repeated photographs, including mirrored crops, for manual review.

This local audit writes a candidate report, never modifies the input manifests.
Keep that report private. The test is approximate and uses scene texture only.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json

import cv2 as cv
import numpy as np


def image(base, row):
    path = (base / row['file']).resolve(strict=True)
    if not path.is_relative_to(base):
        raise ValueError('Image outside manifest directory')
    im = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    if im is None:
        raise ValueError('Unreadable image')
    if 'crop' in row:
        x, y, x2, y2 = row['crop']
        h, w = im.shape[:2]
        im = im[round(y*h):round(y2*h), round(x*w):round(x2*w)]
    return np.ascontiguousarray(np.rot90(im, row.get('quarterTurns', 0)))


def describe(pair):
    x = cv.cvtColor(image(*pair), cv.COLOR_BGR2GRAY)
    s = min(1., 320/max(x.shape))
    if s < 1:
        x = cv.resize(x, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    _, f = cv.SIFT_create(nfeatures=72).detectAndCompute(x, None)
    if f is None:
        f = np.empty((0, 128), np.float32)
    return (np.sqrt(f/np.maximum(f.sum(1, keepdims=True), 1)),
            cv.resize(x, (22, 22), interpolation=cv.INTER_AREA))


def candidates(data):
    desc = np.vstack([p[0] for p in data])
    owner = np.repeat(np.arange(len(data)), [len(p[0]) for p in data])
    pairs = set()
    if len(desc) >= 3:
        index = cv.flann_Index(desc, dict(algorithm=1, trees=3))
        for mirror in (False, True):
            votes = Counter()
            for start in range(0, len(desc), 8192):
                t = desc[start:start+8192]
                if mirror:
                    # Reverse rows and orientation bins in SIFT's canonical frame.
                    t = np.ascontiguousarray(t.reshape(-1, 4, 4, 8)[:, ::-1, :][:, :, :, [0,7,6,5,4,3,2,1]].reshape(-1, 128))
                nn, dist = index.knnSearch(t, 3, params=dict(checks=24))
                a = owner[start:start+len(t)]
                j = 0 if mirror else 1
                b = owner[nn[:, j]]
                valid = (a != b) & (dist[:, j] < (0.77**2)*dist[:, j+1])
                votes.update(zip(a[valid].tolist(), b[valid].tolist()))
            pairs.update((max(i,j), min(i,j), mirror) for (i,j), v in votes.items() if v >= 5)
        index.release()
    x = np.stack([p[1] for p in data]).astype(np.float32)
    x -= x.mean((1,2), keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=(1,2), keepdims=True), 1e-4)
    for mirror, v in [(False, x), (True, x[:, :, ::-1])]:
        u, w = x.reshape(len(x), -1), v.reshape(len(x), -1).T.copy()
        for k in range(0, len(x), 160):
            a, b = np.nonzero(u[k:k+160] @ w > .87)
            pairs.update((i+k, j, mirror) for i,j in zip(a.tolist(), b.tolist()) if i+k > j)
    return sorted(pairs)


def compare(a, b):
    sift = cv.SIFT_create(nfeatures=550)
    ka, fa = sift.detectAndCompute(cv.cvtColor(a, cv.COLOR_BGR2GRAY), None)
    kb, fb = sift.detectAndCompute(cv.cvtColor(b, cv.COLOR_BGR2GRAY), None)
    if fa is None or fb is None or len(fb) < 2:
        return
    good = [u for u,v in cv.BFMatcher().knnMatch(fa, fb, k=2) if u.distance < .68*v.distance]
    if len(good) < 12:
        return
    p = np.array([ka[u.queryIdx].pt for u in good], np.float32)
    q = np.array([kb[u.trainIdx].pt for u in good], np.float32)
    transform, mask = cv.estimateAffinePartial2D(p, q, method=cv.RANSAC, ransacReprojThreshold=3.)
    if transform is None:
        return
    n = int(mask.sum())
    ratio = n/len(good)
    if n < 12 or ratio < .32:
        return
    h, w = b.shape[:2]
    valid = cv.warpAffine(np.full(a.shape[:2], 255, np.uint8), transform, (w,h)) == 255
    overlap = float(valid.mean())
    if overlap < .30:
        return
    span = cv.contourArea(cv.convexHull(q[mask[:,0] > 0]))/valid.sum()
    u = cv.warpAffine(a, transform, (w,h))[valid].astype(np.float32)
    v = b[valid].astype(np.float32)
    err = float(np.abs(u-v).mean())
    corr = float(np.corrcoef(u.ravel(), v.ravel())[0,1])
    high = n >= 22 and ratio >= .60 and overlap >= .45 and span >= .12 and corr >= .955 and err <= 9
    review = n >= 26 and ratio >= .48 and span >= .08 and corr >= .85 and err <= 19
    if high or review:
        return dict(level='high' if high else 'review', inliers=n, ratio=round(ratio,3),
                    span=round(float(span),3), overlap=round(overlap,3), correlation=round(corr,4),
                    meanAbsoluteError=round(err,2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    p.add_argument('manifests', type=Path, nargs='+', help='Preferred images first, one or more manifests')
    p.add_argument('--jobs', type=int, default=3)
    args = p.parse_args()
    cv.setNumThreads(1)
    cv.setRNGSeed(743)
    files = []
    for path in args.manifests:
        if args.report.resolve() == path.resolve():
            p.error('Output and input paths must differ')
        files.extend((path.resolve().parent, json.loads(line)) for line in path.read_text('utf-8-sig').splitlines() if line.strip())
    if not files or len({f['id'] for _,f in files}) != len(files):
        p.error('Nonempty manifests with globally unique IDs required')

    def check(pair):
        i, j, mirror = pair
        a, b = image(*files[i]), image(*files[j])
        stats = compare(cv.flip(a, 1) if mirror else a, b)
        if stats:
            return dict(later=files[i][1]['id'], earlier=files[j][1]['id'], mirror=mirror, **stats)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        features = list(pool.map(describe, files))
        print('Described', len(files), flush=True)
        pairs = candidates(features)
        print('Checking', len(pairs), 'pairs', flush=True)
        hits = [r for r in pool.map(check, pairs) if r]
    drop = sorted({r['later'] for r in hits})
    report = dict(count=len(files), order=[r['id'] for _,r in files], candidates=len(pairs),
                  hits=hits, conservativeExclusions=drop)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False), 'utf8')
    print('Review', len(hits), 'pairs, covering', len(drop), 'later images')


if __name__ == '__main__':
    main()
