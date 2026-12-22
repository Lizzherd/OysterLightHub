"""Measure light in local portrait photographs. No image uploads or person recognition."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import threading

import cv2 as cv
import numpy as np

STATE = threading.local()
DETECTOR = None
GRID = 48
SCHEMA = "OysterLightLab/Observations/1"


def context(rgb, field=False):
    # Nearest sample at each grid centre. Keep in sync with lib/portrait.js.
    height, width = rgb.shape[:2]
    # Multiply before division, as in JS. Pre-dividing can lose a pixel at
    # integral boundaries on e.g. a 480 px wide photograph.
    coord = np.arange(GRID, dtype=np.int64)*2+1
    pixels = rgb[np.ix_(height*coord//(2*GRID), width*coord//(2*GRID))].astype(np.float64)
    r, g, b = pixels.transpose(2, 0, 1)
    y = np.floor(.2126*r+.7152*g+.0722*b+.5)
    q = lambda a, p: float(np.sort(a.ravel())[int((a.size-1)*p/100)])
    red = r-b
    saturation = pixels.max(2)-pixels.min(2)
    center = y[12:36, 12:36]
    border = np.ones_like(y, bool)
    border[8:-8, 8:-8] = False
    if field:
        dx, dy = np.abs(np.diff(y, axis=1)), np.abs(np.diff(y, axis=0))
        upper = y >= q(y, 80)
        lower = y <= q(y, 20)
        # Percentage in thousandths, rounded half up on both endpoints.
        bright = (int(np.count_nonzero(y >= 240))*100000 + y.size//2)//y.size
        return np.round([
            q(y, 99.5)-q(y, 90), bright/1000,
            q(red[upper], 50)-q(red[lower], 50), q(saturation[lower], 50),
            abs(q(y[:, :16], 90)-q(y[:, -16:], 90)), q(y[:16], 90)-q(y[-16:], 90),
            q(np.concatenate([dx.ravel(), dy.ravel()]), 80)
        ], 3).tolist()
    return np.round([
        *[q(y, p) for p in (5, 25, 50, 75, 95, 99)], q(center, 50), q(y[border], 50),
        q(y[:16], 50)-q(y[-16:], 50), abs(q(y[:, :16], 50)-q(y[:, -16:], 50)),
        q(red, 50), q(saturation, 50), q(saturation, 90), q(red, 90)-q(red, 10)
    ], 3).tolist()


def dhash(grey):
    small = cv.resize(grey, (9, 8), interpolation=cv.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()


def candidate(rgb):
    """Use only visible face geometry to define transient light measurements."""
    if getattr(STATE, 'face', None) is None:
        STATE.face = cv.FaceDetectorYN.create(str(DETECTOR), '', (320, 320), .72, .3, 1500)
    h, w = rgb.shape[:2]
    scale = min(2.0, 704/max(h, w))
    view = cv.resize(rgb, (round(w*scale), round(h*scale)), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
    hh, ww = view.shape[:2]
    STATE.face.setInputSize((ww, hh))
    faces = STATE.face.detect(cv.cvtColor(view, cv.COLOR_RGB2BGR))[1]
    if faces is None:
        return 'noFace'
    faces = sorted((v for v in faces if v[2]/scale >= 23), key=lambda v: -v[2]*v[3]*v[-1])
    if not faces:
        return 'small'
    face = faces[0]
    if len(faces) > 1 and faces[1][2] > .47*face[2]:
        return 'multiple'
    if face[-1] < .78:
        return 'confidence'
    x, y, fw, fh = face[:4]/scale
    if fw < 36 or fw < .06*min(w, h):
        return 'small'
    # Camera left/right, never anatomical left/right. Image Y increases downwards.
    l, r, nose, ml, mr = face[4:14].reshape(5, 2)/scale
    gap = np.linalg.norm(r-l)
    if gap < 14 or not .27 < gap/fw < .70:
        return 'profile'
    unit = (r-l)/gap
    down = np.array([-unit[1], unit[0]])
    mid = (r+l)*.5
    span = float(((ml+mr)*.5-mid) @ down)
    if abs((nose-mid) @ unit) > .40*gap or not .56 < span/gap < 1.55 or abs(unit[1]) > .72:
        return 'angle'
    if x < -.035*w or x+fw > 1.035*w or y < -.05*h or y+fh > 1.035*h:
        return 'cut'
    def patch(c, r):
        x0, y0 = c
        r = max(2, r)
        x1, y1 = max(0, int(x0-r)), max(0, int(y0-r))
        x2, y2 = min(w, int(x0+r)+1), min(h, int(y0+r)+1)
        yy, xx = np.ogrid[y1:y2, x1:x2]
        return rgb[y1:y2, x1:x2][(xx+.5-x0)**2+(yy+.5-y0)**2 <= r**2].astype(float)
    luma = lambda pixels: pixels @ np.array([.2126, .7152, .0722])
    cheeks = [patch(eye+down*span*.52 + toward*unit*gap*.045, gap*.135) for eye, toward in [(l, 1), (r, -1)]]
    eyes = [patch(eye, gap*.15) for eye in [l, r]]
    if min(map(len, eyes+cheeks)) < 9:
        return 'area'
    if max(np.std(luma(px)) for px in cheeks) > 38:
        return 'obstruction'
    cheeks_rgb = np.array([np.median(px, 0) for px in cheeks])
    c1, c2 = luma(cheeks_rgb)
    face_y = (c1+c2)/2
    eye_y = np.mean([np.percentile(luma(px), 30) for px in eyes])
    if not 25 < face_y < 249 or eye_y > face_y+8:
        return 'exposure'
    # Side bands are an edge-light proxy. Bright hair, veil and sky can also dominate.
    sides = []
    for sign in (-1, 1):
        side = [patch(mid+sign*unit*fw*.58+down*span*a, fw*.12) for a in (-.8, -.3, .2, .7, 1.2)]
        if min(map(len, side)) < 4:
            return 'edge'
        sides.append(np.concatenate(side))
    edge90 = [np.percentile(luma(px), 90) for px in sides]
    warm = lambda px: np.median(px[:, 0]-px[:, 2])
    s1, s2 = [np.median(luma(px)) for px in sides]
    rb1, rb2 = [warm(px) for px in sides]
    side_median = float((s1+s2)/2)
    env = context(rgb)
    right = c2 > c1
    # These are observations, never lux, shooting angles, or true color temperatures.
    light = [abs(c1-c2), face_y-eye_y, max(edge90)-side_median, abs(s1-s2),
             warm(cheeks_rgb)-(rb1+rb2)/2, abs(rb2-rb1), face_y-side_median,
             255-max(c1, c2)]
    return {'scene': env, 'light': np.round(light, 3).tolist(),
            'directionAgreement': bool((s2 > s1) == right) if abs(c1-c2) >= 12 and abs(s2-s1) >= 15 else None,
            'edgeOpposed': bool((edge90[1] > edge90[0]) != right) if abs(c1-c2) >= 12 and abs(edge90[1]-edge90[0]) >= 15 else None,
            'quality': round(float(face[-1]), 3)}


def process(pair):
    base, row = pair
    record = {k: row[k] for k in ('id', 'author', 'work', 'source', 'interest', 'views') if k in row}
    def reject(reason):
        return {**record, 'excluded': reason}
    p = (base / row['file']).resolve()
    if not p.is_relative_to(base):
        raise ValueError('Input file must be inside the manifest directory')
    try:
        buf = np.fromfile(p, np.uint8)
        image = cv.imdecode(buf, cv.IMREAD_COLOR)
        if image is None:
            return reject('decode')
        if 'crop' in row:
            h, w = image.shape[:2]
            x1, y1, x2, y2 = row['crop']
            if not 0 <= x1 < x2 <= 1 or not 0 <= y1 < y2 <= 1:
                raise ValueError('Invalid crop')
            image = image[round(y1*h):round(y2*h), round(x1*w):round(x2*w)]
        turns = row.get('quarterTurns', 0)
        if type(turns) is not int or turns not in (0, 1, 2, 3):
            raise ValueError('quarterTurns must be 0–3 counterclockwise')
        if turns:
            image = np.ascontiguousarray(np.rot90(image, turns))
        h, w = image.shape[:2]
        if min(h, w) < 128 or max(h, w)/min(h, w) > 2.23:
            return reject('layout')
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        rec = candidate(rgb)
        if isinstance(rec, str):
            if row.get('singleFrameChecked') is not True:
                return reject(rec)
            rec = {'scene': context(rgb), 'faceSkipped': rec}
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        return {**record, **rec, 'field': context(rgb, field=True),
                'hash': dhash(gray), 'mirror': dhash(gray[:, ::-1]),
                'bytesHash': hashlib.sha256(buf).hexdigest()}
    except (OSError, cv.error):
        return reject('read')


def main():
    global DETECTOR
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('detector', type=Path)
    parser.add_argument('observations', type=Path)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    DETECTOR = args.detector.resolve(strict=True)
    cv.setNumThreads(1)
    base = args.manifest.resolve().parent
    rows = [json.loads(x) for x in args.manifest.read_text('utf-8-sig').splitlines() if x.strip()]
    if not rows or len({row['id'] for row in rows}) != len(rows):
        parser.error('A nonempty manifest of unique IDs is required')
    tmp = args.observations.with_suffix('.ndjson.tmp')
    if args.observations.resolve() in (args.manifest.resolve(), DETECTOR):
        parser.error('Choose a separate observations file')
    with tmp.open('w', encoding='utf8') as out, concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as jobs:
        for i, result in enumerate(jobs.map(process, ((base, row) for row in rows)), 1):
            out.write(json.dumps({'format': SCHEMA, **result}, ensure_ascii=False)+'\n')
            if not i % 500:
                out.flush()
                print('Measured', i, 'of', len(rows), flush=True)
    tmp.replace(args.observations)
    print('Completed', len(rows), 'observations.')


if __name__ == '__main__':
    main()
