"""Four spatially independent readings around each Odin audit-grid location.

Only the extractor for reference labels may read the 48x48 cell centres.
At a short side of 192 px the five locations per cell are distinct. Exports
contain no images. Keep the per-image feature tables in the private lab.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

import odin
from near_duplicates import image


VERSION = 'OysterLightLab/Odin-views/1'
OFFSETS = (1, 3)
MIN_SIDE = 192
COUNT = 48


def readings(rgb):
    # Same 7 definitions as extract.context. Coordinates and rounded
    # luma are integers. The median is always the lower order statistic.
    p = rgb.astype(np.float64)
    r, g, b = p.transpose(2, 0, 1)
    y = np.floor(.2126*r+.7152*g+.0722*b+.5).astype(np.int32)
    red = (r-b).astype(np.int32)
    chroma = (p.max(2)-p.min(2)).astype(np.int32)
    yy = np.sort(y.ravel())
    hi, lo = y >= yy[1842], y <= yy[460]
    steps = np.concatenate([np.abs(np.diff(y, axis=i)).ravel() for i in (0, 1)])
    q = odin.q
    return [
        int(yy[2291]-yy[2072]),
        ((int((y>=240).sum())*100000+y.size//2)//y.size)/1000,
        q(red[hi],50)-q(red[lo],50), q(chroma[lo],50),
        abs(q(y[:,:16],90)-q(y[:,-16:],90)), q(y[:16],90)-q(y[-16:],90),
        q(steps,80),
    ]


def coords(n):
    if n < MIN_SIDE:
        raise ValueError("Too small to guarantee independent views")
    return (np.arange(COUNT)*4 + np.asarray(OFFSETS)[:,None])*n//(4*COUNT)


def features(bgr):
    h, w = bgr.shape[:2]
    if min(h,w) < MIN_SIDE:
        return None
    views = [bgr[np.ix_(yy,xx)][:,:,::-1] for yy in coords(h) for xx in coords(w)]
    rgb = np.stack(views).astype(np.int32)
    avg = (rgb.sum(0)+2)//4
    return [readings(p) for p in [*views,avg]]


def prepare(manifest, observations, output, jobs=4):
    if output.resolve() in {manifest.resolve(),observations.resolve()}:
        raise ValueError('Output may not replace inputs')
    directory = manifest.resolve().parent
    photos = {r['id']:r for r in odin.read(manifest)}
    seen = set()

    def process(row):
        photo = photos[row['id']]
        raw = (directory/photo['file']).resolve(strict=True)
        if not raw.is_relative_to(directory) or odin.digest(raw)!=row['bytesHash']:
            raise ValueError('Photograph mismatch')
        if any(row[k]!=photo[k] for k in ('author','work','source')):
            raise ValueError('Provenance mismatch')
        bgr = image(directory,photo)
        return {'id':row['id'],'format':VERSION,'bytesHash':row['bytesHash'],
                'values':features(bgr),'size':[bgr.shape[1],bgr.shape[0]]}

    cv.setNumThreads(1)
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp = output.with_suffix('.partial')
    too_small = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool,tmp.open('w',encoding='utf8') as f:
        for i,item in enumerate(pool.map(process,odin.read(observations)),1):
            if item['id'] in seen:
                raise ValueError('Repeated observation')
            seen.add(item['id'])
            too_small+=int(item['values'] is None)
            print(json.dumps(item,allow_nan=False,separators=(',',':')),file=f)
            if i%1500==0:
                print(i, 'processed',flush=True)
    tmp.replace(output)
    print(output.name,len(seen),'processed',too_small,'fallback',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('observations',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--jobs', type=int,default=4)
    opts=p.parse_args()
    prepare(opts.manifest,opts.observations,opts.output,opts.jobs)
