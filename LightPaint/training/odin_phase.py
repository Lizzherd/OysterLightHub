"""Odin 1.7. Measure sampling uncertainty at a fixed four-corner budget.

Per picture, reuse the same four disjoint 48x48 views as in 1.6. Random
phase grids and the pooled control never see centre pixels or labels.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import odin
from odin_views import coords, MIN_SIDE, COUNT
from near_duplicates import image


VERSION = 'OysterLightLab/Odin-phase/1'
SEED = 30714217
ROUNDS = 5


def phase_map():
    # Four rotations of each pattern put each sample into exactly one grid.
    # Always consume a fixed number of RNG calls. Reproducible in JS too.
    value = SEED
    result = np.empty((ROUNDS*4, COUNT*COUNT), np.uint8)
    for group in range(ROUNDS):
        for idx in range(COUNT**2):
            value ^= (value << 13) & 0xffffffff
            value ^= value >> 17
            value ^= (value << 5) & 0xffffffff
            p = value >> 30
            for i in range(4):
                result[4*group+i, idx] = (p+i) & 3
    return result


PHASE = phase_map()


def scalar_q(a, pct):
    a = a.ravel()
    k = (len(a)-1)*pct//100
    return int(np.partition(a, k)[k])


def batched_q(a, pct):
    a = a.reshape(len(a), -1)
    k = (a.shape[1]-1)*pct//100
    return np.partition(a, k, axis=1)[:, k]


def measurements(y, red, chroma, edges):
    # Match the original quantile convention, including ties. Inputs may
    # contain multiple independent views per row for the pooled baseline.
    n = len(y)
    flat = y.reshape(n, -1)
    width = flat.shape[1]
    order = [(width-1)*v//100 for v in (20,80,90,99.5)]
    idx = list(map(int, order))
    low, high, p90, p995 = np.partition(flat, idx, axis=1)[:,idx].T
    out = np.empty((n,7), np.float64)
    out[:,0] = p995-p90
    out[:,1] = (((flat>=240).sum(1)*100000+width//2)//width)/1000
    for i in range(n):
        lo = y[i]<=low[i]
        out[i,2] = scalar_q(red[i][y[i]>=high[i]],50)-scalar_q(red[i][lo],50)
        out[i,3] = scalar_q(chroma[i][lo],50)
    out[:,4] = np.abs(batched_q(y[...,:16],90)-batched_q(y[...,-16:],90))
    out[:,5] = batched_q(y[..., :16,:],90)-batched_q(y[..., -16:,:],90)
    out[:,6] = batched_q(edges,80)
    return out


def phase_features(bgr):
    h,w=bgr.shape[:2]
    if min(h,w)<MIN_SIDE:
        return None
    rgb=np.stack([bgr[np.ix_(iy,ix)][:,:,::-1] for iy in coords(h) for ix in coords(w)]).astype(np.int16)
    r,g,b=rgb.transpose(3,0,1,2)
    def all_views(x):
        mix=x.reshape(4,-1)[PHASE, np.arange(COUNT**2)].reshape(-1,COUNT,COUNT)
        return np.concatenate((x,mix),axis=0)
    y=all_views(np.floor(.2126*r+.7152*g+.0722*b+.5).astype(np.int16))
    red=all_views(r-b)
    chroma=all_views(rgb.max(3)-rgb.min(3))
    edges=np.concatenate([np.abs(np.diff(y,axis=i)).reshape(len(y),-1) for i in [1,2]],axis=1)
    grids=measurements(y,red,chroma,edges)
    pooled=measurements(*(a[None,:4] for a in (y,red,chroma,edges)))
    return np.concatenate((grids,pooled),axis=0).tolist()


def prepare(manifest, observations, output, jobs):
    if output.resolve() in (manifest.resolve(),observations.resolve()):
        raise ValueError("Output would replace an input")
    directory = manifest.resolve().parent
    photos = {r['id']: r for r in odin.read(manifest)}
    def process(r):
        photo=photos[r["id"]]
        file=(directory/photo["file"]).resolve(strict=True)
        if not file.is_relative_to(directory) or odin.digest(file)!=r["bytesHash"]:
            raise ValueError("Wrong photo")
        if any(r[k]!=photo[k] for k in ("author","work","source")):
            raise ValueError("Wrong provenance")
        values=phase_features(image(directory,photo))
        return dict(id=r["id"],format=VERSION,bytesHash=r["bytesHash"],values=values)
    cv.setNumThreads(1)
    output.parent.mkdir(parents=True,exist_ok=True)
    partial=output.with_suffix(".partial")
    count=0
    with ThreadPoolExecutor(max_workers=jobs) as pool,partial.open("w",encoding="utf8") as f:
        for item in pool.map(process,odin.read(observations)):
            f.write(json.dumps(item,separators=(",",":"))+"\n")
            count+=1
            if count%1500==0:print(output.name,count,flush=True)
    partial.replace(output)
    print("done",output.name,count,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("observations",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,choices=range(1,7),default=2)
    a=p.parse_args()
    prepare(a.manifest,a.observations,a.output,a.jobs)
