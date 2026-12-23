"""Replay Odin's private image manifests through Python and deployed Node.

Only a transient pipe of sampled pixels, predictor features and numbers is
used. No images, file names, identities or coordinates are written to disk.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import odin


def sample(pair):
    base,photo,row = pair
    original = odin.image(base,photo)
    features,proxy = odin.features(original)
    if features != row['odin'] or proxy != row['untrained']:
        raise ValueError("Stale feature manifest")
    h,w = original.shape[:2]
    coords = np.arange(1,48,2)
    grid = original[np.ix_(coords*h//48,coords*w//48)][:,:,::-1]
    return [base64.b64encode(grid.tobytes()).decode('ascii'),features,proxy]


def verify(paths,root):
    net=json.loads((odin.ASSETS/'odin.json').read_text(encoding='utf8'))
    pairs=[]
    for source in paths:
        if not source.stem.endswith('-odin'):
            raise ValueError('Expected an -odin.ndjson file')
        manifest=root/(source.stem[:-5]+'.ndjson')
        photos={p['id']:p for p in odin.read(manifest)}
        pairs.extend([(root,photos[r['id']],r) for r in odin.read(source)])
    odin.cv.setNumThreads(1)
    args=['node',str(Path(__file__).with_suffix('.js'))]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as pipe,ThreadPoolExecutor(max_workers=3) as pool:
        try:
            for offset in range(0,len(pairs),384):
                batch=pairs[offset:offset+384]
                iterator=pool.map(sample,batch)
                values=odin.triples(net,[p[2]for p in batch]).tolist()
                for fields,pred in zip(iterator,values,strict=True):
                    pipe.stdin.write((json.dumps([*fields,pred])+'\n').encode('ascii'))
        finally:
            pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError('Odin parity failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('features',type=Path,nargs='+')
    args=p.parse_args()
    verify(args.features,args.root.resolve())
