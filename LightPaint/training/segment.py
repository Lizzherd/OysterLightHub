"""Optional offline ADE20K masks for training background statistics.

Use the published B0 model only for this experiment. The live Apollo editor
has a different, richer pipeline. Neither the photographs nor these masks
are included in the deployable surface statistics.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import cv2 as cv

B0_SHA256="3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2"


def read(path):
    return [json.loads(s) for s in path.read_text('utf-8-sig').splitlines() if s.strip()]


def mask_file(folder,row):
    index=row['id']
    if not index.isascii() or not index.isalnum() or len(index)>128:
        raise ValueError("Use alphanumeric identifiers")
    return folder/(index+'.png')


def pixels(root,row):
    path=(root/row['file']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Input outside manifest directory')
    im=cv.imdecode(np.fromfile(path,np.uint8),cv.IMREAD_COLOR)
    if im is None:raise ValueError('Unreadable observation')
    if row.get('crop'):
        x,y,X,Y=row['crop']
        if not (0<=x<X<=1 and 0<=y<Y<=1):raise ValueError('Invalid crop')
        h,w=im.shape[:2]
        im=im[round(y*h):round(Y*h),round(x*w):round(X*w)]
    if row.get('quarterTurns'):im=np.rot90(im,row['quarterTurns'])
    return cv.cvtColor(im,cv.COLOR_BGR2RGB)


def main():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Apollo'))
    import apollo_compute as backend
    import onnxruntime as ort
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("manifests",type=Path,nargs='+')
    args=p.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    if hashlib.sha256(args.model.read_bytes()).hexdigest()!=B0_SHA256:
        p.error("Use the pinned SegFormer-B0 ADE20K checkpoint")
    nets={'b0':backend.session(ort,args.model,4)}
    print('SegFormer B0',backend.name(nets['b0']),flush=True)
    mean=np.array([.485,.456,.406],np.float32)
    std=np.array([.229,.224,.225],np.float32)
    seen=set()
    for manifest in args.manifests:
        for row in read(manifest):
            dest=mask_file(args.folder,row)
            if dest in seen:raise ValueError('Duplicate image ID')
            seen.add(dest)
            im=pixels(manifest.parent,row)
            t=(cv.resize(im,(512,512),interpolation=cv.INTER_LINEAR).astype('float32')/255.-mean)/std
            z=backend.run_onnx(ort,nets,'b0',lambda:args.model,4,np.ascontiguousarray(t.transpose(2,0,1)[None]))[0][0]
            label=z.argmax(0).astype('uint8')
            z-=z.max(0)
            np.exp(z,out=z)
            conf=np.clip(255./z.sum(0)+.5,0,255).astype('uint8')
            tmp=dest.with_suffix('.tmp')
            tmp.write_bytes(cv.imencode('.png',np.vstack([label,conf]))[1].tobytes())
            tmp.replace(dest)
            if len(seen)%250==0:print(len(seen),flush=True)
    print('Masks',len(seen),backend.name(nets['b0']))


if __name__=='__main__':main()
