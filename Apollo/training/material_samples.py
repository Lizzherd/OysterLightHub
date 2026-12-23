"""Collect supervised material pixels. The target comes only from MIT's human masks.

The original DMS checkpoint is frozen. No feedback from the editor and no
automatic map is used as the target label. Hash-selected view pairs stay together.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parents[1]/'LightPaint'/'training')]
from inference import cv,np,THREADS,tensor
from registry import model_path
from labels import MATERIAL_KEYS
from material import LABELS
from PIL import Image
import torch

# The protocol is determined before training and tied to the cache.
PROTOCOL='MIT-DMS46/v1'
VAL={'west','joy','marlborough'}
MAP=np.full(256,255,dtype=np.uint8)
for index,key in LABELS.items():
    if key in MATERIAL_KEYS:MAP[index]=MATERIAL_KEYS.index(key)-1


def targets(archive,pre,meta,w,h):
    image=Image.open(BytesIO(archive.read(pre+'materials_mip2.png')))
    if image.mode!='P' or image.size!=(1500,1000):raise ValueError('Use original indexed mip2')
    ids=MAP[np.asarray(image.resize((w,h),Image.Resampling.NEAREST))]
    for k in ('chrome','gray'):
        box=(meta.get(k)or{}).get('bounding_box')
        if not box:continue
        a,b,c,d=[box[v]for v in ('x','y','w','h')]
        ids[max(0,int(b*h/4000)-4):int((b+d)*h/4000)+5,max(0,int(a*w/6000)-4):int((a+c)*w/6000)+5]=255
    edge=np.ones((5,5),np.uint8)
    mask=(cv.erode(ids,edge)==cv.dilate(ids,edge))&(ids!=255)
    return ids,mask


def sample(net,source,pre,split,cache):
    key=sha256((PROTOCOL+pre).encode()).hexdigest()
    path=cache/(key+'.npz')
    if path.exists():return
    rng=np.random.default_rng(int(key[:12],16))
    meta=json.loads(source.read(pre+'meta.json'))
    building=meta['building']
    if split=='train' and building in VAL:split='validation'
    w,h=512,342
    ids,valid=targets(source,pre,meta,w,h)
    locations=np.flatnonzero(valid)
    dirs=rng.choice(25,2,replace=False)
    values,labels=[],[]
    with torch.inference_mode():
        for d in dirs:
            a=np.frombuffer(source.read(pre+f'dir_{d}_mip2.jpg'),np.uint8)
            rgb=cv.cvtColor(cv.imdecode(a,cv.IMREAD_COLOR),cv.COLOR_BGR2RGB)
            x=torch.from_numpy(tensor(rgb,(w,h),cv.INTER_LANCZOS4))
            logits=net.decoder(net.encoder(x),h,w)[0].numpy()
            selection=rng.choice(locations,min(1536,len(locations)),replace=False)
            values.append(logits.reshape(46,-1)[:,selection].T)
            labels.append(ids.ravel()[selection])
    partial=path.with_suffix('.tmp')
    with partial.open('wb')as f:
        np.savez_compressed(f,x=np.vstack(values).astype(np.float16),y=np.concatenate(labels),
                            split=split,building=building,directions=dirs,protocol=PROTOCOL)
    partial.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archives',type=Path,help='Folder containing train.zip and test.zip')
    p.add_argument('cache',type=Path)
    p.add_argument('--threads',type=int,default=min(4,THREADS))
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    model=torch.jit.load(str(model_path('material')),map_location='cpu').eval()
    args.cache.mkdir(exist_ok=True,parents=True)
    for split in ('train','test'):
        with ZipFile(args.archives/(split+'.zip')) as z:
            folders=sorted(n[:-9]for n in z.namelist()if n.endswith('/meta.json'))
            if not folders:raise ValueError('Empty MIT archive')
            for i,pre in enumerate(folders,1):
                sample(model,z,pre,split,args.cache)
                if i%125==0 or i==len(folders):print(split,i,'/',len(folders),flush=True)


if __name__=='__main__':main()
