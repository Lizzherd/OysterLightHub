"""Train a compact per-pixel Aethon fusion head on the frozen ATR cache.

Only training and validation data are accessed in fit(). The optional audit
loads a locked file and never changes its weights or selects a new candidate.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import hashlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import apollo_compute as compute
import train_aethon as base
import aethon
import numpy as np
import torch

SEED = 73141
VERSION = 'aethon-1.1.0'
PROTOCOL = 'OysterLightLab/Apollo/AethonMLP/1'
BATCH = 16384
SETTINGS = ((48,0.),(48,.2),(80,.1),(80,.3))
EPOCHS = (5,10,15,20)
MIN_GAIN = .003
MAX_DROP = .001
CORE = (2,4,9,10,12)  # hair, top, shoes, face, arms


def read_partition(folder, split):
    items = base.inventory(folder)
    return base.load(items[split])


def reference_scores(raw):
    p = aethon._decode(json.loads(aethon._ASSET.read_text('utf-8')))
    return base.design(raw, *p[:2]) @ p[2] * p[3]


def score(z, y):
    return base.metrics(np.argmax(z, axis=1),y)


def compare(before, after):
    iou = [None if a is None or b is None else b-a for a,b in
           zip(before['per_class_IoU'],after['per_class_IoU'])]
    mean = after['foreground_mIoU'] - before['foreground_mIoU']
    acc = after['pixel_accuracy'] - before['pixel_accuracy']
    safe = all(iou[k] is not None and iou[k]>=-.02 for k in CORE if before['support'][k]>=500)
    return dict(gain=mean, accuracyChange=acc, classChanges=iou, passes=bool(
        mean >= MIN_GAIN and acc >= -MAX_DROP and safe))


def write(path, obj):
    path.with_suffix('.pending').write_text(base.serialize(obj), encoding='utf8')
    path.with_suffix('.pending').replace(path)


def data_pair(x,y,device,mean,std):
    return (torch.from_numpy((x-mean)/std).to(device),
            torch.from_numpy(y.astype(np.int64)).to(device))


def train(cache, folder, device):
    if (folder/'locked.json').exists():
        raise ValueError('New experiments require an unused output folder')
    folder.mkdir(exist_ok=True,parents=True)
    print('Aethon',VERSION,'training on',device,flush=True)
    x,y = read_partition(cache,'train')
    vx,vy = read_partition(cache,'validation')
    mean = x.mean(axis=0,dtype=np.float64).astype('float32')
    std = x.std(axis=0,dtype=np.float64).astype('float32')
    std[std<1e-6]=1
    old = score(reference_scores(vx),vy)
    report = dict(format=PROTOCOL,version=VERSION,split='validation',seed=SEED,
                  nTrain=len(y),nVal=len(vy),trainDevice=device,
                  torchVersion=str(torch.__version__),baseline=old,candidates=[],
                  policy=dict(minGain=MIN_GAIN,maxDrop=MAX_DROP,coreMaxDrop=.02,coreClassIds=CORE,
                              coreMinPixels=500,configurations=SETTINGS,epochs=EPOCHS))
    X,Y = data_pair(x,y,device,mean,std)
    V,_ = data_pair(vx,vy,device,mean,std)
    counts = torch.bincount(Y,minlength=15).float()
    best = None
    for i,(hidden,power) in enumerate(SETTINGS):
        torch.manual_seed(SEED+i)
        model = torch.nn.Sequential(torch.nn.Linear(36,hidden),torch.nn.ReLU(),
                                    torch.nn.Linear(hidden,15)).to(device)
        opt = torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.003)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(EPOCHS),eta_min=.0005)
        criterion = torch.nn.CrossEntropyLoss(weight=(counts.max()/counts.clamp_min(1)).pow(power))
        start = perf_counter()
        for epoch in range(1,max(EPOCHS)+1):
            model.train()
            for j in torch.randperm(len(Y),device=device).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(X[j]),Y[j])
                loss.backward()
                opt.step()
            sched.step()
            if epoch not in EPOCHS:
                continue
            model.eval()
            with torch.inference_mode():
                outs = torch.cat([model(v) for v in V.split(BATCH)],0).cpu().numpy()
            met = score(outs,vy)
            run = dict(index=i,epoch=epoch,width=hidden,power=power,metrics=met,
                       check=compare(old,met),seconds=round(perf_counter()-start,3))
            report['candidates'].append(run)
            print(i,epoch,round(met['foreground_mIoU']*100,3),round(met['pixel_accuracy']*100,3),
                  run['check']['passes'],flush=True)
            key=(run['check']['passes'],met['foreground_mIoU'],met['pixel_accuracy'])
            if best is None or key>best[0]:
                pack=dict(format=PROTOCOL,version=VERSION,protocol=aethon.PROTOCOL,
                          index=i,epoch=epoch,features=list(aethon.INPUTS),mapping=list(aethon.MAPPING),
                          labels=list(aethon.LABELS),mean=mean.tolist(),std=std.tolist())
                for attr,layer in (('hidden',model[0]),('output',model[2])):
                    pack[attr]=dict(weight=layer.weight.detach().cpu().T.tolist(),
                                    bias=layer.bias.detach().cpu().tolist())
                best=(key,run,pack)
        write(folder/'progress.json',report)
    report['chosen']=best[1]
    report['policyPassed']=best[0][0]
    if device=='cuda':
        report['maxAllocatedMiB']=round(torch.cuda.max_memory_allocated()/2**20,2)
    write(folder/'candidate.json',best[2])
    report['sha256']=hashlib.sha256((folder/'candidate.json').read_bytes()).hexdigest()
    write(folder/'locked.json',report)


def predict(rows,p):
    mean,std=(np.asarray(p[k],'f')for k in ('mean','std'))
    z=(rows-mean)/std
    for k in ['hidden','output']:
        z=z@np.asarray(p[k]['weight'],'f')+np.asarray(p[k]['bias'],'f')
        if k=='hidden':np.maximum(z,0,out=z)
    return z


def audit(cache,folder):
    lock=json.loads((folder/'locked.json').read_text('utf8'))
    data=(folder/'candidate.json').read_bytes()
    if hashlib.sha256(data).hexdigest()!=lock['sha256'] or not lock['policyPassed']:
        raise ValueError("No eligible locked candidate")
    params=json.loads(data)
    x,y=read_partition(cache,'test')
    one=score(reference_scores(x),y)
    two=score(predict(x,params),y)
    report=dict(version=VERSION,source=lock['sha256'],split='test',baseline=one,
                candidate=two,check=compare(one,two))
    write(folder/'audit.json',report)
    print(report['check'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('fit','audit'))
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',choices=('cuda','cpu','auto'),default='auto')
    args=p.parse_args()
    torch.set_num_threads(4)
    if args.mode=='audit':
        audit(args.cache,args.output)
    else:
        device=('cuda' if compute.cuda_room(1200) else 'cpu') if args.device=='auto' else args.device
        if device=='cuda' and not torch.cuda.is_available():
            p.error('CUDA requested but unavailable')
        train(args.cache,args.output,device)
