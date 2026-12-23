"""Odin v1.5. Train a small neural corrector on four independent spatial views.

The 48 by 48 scoring grid is excluded from the features and loss inputs up to
the final scoring step. No claim of exposure, portrait quality or direction
ground truth is made. The arithmetic four-view mean is an explicit control.
"""
from pathlib import Path
import argparse
import json
import time
import os
import numpy as np
import odin as base
from odin_views import VERSION as FEATURES
from fit import partition

FORMAT='OysterLightLab/OdinViews/1'
ORIGINAL=base.ASSETS/'odin.json'
SCALES=[2,.15,1,.65,2.5,2.5,1]
POLICY={'maeVs13':25.,'maxDropVs13':0.,'maxDropVsMean':3.,
        'meanGainVsMean':.25,'pinballVs13':15.,'minAuthors':40}
CANDIDATES=[('1.5.0-rc.1',24,24,0),('1.5.0-rc.2',32,38,1),('1.5.0-rc.3',24,24,2)]
# v1.6 predicts interval widths. For the centre, learn the relative weight
# of the mean and the median for each output, without training on the audit.
UNCERTAINTY=[('1.6.0-rc.1',16,16,3),('1.6.0-rc.2',24,28,4),('1.6.0-rc.3',14,12,5)]
SPATIAL_POLICY={**POLICY,'pinballVsQuartiles':2.5,'maxPinballDropVsQuartiles':3.0}
TARGETS=base.NAMES


def bundle(a,b,split=None):
    values={}
    for item in base.read(b):
        if item.get('format')!=FEATURES or item['id'] in values:
            raise ValueError('Incompatible view features')
        values[item['id']]=item
    out=[]
    for row in base.read(a):
        if split is not None and partition(row['author'])!=split:
            continue
        x=values.pop(row['id'])
        if row['bytesHash']!=x['bytesHash']:
            raise ValueError('Source mismatch')
        out.append(dict(row,views4=x['values']))
    return out


def features(rows):
    block=np.array([r['views4']for r in rows],np.float64)
    if block.shape!=(len(rows),5,7) or not np.isfinite(block).all():
        raise ValueError('Expected four samples and one averaged patch view')
    four=block[:,:4,:]
    q=np.sort(four,axis=1)
    centre=four.mean(1)
    sd=four.std(1)
    scale=sd+np.asarray(SCALES)*.72
    data=[(q[:,i]-centre)/scale for i in range(4)]
    data+=[(block[:,4]-centre)/scale,np.log1p(sd),centre]
    a,b,c,d=four.transpose(1,0,2)
    data.extend([np.abs(a+b-c-d)/scale,np.abs(a-b+c-d)/scale,np.abs(a+d-b-c)/scale])
    sparse=np.array([r['untrained']for r in rows])
    data.append((sparse-centre)/scale)
    global_x=np.concatenate((np.log1p(sd),centre),axis=1)
    z=np.concatenate((np.stack(data,2),np.broadcast_to(global_x[:,None,:],(len(rows),7,14))),axis=2)
    return z,scale,centre


def robust_center(train):
    four=np.asarray([r['views4'][:4]for r in train])
    avg=four.mean(1)
    delta=np.median(four,axis=1)-avg
    target=np.asarray([r['field']for r in train])
    w=base.groups(train)
    mix=np.linspace(0,1,21)
    errors=np.stack([w@np.abs(avg+t*delta-target) for t in mix])
    # Prefer small corrections unless training gain is above statistical noise.
    value=errors/errors[:1]+.0025*mix[:,None]**2
    return mix[np.argmin(value,axis=0)].round(2)


def predict(net,rows):
    z,scale,center=features(rows)
    x=np.clip((z-np.array(net['shift']))/np.array(net['divide']),-6,6)
    for layer in net['layers']:
        x=np.einsum('bni,nio->bno',x,np.array(layer['w']))+np.array(layer['b'])
        if layer['act']=='tanh':
            x=np.tanh(x)
    t=np.tanh(x[:,:,0])*.75
    if 'robust' in net:
        views=np.array([r['views4']for r in rows])[:,:4]
        median=center+np.asarray(net['robust'])*(np.median(views,axis=1)-center)
    else:
        median=center+t*scale
    left=median-np.logaddexp(0,x[:,:,-2])*scale
    right=median+np.logaddexp(0,x[:,:,-1])*scale
    return base.clamp(np.stack((left,median,right),2))


def fit(train,cfg,device):
    import torch
    from torch import nn
    from torch.nn.functional import softplus
    label,width,epochs,variant=cfg
    seed=5483+variant
    torch.manual_seed(seed)
    z,scale,center=features(train)
    robust=None
    if variant>=3:
        robust=robust_center(train)
        med=np.median(np.asarray([r['views4']for r in train])[:,:4],axis=1)
        center=center+robust*(med-center)
    truth=np.asarray([r['field'] for r in train])
    shift=z.mean(0)
    divide=np.maximum(.025,z.std(0))
    normalized=np.clip((z-shift)/divide,-6,6)
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device=device)
    x=tensor(normalized)
    e=tensor((truth-center)/scale)
    sh=tensor(scale/np.asarray(SCALES))
    author=base.groups(train)
    sample=base.base.sample_weights(train)
    wt=tensor(.7*(author/author.mean())+.3*(sample/sample.mean()))
    wts=wt[:,None]*(1 if variant in (0,3) else torch.sqrt(sh).clamp(.4,2.5) if variant in (1,4) else sh.clamp(.2,3))
    ws=nn.ParameterList()
    bs=nn.ParameterList()
    for i,(m,n) in enumerate([(z.shape[-1],width),(width,12),(12,2 if robust is not None else 3)]):
        w=nn.Parameter(torch.empty(7,m,n,device=device))
        b=nn.Parameter(torch.zeros(7,1,n,device=device))
        nn.init.uniform_(w,-(2/(m+n))**.5,(2/(m+n))**.5)
        if i==2:
            if robust is not None:b.data.fill_(-.65)
            else:b.data[:,:,1:]=-.65
        ws.append(w);bs.append(b)
    opt=torch.optim.AdamW(list(ws)+list(bs),lr=.006,weight_decay=.014)
    tau=tensor([.25,.5,.75])
    def compute(v):
        y=v.transpose(0,1)
        for i,(w,b) in enumerate(zip(ws,bs,strict=True)):
            y=torch.bmm(y,w)+b
            if i<2:
                y=torch.tanh(y)
        y=y.transpose(0,1)
        if robust is not None:
            return torch.stack([-softplus(y[:,:,0]),torch.zeros_like(y[:,:,0]),softplus(y[:,:,1])],dim=2)
        mid=.75*torch.tanh(y[:,:,0])
        return torch.stack([mid-softplus(y[:,:,1]),mid,mid+softplus(y[:,:,2])],dim=2)
    for epoch in range(epochs):
        opt.param_groups[0]['lr']=.006*(.12+.88*(1+np.cos(np.pi*epoch/epochs))/2)
        for ix in torch.randperm(len(x),device=device).split(256):
            p=compute(x[ix])
            delta=e[ix,:,None]-p
            pin=torch.maximum(tau*delta,(tau-1)*delta)
            loss=(wts[ix]*(pin.mean(2)+pin[:,:,1])).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        y=compute(x).cpu().numpy()*scale[:,:,None]+center[:,:,None]
    net={'format':FORMAT,'version':label,'count':len(train),'base':'1.3.0','minSide':192,
         'targets':TARGETS,'shift':shift.tolist(),'divide':divide.tolist(),'limits':base.LIMITS,'scales':SCALES,'layers':[]}
    if robust is not None:net['robust']=robust.tolist()
    for i,(w,b)in enumerate(zip(ws,bs,strict=True)):
        net['layers'].append(dict(w=w.detach().cpu().numpy().astype(float).round(8).tolist(),
                                  b=b[:,0].detach().cpu().numpy().astype(float).round(8).tolist(),
                                  act='tanh' if i<2 else 'linear'))
    mx=np.max(np.abs(predict(net,train)-base.clamp(y)))
    if not np.isfinite(mx) or mx>.003:
        raise ValueError(f'Export mismatch {mx}')
    return net,float(mx)


def evaluate(rows,net,past=None):
    mix=[i for i,r in enumerate(rows)if r['views4'] is not None]
    ok=[rows[i]for i in mix]
    if past is None:
        past=base.triples(json.loads(ORIGINAL.read_text('utf8')),rows)
    now=past.copy()
    now[mix]=predict(net,ok)
    simple=past[:,:,1].copy()
    median=simple.copy()
    v=np.asarray([r['views4'] for r in ok])[:,:4]
    simple[mix]=v.mean(1)
    median[mix]=np.median(v,axis=1)
    wt=base.groups(rows)
    truth=np.asarray([r['field']for r in rows])
    mean_err=wt@np.abs(truth-simple)
    med_err=wt@np.abs(truth-median)
    old=base.metrics(rows,past)
    new=base.metrics(rows,now)
    def gain(a,b):
        return base.reduce_mae(np.asarray(a),np.asarray(b))
    g=gain(old['mae'],new['mae'])
    m=gain(mean_err,new['mae'])
    u=gain(old['pinball'],new['pinball'])
    report=dict(n=base.base.counts(rows),fallback=len(rows)-len(mix),
                candidate=new,baseline13=old,fourMeanMAE=base.vector(mean_err),
                fourMedianMAE=base.vector(med_err),gainVs13=base.vector(g),gainVsMean=base.vector(m),
                maeVs13=float(g.mean()),pinballVs13=float(u.mean()),meanGainVsMean=float(m.mean()))
    report['passed']=bool(g.mean()>=POLICY['maeVs13'] and g.min()>=-POLICY['maxDropVs13'] and
                          m.min()>=-POLICY['maxDropVsMean'] and m.mean()>=POLICY['meanGainVsMean']
                          and u.mean()>=POLICY['pinballVs13'] and report['n']['authors']>=POLICY['minAuthors'])
    if 'robust' in net:
        ref=past.copy()
        ref[mix]=np.moveaxis(np.quantile(v,[.25,.5,.75],axis=1),0,2)
        norms=base.metrics(rows,ref)
        g=gain(norms['pinball'],new['pinball'])
        report.update(fourQuartiles=norms,pinballGainByTarget=base.vector(g),pinballVsQuartiles=float(g.mean()))
        report['passed']=report['passed'] and bool(g.mean()>=SPATIAL_POLICY['pinballVsQuartiles'] and
            g.min()>=-SPATIAL_POLICY['maxPinballDropVsQuartiles'])
    return report,now,past


def choose(args):
    import torch
    torch.set_num_threads(1)
    if args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.05)
        torch.backends.cuda.matmul.allow_tf32=False
    folder=args.out
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'lock.json').exists():
        raise ValueError('Candidate already locked, use a new experiment folder')
    train=bundle(args.observations,args.views,'train')
    valid=bundle(args.observations,args.views,'validation')
    base.check_splits(train,valid)
    fitted=[r for r in train if r['views4']]
    report=dict(backend=args.device,torch=torch.__version__,targets=TARGETS,baselineHash=base.digest(ORIGINAL),
                policy=POLICY,train=base.base.counts(fitted),candidates=[])
    past=base.triples(json.loads(ORIGINAL.read_text('utf8')),valid)
    if args.interval:report['policy']=SPATIAL_POLICY
    for cfg in UNCERTAINTY if args.interval else CANDIDATES:
        at=time.monotonic()
        net,err=fit(fitted,cfg,args.device)
        validation,_,_=evaluate(valid,net,past)
        sec=time.monotonic()-at
        base.write(folder/(cfg[0]+'.json'),net,small=True)
        print(cfg[0],round(sec,2),validation['passed'],validation['maeVs13'],validation['meanGainVsMean'],
              validation['gainVsMean'],validation.get('pinballVsQuartiles'),flush=True)
        report['candidates'].append(dict(version=cfg[0],validation=validation,seconds=sec,maxError=err))
    if args.device=='cuda':
        report['maxMB']=round(torch.cuda.max_memory_allocated()/1048576,2)
    passed=[r for r in report['candidates']if r['validation']['passed']]
    if passed:
        best=max(passed,key=lambda r:r['validation']['pinballVsQuartiles' if args.interval else 'meanGainVsMean'])
        name=best['version']+'.json'
        report.update(chosen=name,sha256=base.digest(folder/name))
    base.write(folder/'lock.json',report)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('observations',type=Path)
    cli.add_argument('views',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    cli.add_argument('--interval',action='store_true')
    choose(cli.parse_args())
