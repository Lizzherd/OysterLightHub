"""Odin 1.8, research test of the left/right response to real bounced light.

No test scenes participate in architecture, epoch, threshold or sign selection.
See ODIN-PROBE.md for the limits of the paired target and comparison rules.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from odin_probe_data import FORMAT, VERSION, LEVELS, SPLITS, dataset

POLICY = dict(version=VERSION, feature="upper 56% luma 96x48",
              target="gray sphere median (R-L)/(R+L+10)", predict="screen X only",
              splits={k:list(v) for k,v in SPLITS.items()},
              minContrast=.10, minCoverage=.20, minBalanced=.86,
              minFidelity=.80, minGain=.04, minComplement=.04,
              minSupport=25, minRecall=.35, minOpposingCoverage=.025,
              confidence=[.045,.06,.075,.09,.105,.12,.14],
              seeds=[2467,2803], epochs=[4,8,14,20], batch=80,
              estimates="equal scene, 25 shots per scene, pooled sign balanced across sides",
              bootstrap="2000 paired draws of whole scenes fixed seed 158")
CONTROL=("median","sceneSide","gridRidge")


def checks(data):
    return sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def save(out,obj):
    out.parent.mkdir(parents=True,exist_ok=True)
    part=out.with_suffix(out.suffix+".tmp")
    part.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n","utf8")
    part.replace(out)


def mean(values):
    return float(np.mean(values)) if len(values) else None


def normalized(a,b):
    return (a-b)/(a+b+10.)


def layout(x):
    """Model-free bright-side contrast and a fitted pooled spatial baseline."""
    assert x.shape[1:]==(48,96)
    grid=x.reshape(len(x),6,8,12,8).mean((2,4),dtype=np.float32)
    perSide=grid.reshape(len(x),6,2,6).mean((1,3))
    h=normalized(perSide[:,1],perSide[:,0])
    # Antisymmetric 6 x 6 pooled descriptors are inexpensive to reproduce.
    right,left=grid[:,:,6:],grid[:,:,5::-1]
    diff=normalized(right,left).reshape(len(x),-1)
    return h,diff


def baselines(x,y):
    h,d=layout(x)
    t=y[:,0].astype(float)
    d=d.astype(float)
    return dict(median=float(np.median(t)),
                slope=float((h@t)/(h@h+1e-4)),
                ridge=np.linalg.solve(d.T@d+12*np.eye(d.shape[1]),d.T@t).tolist())


def compare(control,x):
    h,d=layout(x)
    return np.stack([np.full_like(h,control["median"]),h*control["slope"],
                     d@np.array(control["ridge"])],axis=1)


def sign_stats(t,p,margin):
    true=np.abs(t)>=POLICY["minContrast"]
    used=np.abs(p)>=margin
    reliable=true & used
    hit=t*p>0
    acc=[mean(hit[reliable&(t*k>0)]) for k in (-1.,1.)]
    return dict(share=mean(used),strong=int(true.sum()),used=int(used.sum()),
                reliable=int(reliable.sum()),evidence=mean(true[used]),
                recall=mean(used[true]),accuracy=mean(hit[reliable]),
                balanced=mean(acc) if all(k is not None for k in acc) else None,
                left=acc[0],right=acc[1],
                conflicts=int((reliable & ~hit).sum()))


def score(t,p,ctrl,groups,margin,details=False):
    t=np.asarray(t,dtype=np.float64).ravel()
    p=np.asarray(p,dtype=np.float64).ravel()
    if len(t)!=len(groups)*LEVELS or not np.isfinite(p).all():
        raise ValueError("Bad predictions or broken scene grouping")
    loss=np.abs(np.column_stack((ctrl,p))-t[:,None])
    per=loss.reshape(-1,LEVELS,4).mean(axis=1)
    allmae=per.mean(0)
    best=float(min(allmae[:3]))
    gap=POLICY["minContrast"]
    stats=sign_stats(t,p,margin)
    used=(np.abs(t)>=gap)&(np.abs(p)>=margin)
    complement=mean(((t*p>0).astype(float)-(t*ctrl[:,1]>0).astype(float))[used])
    opposed=used&(p*ctrl[:,1]<0)
    counts=[int((used&(k*t>0)).sum()) for k in (-1,1)]
    data=dict(scenes=len(groups),frames=len(p),minPerSign=min(counts),
              mae={key:float(v) for key,v in zip((*CONTROL,"candidate"),allmae)},
              gain=1-float(allmae[-1])/max(1e-8,best),threshold=margin,
              sign=stats,allStrong=sign_stats(t,p,0.),
              versusBrightSide=sign_stats(t,ctrl[:,1],0.),
              versusRidge=sign_stats(t,ctrl[:,2],0.),
              matchedSignGain=complement,opposed=dict(
                  n=int(opposed.sum()),share=mean(opposed),correct=mean(t[opposed]*p[opposed]>0)))
    if details:
        # All 25 frames follow their scene. A new building would require a new test.
        n=len(groups)
        draws=np.random.default_rng(158).multinomial(n,[1./n]*n,2000)/n
        v=draws@per
        gains=1-v[:,-1]/np.maximum(v[:,:3].min(1),1e-8)
        data["gainCI95"]=np.quantile(gains,[.025,.975]).round(6).tolist()
        data["perBuilding"]=[]
        for building in sorted(set(groups)):
            mask=np.repeat(groups==building,LEVELS)
            data["perBuilding"].append(dict(group=str(building),
                **score(t[mask],p[mask],ctrl[mask],groups[groups==building],margin,False)))
    return data


def qualifies(m):
    a=m["sign"]
    return (m["gain"]>=POLICY["minGain"]
            and m["minPerSign"]>=POLICY["minSupport"]
            and a["share"]>=POLICY["minCoverage"]
            and a["recall"]>=POLICY["minRecall"]
            and (a["evidence"] or 0.)>=POLICY["minFidelity"]
            and (a["balanced"] or 0.)>=POLICY["minBalanced"]
            and (m["matchedSignGain"] or 0.)>=POLICY["minComplement"]
            and m["opposed"]["share"]>=POLICY["minOpposingCoverage"]
            and (m["opposed"]["correct"] or 0.)>.5)


def graph(torch,branch):
    """Small image-only regressor. No absolute position path or scene ID."""
    nn=torch.nn
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            k=12 if branch else 8
            self.features=nn.Sequential(
                nn.Conv2d(2,k,5,stride=2,padding=2,bias=False),nn.BatchNorm2d(k),nn.SiLU(),
                nn.Conv2d(k,2*k,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(2*k),nn.SiLU(),
                nn.Conv2d(2*k,2*k,3,stride=1,padding=1,bias=False),nn.BatchNorm2d(2*k),nn.SiLU(),
                nn.Conv2d(2*k,3*k,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(3*k),nn.SiLU(),
                nn.Conv2d(3*k,3*k,3,stride=1,padding=1,bias=False),nn.BatchNorm2d(3*k),nn.SiLU(),
                nn.AvgPool2d((3,3)),nn.Flatten(),nn.Dropout(.16),
                nn.Linear(3*k*8,1,bias=False))

        def forward(self,x):
            x=x[:,None].float()/255.
            coarse=torch.nn.functional.avg_pool2d(x,7,1,3,count_include_pad=False)
            hp=(x-coarse)/(coarse+.18)
            inp=torch.cat(((x-.46)*3,hp*3.),dim=1)
            return self.features(inp)[:,0]*.105
    return Model()


def tensor(torch,x,device):
    return torch.from_numpy(np.ascontiguousarray(x)).to(device)


def predict(torch,net,x,device):
    net.eval()
    out=[]
    with torch.no_grad():
        for i in range(0,len(x),128):
            part=tensor(torch,x[i:i+128],device)
            out.append(((net(part)-net(part.flip(-1)))*.5).cpu().numpy())
    return np.concatenate(out)


def save_epoch(torch,path,net,optimizer,scheduler,rng,epoch,device,seed):
    state=dict(epoch=epoch,seed=seed,net=net.state_dict(),optimizer=optimizer.state_dict(),
               scheduler=scheduler.state_dict(),rng=rng.bit_generator.state,
               cpu=torch.get_rng_state(),version=checks(POLICY),backend=device,
               cuda=torch.cuda.get_rng_state() if device=="cuda" else None)
    part=path.with_suffix(".part")
    torch.save(state,part)
    part.replace(path)


def restore_epoch(torch,path,net,optimizer,scheduler,rng,device,seed):
    if not path.exists():
        return 0
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["version"]!=checks(POLICY) or state["backend"]!=device or state["seed"]!=seed:
        raise ValueError("Incompatible resume state")
    net.load_state_dict(state["net"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    rng.bit_generator.state=state["rng"]
    torch.set_rng_state(state["cpu"])
    if device=="cuda":
        torch.cuda.set_rng_state(state["cuda"])
    return int(state["epoch"])


def guard(torch,device,reserve):
    if device=="cuda" and reserve and torch.cuda.mem_get_info()[0] < reserve*2**20:
        print("Paused after the last saved epoch. Rerun fit with the same folder.",flush=True)
        raise SystemExit(75)


def train(torch,net,tx,ty,device,seed,checkpoint,reserve):
    epochs=max(POLICY["epochs"])
    batch=POLICY["batch"]
    # Small batches plus bounded image buffers. The GPU is shared with Photoshop.
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.02)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00025)
    loss_fn=torch.nn.SmoothL1Loss(beta=.06)
    rng=np.random.default_rng(seed)
    completed=restore_epoch(torch,checkpoint,net,optimizer,sched,rng,device,seed)
    for epoch in range(completed+1,epochs+1):
        guard(torch,device,reserve)
        net.train()
        ids=rng.permutation(len(tx))
        for first in range(0,len(tx),batch):
            if first%(batch*48)==0:
                guard(torch,device,reserve)
            idx=ids[first:first+batch]
            raw=tensor(torch,tx[idx],device).float()
            labels=tensor(torch,ty[idx,0],device)
            aug=torch.rand((len(idx),3),device=device)
            flip=aug[:,0]>.5
            raw=torch.where(flip[:,None,None],raw.flip(-1),raw)
            labels=torch.where(flip,-labels,labels)
            # Brightness and contrast vary globally so that one bright wall
            # or the overall exposure cannot serve as a universal target.
            raw=(raw-110.)*(.86+.28*aug[:,1,None,None])+98.+24.*aug[:,2,None,None]
            raw=raw.clamp(0.,255.)
            optimizer.zero_grad(set_to_none=True)
            value=net(raw)
            loss=(loss_fn(value,labels)/.105)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            optimizer.step()
        sched.step()
        if epoch in POLICY["epochs"]:
            yield epoch
        save_epoch(torch,checkpoint,net,optimizer,sched,rng,epoch,device,seed)


def dump(net,path):
    arrays={k:v.detach().cpu().numpy()for k,v in net.state_dict().items()}
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f,**arrays)
    path.with_suffix(".part").replace(path)
    return sha256(path.read_bytes()).hexdigest()


def restore(torch,folder,device,report):
    arc=folder/"locked.npz"
    if sha256(arc.read_bytes()).hexdigest()!=report["checkpoint"]:
        raise ValueError("Mismatched checkpoint")
    net=graph(torch,report["selected"]["branch"])
    with np.load(arc,allow_pickle=False) as data:
        net.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in data.items()},strict=True)
    return net.to(device).eval()


def split_counts(cache,part):
    known={"train":626,"dev":166,"audit":192,"official":30}
    files={p.name for p in (cache/part).glob("*.npz")}
    if len(files)!=known[part]:
        raise ValueError(f"Incomplete {part}, expected {known[part]} scenes, found {len(files)}")
    return files


def split_check(cache,parts):
    seen=set()
    for name in parts:
        files=split_counts(cache,name)
        if seen&files:
            raise ValueError("Sibling exposures cross the holdout boundary")
        seen.update(files)


def environment(device):
    import torch
    torch.set_num_threads(1)
    if device=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for requested backend")
        torch.cuda.set_per_process_memory_fraction(.044)
        # Never auto-profile on a shared GPU. Favor reproducible algorithms.
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
    return torch


def fit(cache,folder,device,reserve=0):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"development.json").exists():
        raise ValueError("Choose a new experiment directory")
    split_check(cache,("train","dev"))
    started=time.perf_counter()
    torch=environment(device)
    tx,ty,tg=dataset(cache,"train")
    x,y,groups=dataset(cache,"dev")
    controls=baselines(tx,ty)
    save(folder/"baselines.json",controls)
    ctrl=compare(controls,x)
    report=dict(format=FORMAT,policy=POLICY,build=checks(POLICY),backEnd=device,
                controls=checks(controls),torch=str(torch.__version__),
                device=(torch.cuda.get_device_name() if device=="cuda" else "CPU"),
                train=dict(scenes=len(tg),frames=len(tx),groups=dict(Counter(map(str,tg))),
                           minProbeValue=float(min(ty[:,2]))),
                selected=None,experiments=[])
    best=None
    progress=folder/"progress.json"
    if progress.exists():
        prior=json.loads(progress.read_text("utf8"))
        if any(prior[k]!=report[k] for k in ("build","controls","device","backEnd","torch")):
            raise ValueError("Cannot resume a different experiment")
        report=prior
        if report.get("selected"):
            best=(report["dev"]["gain"],report["dev"]["sign"]["share"])
    for version,seed in enumerate(POLICY["seeds"]):
        torch.manual_seed(seed)
        net=graph(torch,version).to(device)
        checkpoint=folder/f"resume-{version}.pt"
        for epoch in train(torch,net,tx,ty,device,seed,checkpoint,reserve):
            if any(r["branch"]==version and r["epoch"]==epoch for r in report["experiments"]):
                continue
            pred=predict(torch,net,x,device)
            results=[score(y[:,0],pred,ctrl,groups,threshold)
                     for threshold in POLICY["confidence"]]
            record=dict(branch=version,epoch=epoch,seed=seed,
                        parameters=sum(p.numel() for p in net.parameters()))
            # Pick using dev MAE, then coverage. Never compare locked test metrics.
            eligible=[r for r in results if qualifies(r)]
            chosen=max(eligible or results,key=lambda r:(r["sign"]["share"],r["sign"]["balanced"] or 0))
            print(version,epoch,"mae",round(chosen["mae"]["candidate"],5),
                  "improvement",round(chosen["gain"],3),
                  "threshold",chosen["threshold"], "eligible",len(eligible),flush=True)
            report["experiments"].append(dict(**record,eligible=len(eligible),grid=results))
            rank=(chosen["gain"],chosen["sign"]["share"])
            if eligible and (best is None or rank>best):
                best=rank
                report["checkpoint"]=dump(net,folder/"locked.npz")
                report["selected"]=dict(**record,threshold=chosen["threshold"])
                report["dev"]=score(y[:,0],pred,ctrl,groups,chosen["threshold"],True)
            report["seconds"]=round(report.get("seconds",0)+time.perf_counter()-started,3)
            started=time.perf_counter()
            save(folder/"progress.json",report)
        del net
    if device=="cuda":
        report.update(peakAllocatedMiB=round(torch.cuda.max_memory_allocated()/2**20,3),
                      peakReservedMiB=round(torch.cuda.max_memory_reserved()/2**20,3))
    report["seconds"]=round(report.get("seconds",0)+time.perf_counter()-started,3)
    report["durationNote"]="Excludes partial runs before the last successful validation."
    save(folder/"development.json",report)
    print("Decision",report.get("selected"),report["seconds"],flush=True)


def audit(cache,folder,device):
    report=json.loads((folder/"development.json").read_text("utf8"))
    if not report.get("selected") or report["build"]!=checks(POLICY):
        raise ValueError("No qualified locked model for this policy")
    control=json.loads((folder/"baselines.json").read_text("utf8"))
    if checks(control)!=report["controls"]:
        raise ValueError("Baseline changed after fitting")
    split_check(cache,SPLITS)
    torch=environment(device)
    net=restore(torch,folder,device,report)
    report["auditBackend"]=device
    report["evaluation"]={}
    for part in ("audit","official"):
        x,y,groups=dataset(cache,part)
        ctrl=compare(control,x)
        pred=predict(torch,net,x,device)
        m=score(y[:,0],pred,ctrl,groups,report["selected"]["threshold"],True)
        m["qualified"]=qualifies(m) and m["gainCI95"][0]>0.
        m["symmetryMax"]=float(abs(predict(torch,net,x[:,:,::-1].copy(),device)+pred).max())
        report["evaluation"][part]=m
        print(part,m["mae"],m["gainCI95"],m["sign"],m["qualified"],flush=True)
    report["indoorQualified"]=all(m["qualified"] for m in report["evaluation"].values())
    report["deployed"]=False
    # Retain compact aggregate diagnostics. Full sweeps are local.
    report["experiments"]=[dict(branch=r["branch"],epoch=r["epoch"],seed=r["seed"],
                                parameters=r["parameters"],eligible=r["eligible"],
                                mae=r["grid"][0]["mae"]) for r in report["experiments"]]
    save(folder/"validation.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["fit","audit"])
    p.add_argument("cache",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--reserve-mib",default=0,type=int,help="Yield at a safe batch boundary when free GPU memory is low")
    args=p.parse_args()
    if args.action=="fit":
        fit(args.cache,args.folder,args.device,args.reserve_mib)
    else:
        audit(args.cache,args.folder,args.device)
