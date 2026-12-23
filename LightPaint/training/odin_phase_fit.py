"""Odin 1.7. Quantile regression on resampled grid uncertainty.

Compare the trained predictor with equal-budget arithmetic, pooling and
sampling controls. Lock multiple candidates on development data only.
Original images and per-photo outputs never enter the public deployment.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from fit import partition
import odin
import odin_phase as phase
from odin_spatial import ORIGINAL, SCALES, SPATIAL_POLICY
from odin_spatial_audit import paired

POLICY = {**SPATIAL_POLICY, "gainVsPooled": .15, "pinballVsDither": 1.,
          "maxDropVsPooled": 2., "minProspectiveAuthors": 50}
CONFIG = [
    ("1.7.0-rc.1", "shrink", .006),
    ("1.7.0-rc.2", "resample", .002),
    ("1.7.0-rc.3", "mixed", .006),
    ("1.7.0-rc.4", "mixed", .001),
]
FORMAT = "OysterLightLab/Odin-sampling/1"


def bundle(a,b,split=None):
    values = {}
    for r in odin.read(b):
        if r.get('format')!=phase.VERSION or r['id'] in values:
            raise ValueError('Wrong feature protocol or duplicate')
        values[r['id']]=r
    out=[]
    for r in odin.read(a):
        if split and partition(r["author"])!=split:
            continue
        v=values.pop(r["id"])
        if v["bytesHash"] != r["bytesHash"]:
            raise ValueError("Source or orientation changed")
        out.append(dict(r,phase=v["values"],views4=v["values"][:4] if v["values"] else None))
    return out


def design(rows,model):
    m=np.asarray([r['phase'] for r in rows],dtype=np.float64)
    if m.shape!=(len(rows),phase.ROUNDS*4+5,len(odin.NAMES)) or not np.isfinite(m).all():
        raise ValueError("Expected fixed-budget point grids")
    q=m[:,:4]
    more=m[:,4:-1]
    pool=m[:,-1]
    initial=q.mean(1)
    s=np.asarray(SCALES)
    # Center all features at a measured pooled statistic. A learned
    # residual cannot infer a new lighting pattern from author identity.
    def stats(z):
        mean=z.mean(1)
        sd=np.sqrt(np.mean((z-mean[:,None,:])**2,axis=1))
        quartile,med,upper=np.quantile(z,[.25,.5,.75],axis=1)
        return [(mean-pool)/s,(med-mean)/s,sd/s,(upper-quartile)/s,
                (upper+quartile-2*mean)/s]
    v=stats(q)
    k=stats(more)
    y0=np.moveaxis(np.quantile(more,[.25,.5,.75],axis=1),0,2)
    # Empirical interval width, centred on the pooled estimator.
    center=y0+pool[:,:,None]-y0[:,:,1:2]
    inputs=[np.ones_like(pool),*v[:4],*k[:4]]
    if model!="shrink":
        inputs.extend([v[4],k[4],np.log1p(k[2]),np.sqrt(k[2]),np.abs(pool-initial)/s])
    if model=="mixed":
        for j in range(len(odin.NAMES)):
            inputs.append(np.broadcast_to(np.log1p(k[2][:,j:j+1]),pool.shape))
        inputs.append(np.log1p(np.abs(pool)/s))
        inputs.append(np.tanh((pool-initial)/s))
    a=np.stack(inputs,axis=2).clip(-22,22)
    return a,center,initial,pool,y0


def train(rows,config,device):
    import torch
    ver,mode,ridge=config
    matrix,offset,_,_,_=design(rows,mode)
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float64,device=device)
    x=tensor(matrix)
    y=tensor([r['field'] for r in rows])
    wt=tensor(odin.groups(rows))
    scale=tensor(SCALES)[None,:,None]
    residual=(y.unsqueeze(2)-tensor(offset))/scale
    q=tensor(odin.QUANTILES)
    # Independent quantile heads, all seven statistics handled as a batch.
    beta=torch.zeros((x.shape[1],x.shape[2],3),device=device,dtype=x.dtype,requires_grad=True)
    opt=torch.optim.Adam([beta],lr=.035,foreach=False)
    xt=x.transpose(1,0)
    for i in range(350):
        if i in [130,250,315]:
            opt.param_groups[0]["lr"]*=.32
        opt.zero_grad(set_to_none=True)
        diff=residual-torch.bmm(xt,beta).transpose(1,0)
        err=torch.maximum(q*diff,(q-1)*diff)
        loss=torch.dot(wt,err.sum((1,2))) + ridge*beta.square().sum()
        loss.backward()
        opt.step()
    if not torch.isfinite(beta).all():
        raise RuntimeError("Non-finite model")
    return dict(format=FORMAT,version=ver,mode=mode,seed=phase.SEED,rounds=phase.ROUNDS,
                ridge=ridge,scales=SCALES,targets=odin.NAMES,beta=beta.detach().cpu().numpy().round(10).tolist())


def evaluate(model,rows,base):
    inputs=np.flatnonzero([r["phase"] is not None for r in rows])
    subset=[rows[i] for i in inputs]
    x,initial,mean,pool,dither=design(subset,model["mode"])
    result=base.copy()
    pred=initial+np.einsum("ijk,jkt->ijt",x,np.asarray(model["beta"]))*np.asarray(model["scales"])[None,:,None]
    result[inputs]=odin.clamp(pred)
    alternatives={k:base.copy()for k in ('mean','pooled','four','dither','ditherCentered')}
    for name,c in zip(['mean','pooled','four','dither','ditherCentered'],[
        mean[:,:,None],pool[:,:,None],
        np.moveaxis(np.quantile(np.asarray([r['views4'] for r in subset]),[.25,.5,.75],axis=1),0,2),
        dither,odin.clamp(initial)],strict=True):
        alternatives[name][inputs]=c
    scores={k:odin.metrics(rows,a) for k,a in dict(estimate=result,original=base,**alternatives).items()}
    def gains(name,err):
        return odin.reduce_mae(np.asarray(scores[name][err]),np.asarray(scores["estimate"][err]))
    original,raw,pooled=[gains(k,"mae")for k in ('original','mean','pooled')]
    p0,p4,p20,p20c=[gains(k,"pinball")for k in ('original','four','dither','ditherCentered')]
    summary={
        "versus13":float(original.mean()),"versusMean":float(raw.mean()),
        "versusPooled":float(pooled.mean()),"pinballVs13":float(p0.mean()),
        "pinballVsQuartiles":float(p4.mean()),"pinballVsDither":float(p20.mean()),
        "pinballVsDitherCentered":float(p20c.mean())}
    n=odin.base.counts(rows)
    gates={"improved":original.mean()>=POLICY["maeVs13"] and original.min()>=0 and p0.mean()>=POLICY["pinballVs13"],
        "mean":raw.mean()>=POLICY["meanGainVsMean"] and raw.min()>=-POLICY["maxDropVsMean"],
        "pooled":pooled.mean()>=POLICY["gainVsPooled"] and pooled.min()>=-POLICY["maxDropVsPooled"],
        "quartiles":p4.mean()>=POLICY["pinballVsQuartiles"] and p4.min()>=-POLICY["maxPinballDropVsQuartiles"],
        "dither":min(p20.mean(),p20c.mean())>=POLICY["pinballVsDither"],
        "n":n["authors"]>=POLICY["minAuthors"]}
    return dict(n=n,fallback=len(rows)-len(inputs),metrics=scores,summary=summary,
                passed=bool(all(gates.values())),failed=[k for k,v in gates.items() if not v]),result


def fit(args):
    import torch
    torch.set_num_threads(1)
    if args.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.05)
        torch.backends.cuda.matmul.allow_tf32=False
    folder=args.out
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"locked.json").exists():
        raise ValueError("Use a fresh directory for a new trial")
    obs,features=args.observations,args.phase
    a=bundle(obs,features,"train")
    dev=bundle(obs,features,"validation")
    odin.check_splits(a,dev)
    train_rows=[r for r in a if r["phase"] is not None]
    original=json.loads(ORIGINAL.read_text("utf8"))
    base=odin.triples(original,dev)
    report=dict(backend=args.device,torch=torch.__version__,targets=odin.NAMES,policy=POLICY,
                n=odin.base.counts(train_rows),baseline=odin.digest(ORIGINAL),
                observations=odin.digest(obs),features=odin.digest(features),trials=[])
    accepted=[]
    for config in CONFIG:
        start=time.monotonic()
        model=train(train_rows,config,args.device)
        dev_metrics,_=evaluate(model,dev,base)
        report["trials"].append(dict(version=config[0],validation=dev_metrics,seconds=round(time.monotonic()-start,3)))
        print(config[0],dev_metrics['passed'],dev_metrics['failed'],
              [round(v,3) for v in dev_metrics['summary'].values()],flush=True)
        if dev_metrics['passed']:
            accepted.append((dev_metrics["summary"]["pinballVsDitherCentered"],config[0],model))
    if args.device=="cuda":
        report["peakMiB"]=round(torch.cuda.max_memory_allocated()/1048576,2)
    if accepted:
        _,name,model=max(accepted)
        odin.write(folder/"candidate.json",model,small=True)
        report.update(chosen=name,sha=odin.digest(folder/"candidate.json"))
    odin.write(folder/"locked.json",report)


def audit(args):
    meta=json.loads((args.out/"locked.json").read_text("utf8"))
    if not meta.get("chosen"):
        raise ValueError("No candidate passed development")
    for path,k in [(ORIGINAL,"baseline"),(args.observations,"observations"),(args.phase,"features"),
                   (args.out/"candidate.json","sha")]:
        if odin.digest(path)!=meta[k]:
            raise ValueError("Locked input mismatch")
    if meta["policy"]!=POLICY:
        raise ValueError("Evaluation rules changed")
    model=json.loads((args.out/"candidate.json").read_text("utf8"))
    original=json.loads(ORIGINAL.read_text("utf8"))
    train_rows=bundle(args.observations,args.phase,"train")
    dev=bundle(args.observations,args.phase,"validation")
    splits={"regression":bundle(args.observations,args.phase,"test")}
    if args.external:
        obs,feat=args.external
        splits["prospective"]=bundle(Path(obs),Path(feat))
    odin.check_splits(train_rows,dev,*splits.values())
    report={"selection":meta,"results":{}}
    for k,rows in splits.items():
        base=odin.triples(original,rows)
        result,y=evaluate(model,rows,base)
        result["paired"]=paired(rows,y,base)
        if k=="prospective":
            if result["n"]["authors"]<POLICY["minProspectiveAuthors"]:
                result["failed"].append("prospectiveSize")
            if result["paired"]["pinballVsQuartilesCI95"][0]<=0:
                result["failed"].append("intervalCI")
            result["passed"]=not result["failed"]
        report["results"][k]=result
        print(k,result["n"],result["failed"],[round(v,3)for v in result["summary"].values()],flush=True)
    report["decision"]="review" if "prospective" in splits and all(r["passed"] for r in report["results"].values()) else "research-only"
    odin.write(args.out/("audit.json" if args.external else "regression.json"),report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["fit","audit"])
    parser.add_argument("observations",type=Path)
    parser.add_argument("phase",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--external",nargs=2,metavar=("OBSERVATIONS","PHASE"))
    args=parser.parse_args()
    (fit if args.mode=="fit" else audit)(args)
