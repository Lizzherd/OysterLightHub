"""Fit non-parametric surface priors. Never treat a single photo as a controlled relighting pair.

Portrait groups only contain weakly segmented background observations.
MIT ground truth and multi-direction luminance are kept in a separate model.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from fit import partition, weighted_quantile

VERSION="1.0.0"
HOLD={"west","joy","marlborough"}
LABELS={
    "background":["relativeLuma","highlightSpan","shadowSpan","relativeRB","vsPerson"],
    "landscape":["relativeLuma","highlightSpan","shadowSpan","relativeRB"],
    "materials":["directionRange","directionRangeTail","highlightSpan","temporaryBrightPercent","medianLuma"]
}

def read(p):
    return [json.loads(s)for s in p.read_text("utf8").splitlines()if s.strip()]

def dump(directory,file,value):
    directory.mkdir(exist_ok=True,parents=True)
    target=directory/file
    tmp=target.with_suffix(".partial")
    tmp.write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    tmp.replace(target)

def collect(rows,key):
    field="materials"if key=="materials"else "background"
    idkey="group"if key=="materials"else "author"
    records=[]
    for r in rows:
        if key=="materials" and r["directions"]!=25:raise ValueError("Unexpected lighting series")
        for label,values in r[field].items():
            if len(values)!=len(LABELS[key]) or not np.isfinite(values).all():raise ValueError("Unexpected target")
            records.append((r[idkey],label,values))
    info=dict(images=len(rows),usable=sum(bool(r[field])for r in rows),regions=len(records),
              groups=len({r[0] for r in records}))
    if key=="materials":info["illuminations"]=len(rows)*25
    return records,info

def bands(records):
    counts=Counter(r[0] for r in records)
    # Dampen the contribution of long series by the same author/building.
    weights=np.array([counts[r[0]]**-.5 for r in records])
    values=np.array([r[2]for r in records])
    return weighted_quantile(values,weights).round(3)

def scores(records,base,classes,targets):
    # Average absolute error by group, then average groups. Retain misses in
    # the comparison, using the same training constant for unsupported cases.
    err=defaultdict(list)
    matched=0
    for group,label,target in records:
        v=classes.get(label,{})
        matched+=bool(v)
        pred=np.asarray([v.get(k,base[j])[1]for j,k in enumerate(targets)])
        truth=np.asarray(target)
        err[group].append([abs(truth-base[:,1]),abs(truth-pred)])
    if not err:return None
    bygroup=np.stack([np.mean(x,axis=0)for x in err.values()])
    a,b=bygroup.mean(0)
    gains=100*(1-b/np.maximum(a,1e-8))
    return dict(regions=len(records),covered=matched,groups=len(err),meanReductionPercent=round(float(gains.mean()),2),
       metrics={k:dict(baseMAE=round(float(a[j]),3),modelMAE=round(float(b[j]),3),
       reductionPercent=round(float(gains[j]),2),groupsImproved=int((bygroup[:,1,j]<bygroup[:,0,j]).sum()))
       for j,k in enumerate(targets)})

def fit_group(data,key):
    targets=LABELS[key]
    observations,counts={},{}
    material=key=="materials"
    for split,rows in data.items():
        observations[split],counts[split]=collect(rows,key)
    groups={k:{r[0] for r in v}for k,v in observations.items()}
    for i,k in enumerate(groups):
        for other in list(groups)[i+1:]:
            if groups[k]&groups[other]:raise ValueError("Overlapping assignments "+k+" / "+other)
    baseline=bands(observations["train"])
    fitted={}
    detail={}
    # Only training data define the candidate distributions.
    minimum,authors=(28,4)if material else (40,15)
    train=observations["train"]
    for label in sorted({r[1]for r in train}):
        rows=[r for r in train if r[1]==label]
        n=len({r[0]for r in rows})
        detail[label]=dict(regions=len(rows),groups=n)
        if len(rows)>=minimum and n>=authors:
            fitted[label]=dict(zip(targets,bands(rows).tolist(),strict=True))
    # Freeze the policy before looking at any held-out records. Validation
    # picks an entire metric across all classes, never individual test cases.
    validation=scores(observations["validation"],baseline,fitted,targets)
    selected=[k for k,m in validation["metrics"].items() if m["reductionPercent"]>=1]
    live={k:{name:v[name]for name in selected} for k,v in fitted.items()if selected}
    evaluated={k:scores(v,baseline,live,targets)for k,v in observations.items()if k!="train"}
    model=dict(features=selected,classes={k:dict(**detail[k],bands=v) for k,v in live.items()})
    result=dict(splits=counts,minimumRegions=minimum,minimumGroups=authors,trainingCounts=detail,
       trainingBaseline={k:baseline[i].tolist()for i,k in enumerate(targets)},
       validationCandidate=validation,minimumGainPercent=1,selected=selected,evaluation=evaluated)
    print(key,"classes",len(live),"targets",selected,"gains",[(k,x["meanReductionPercent"])for k,x in evaluated.items()if x],flush=True)
    return model,result

def author_split(rows):
    return {s:[r for r in rows if partition(r["author"])==s]for s in ("train","validation","test")}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--landscape-only",action="store_true",help="Separate local file. Never mixed into public portrait scores.")
    args=p.parse_args()
    root=args.root
    if args.landscape_only:
        rows=read(root/"nature-surfaces.ndjson")
        data,report=fit_group(author_split(rows),"landscape")
        dump(args.output,"landscape-local.json",dict(version=VERSION,landscape=data))
        dump(args.output,"landscape-check.json",report)
        return
    photos=read(root/"clean12-base-surfaces.ndjson")
    art=read(root/"art-clean-surfaces.ndjson")
    ext=read(root/"clean12-external-surfaces.ndjson")
    scenes=read(root/"realIllumination"/"train.ndjson")
    independent=read(root/"realIllumination"/"test.ndjson")
    portrait=author_split(photos)
    aux=author_split(art)
    portrait["train"]+=aux["train"]
    portrait["external"]=ext
    portrait["artHoldout"]=aux["validation"]+aux["test"]
    # Make all measurements from the same physical room inseparable.
    mixed=dict(train=[r for r in scenes if r["group"]not in HOLD],validation=[r for r in scenes if r["group"]in HOLD],test=independent)
    background,report=fit_group(portrait,"background")
    materials,check=fit_group(mixed,"materials")
    version=dict(name="Yggdrasil",version=VERSION)
    model=dict(**version,format="OysterLightLab/SurfaceLight/1",units="display-0-255 except Percent",quantiles=[.25,.5,.75],background=background,materials=materials)
    info=dict(**version,sources={key:collect(rows,"background")[1]for key,rows in (("cos",photos),("art",art),("external",ext))},
              auxiliaryTraining=collect(aux["train"],"background")[1],background=report,materials=check)
    dump(args.output,"surface-model.json",model)
    dump(args.output,"surface-validation.json",info)

if __name__=="__main__":main()
