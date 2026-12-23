"""Measure regional changes under controlled, physical front-hemisphere lights.

The Yale study is a research evaluation. Use the local-only derived weights
only for held-out photometric tests. The released app needs no face pixels,
landmarks, fitted data or photos from this study.
"""
import argparse
from collections import defaultdict, Counter
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import zipfile

import cv2 as cv
import numpy as np


PROTOCOL="OysterLightLab/DirectionalFace/1"
SHA_YALE="0e999996010683b692037965ef3f23c2e5ed2c4affa11b8e9b5e02313daa1316"
# Normalized by distance between eyes horizontally and eyes to mouth vertically.
# Direction of X,Y is camera-right, down. Only medians, no identity features.
PATCHES={
    "outerCheek":(.63,.53,.105,.125),
    "upperCheek":(.43,.39,.09,.089),
    "innerCheek":(.258,.51,.078,.092),
    "temple":(.728,.08,.066,.098),
    "sideNose":(.136,.474,.049,.103),
    "lowerCheek":(.506,.928,.107,.13),
    "underEye":(.41,.205,.093,.052),
    "brow":(.442,-.162,.116,.06),
}
CENTER={
    "bridge":(0,.258,.052,.102),
    "nose":(0,.527,.069,.053),
    "underNose":(0,.738,.082,.045),
    "chin":(0,1.325,.16,.078),
    "forehead":(0,-.312,.216,.085)
}
LABELS=[side+key[0].upper()+key[1:] for key in PATCHES for side in ["left","right"]]+list(CENTER)
PAIRS=[(2*k,2*k+1)for k in range(len(PATCHES))]
YALE_ANGLE_TEST={(20,10),(15,20),(20,-40),(35,40),(50,0),(60,-20),(70,45),(0,-35)}
POLICY={"minFaces":8,"minUnseenMAEGain":8.,"minSignAgreement":.85,
        "minGap":.18,"clip":1.4,"maxAbsAzimuth":70,"maxAbsElevation":45,
        "minTransferGroups":3,"minTransferSign":.78,"minTransferGain":0.}
CANDIDATES=[
    ("1.0.0-rc.1","quadratic",.4,1),
    ("1.0.0-rc.2","cubic",1.5,1),
    ("1.0.0-rc.3","local",.6,2),
    ("1.0.0-rc.4","local",.2,1)
]


def digest(path):
    with path.open('rb') as f:
        h=sha256()
        while data:=f.read(1048576):
            h.update(data)
        return h.hexdigest()


def save(file,data):
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp=file.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    tmp.replace(file)


def split(group):
    # The first ten subjects belong to the original database, the rest to
    # the extended study. Block allocation covers both camera populations.
    n=int(group)%5
    return "test" if n==0 or group in (19,24,29) else ("dev" if n==3 else "train")


def sample(frame,xy=None):
    if xy is None:
        mx,my,gap,span,ux,uy=84,48,86,96,1.,0.
    else:
        a,b,n,c,d=xy
        gap=np.linalg.norm(b-a)
        ux,uy=(b-a)/gap
        mx,my=(a+b)*.5
        span=((c[1]+d[1])*.5-my)*ux-((c[0]+d[0])*.5-mx)*uy
    h,w=frame.shape
    def patch(p):
        x,y,rx,ry=p
        r=1.06*math.hypot(rx*gap,ry*span)
        cx=mx+ux*gap*x-uy*span*y
        cy=my+uy*gap*x+ux*span*y
        x0,x1=max(0,math.floor(cx-r)),min(w,math.ceil(cx+r))
        y0,y1=max(0,math.floor(cy-r)),min(h,math.ceil(cy+r))
        if x1<=x0 or y1<=y0:return float('nan')
        v,u=np.ogrid[y0:y1,x0:x1]
        u=u+.5-cx
        v=v+.5-cy
        q=((u*ux+v*uy)/(rx*gap))**2 + ((v*ux-u*uy)/(ry*span))**2
        a=frame[y0:y1,x0:x1][q<=1.]
        return float(np.median(a)) if a.size>6 and a.size>=math.pi*rx*ry*span*gap*.63 else np.nan
    vals=[patch((s*x,y,rx,ry)) for x,y,rx,ry in PATCHES.values() for s in [-1,1]]
    return np.asarray(vals+[patch(p)for p in CENTER.values()])


def normalize(v):
    # A soft floor avoids dividing by a nearly black eye socket. Removing
    # the median exposure approximates relative shape, not measured lux.
    base=np.median(v)
    if base<6 or not np.isfinite(v).all():
        return None
    return np.log2((v+.16*base)/(1.16*base))


def differences(ref,lights,group,setting):
    out=[]
    a=normalize(ref)
    if a is None:
        return []
    for (az,el),raw in lights.items():
        if not az and not el:
            continue
        b=normalize(raw)
        if b is None:continue
        k=(abs(az),el)
        out.append(dict(az=az,el=el,change=np.clip(b-a,-POLICY["clip"],POLICY["clip"]).round(6).tolist(),
                        group=int(group),view=setting,novel=k in YALE_ANGLE_TEST))
    return out


def yale(path):
    if digest(path)!=SHA_YALE:raise ValueError("Yale input archive changed")
    tables=defaultdict(dict)
    total=0
    with zipfile.ZipFile(path)as z:
        for f in z.infolist():
            m=re.fullmatch(r'yaleB(\d\d)_P00A([+-]\d{3})E([+-]\d\d)\.pgm',Path(f.filename).name)
            if not m:continue
            total+=1
            idx,a,e=map(int,m.groups())
            if abs(a)>70 or abs(e)>45:continue
            if f.file_size!=32271:raise ValueError("Expected Yale face crop")
            im=cv.imdecode(np.frombuffer(z.read(f),np.uint8),0)
            if im.shape!=(192,168):raise ValueError("Wrong shape")
            # Yale positive is subject-right, hence negative camera X.
            if (-a,e) in tables[idx]:raise ValueError("Repeated angle")
            tables[idx][-a,e]=sample(im)
    data=[]
    for k,table in sorted(tables.items()):
        data.extend(differences(table[0,0],table,k,"P00"))
    return dict(format=PROTOCOL,source="YaleB",photos=total,groups=len(tables),rows=data)


def polar(folder,angles,detector):
    # Use only directions documented in the published table and the near
    # frontal C11 view. Archives are the independent units, not expressions.
    cv.setNumThreads(1)
    det=cv.FaceDetectorYN.create(str(detector),"",(750,1024),.68,.3,1500)
    flags=Counter()
    d={}
    for line in angles.read_text('utf8').splitlines():
        file,_,e,a=line.split()
        x,y=float(a),float(e)
        if abs(x)>70 or abs(y)>45:continue
        if (x,y) in d:raise ValueError("Duplicate direction")
        d[x,y]=file
    data=[]
    for j,p in enumerate(sorted(folder.glob('POLAR-*.zip'))):
        with zipfile.ZipFile(p)as z:
            by={f.filename:f for f in z.infolist() if f.filename.endswith('.jpg')}
            for setting in ('01','03','05','07'):
                prefix=setting+'/C11/'
                def decode(a,e):
                    f=by[prefix+d[a,e]]
                    if f.file_size>12000000:raise ValueError("Unexpected size")
                    v=cv.imdecode(np.frombuffer(z.read(f),np.uint8),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION)
                    if v.shape!=(750,1024):raise ValueError("Unexpected camera")
                    return cv.rotate(v,cv.ROTATE_90_CLOCKWISE)
                ref=decode(0,0)
                anchors=det.detect(cv.cvtColor(ref,cv.COLOR_GRAY2BGR))[1]
                if anchors is None or len(anchors)!=1:
                    flags["missing"]+=1
                    continue
                f=anchors[0]
                pts=f[4:14].reshape(5,2).astype(float)
                a,b,n,c,r=pts
                g=np.linalg.norm(a-b)
                if f[-1]<.8 or g<65 or abs(a[1]-b[1])>.16*g or abs(n[0]-(a[0]+b[0])/2)>.2*g:
                    flags["pose"]+=1
                    continue
                records={k:sample(decode(*k),pts)for k in d}
                flags["photos"]+=len(records)
                data.extend(differences(records[0,0],records,j,setting))
    return dict(format=PROTOCOL,source="POLAR",counts=dict(flags),rows=data,angleHash=digest(angles))


def basis(name,az,el):
    x=np.sin(np.radians(az))*np.cos(np.radians(el))
    u=np.sin(np.radians(el))
    z=np.cos(np.radians(az))*np.cos(np.radians(el))
    a=[x,u,z-1,x*x,u*u,x*u,x*(z-1),u*(z-1)]
    if name in ("cubic","local"):
        a.extend([x**3,u**3,x*x*u,x*u*u,x*x*(z-1),u*u*(z-1)])
    if name=="local":
        for d in (-.86,-.45,0,.45,.86):
            for h in (-.58,0,.58):
                a.append(np.exp(-3.8*((d-x)**2+(h-u)**2))-math.exp(-3.8*(d*d+h*h)))
    return np.stack(a,axis=1)


def arrays(rows):
    if not rows:raise ValueError("Empty lighting split")
    group,i,c=np.unique([r["group"] for r in rows],return_inverse=True,return_counts=True)
    a,e=np.asarray([(r["az"],r["el"])for r in rows]).T
    v=np.asarray([r["change"]for r in rows],float)
    w=1./(c[i]*len(group))
    return a,e,v,w


def fit(rows,config,device):
    import torch
    ver,kind,ridge,n=config
    az,el,t,w=arrays(rows)
    perm=np.arange(t.shape[1])
    for l,r in PAIRS:perm[l],perm[r]=r,l
    x0=basis(kind,az,el)
    x=np.concatenate([x0,basis(kind,-az,el)])
    y=np.concatenate([t,t[:,perm]])
    w=np.tile(w*len(rows)*.5,2)
    def tensor(a):return torch.as_tensor(a,dtype=torch.float64,device=device)
    x,y,weight=tensor(x),tensor(y),tensor(w)
    # Per-patch smooth Huber-like reweighting, with a common anchor at zero.
    eye=torch.eye(x.shape[1],device=device,dtype=x.dtype)
    robust=1.
    for _ in range(n+1):
        scaled=(weight[None,:]*robust).expand(y.shape[1],-1)[:,:,None]*x[None,:,:]
        coef=torch.linalg.solve(scaled.transpose(1,2)@x+ridge*eye,scaled.transpose(1,2)@y.T[:,:,None])[:,:,0].T
        robust=torch.rsqrt(1+((x@coef-y).T/.24)**2)
    if not bool(torch.isfinite(coef).all()):raise ValueError("Nonfinite response")
    return dict(version=ver,kind=kind,ridge=ridge,robust=n,terms=coef.cpu().numpy().round(9).tolist(),
                format=PROTOCOL,labels=LABELS)


def predict(net,az,el):
    return np.clip(basis(net["kind"],az,el)@net["terms"],-POLICY["clip"],POLICY["clip"])


def control(rows,inputs):
    """A no-training baseline and a strong lookup baseline."""
    az,el,t,w=arrays(rows)
    a,e,y,wt=arrays(inputs)
    # Per-direction medians from training persons only, interpolated using
    # the three nearest distinct directions (exact match when available).
    where=np.stack((a,e),axis=1)
    unique=np.unique(where,axis=0)
    ref=np.stack([np.median(y[(where==k).all(1)],axis=0)for k in unique])
    new=np.stack((az,el),axis=1)
    dist=np.sum(((new[:,None]-unique[None,:])/30.)**2,axis=2)
    ids=np.argsort(dist,axis=1)[:,:3]
    inv=1./np.maximum(1e-8,np.take_along_axis(dist,ids,axis=1))
    nearest=np.sum(ref[ids]*(inv/inv.sum(1)[:,None])[:,:,None],axis=1)
    mag=np.sin(np.radians(az))*np.cos(np.radians(el))
    up=np.sin(np.radians(el))
    # Smooth side-to-side light and a gentle vertical attenuation.
    plane=np.zeros_like(t)
    for i,(_, (x,ypos,_,_)) in enumerate(PATCHES.items()):
        for k,side in enumerate([-1.,1.]):
            plane[:,i*2+k]=mag*x*side - .42*up*(ypos-.5)
    for i,(_,(_,ypos,_,_)) in enumerate(CENTER.items()):
        plane[:,len(PAIRS)*2+i]=-.42*up*(ypos-.5)
    return plane,nearest


def summary(rows,net,inputs):
    az,el,y,w=arrays(rows)
    pred=predict(net,az,el)
    base,simple=control(rows,inputs)
    def overall(v):
        return float(w@np.mean(np.abs(v-y),axis=1))
    m,plane,nearest=map(overall,[pred,base,simple])
    def ratio(a):return 100*(1-m/a) if a else None
    def signed(i,j):
        true=y[:,j]-y[:,i]
        result=pred[:,j]-pred[:,i]
        strong=np.abs(true)>=POLICY["minGap"]
        decisive=np.abs(result)>=POLICY["minGap"]
        paired=strong&decisive
        def frac(a,b):return float(w@a/(w@b)) if w@b else None
        return dict(n=int(paired.sum()),agreement=frac(paired&(true*result>0),paired),
                    recall=frac(paired,strong),evidence=frac(paired,decisive),
                    triggered=float(w@decisive),mae=float(w@np.abs(result-true)))
    evidence={k:signed(*pair)for k,pair in zip(PATCHES,PAIRS)}
    evidence["noseVsUnder"]=signed(LABELS.index("underNose"),LABELS.index("nose"))
    evidence["foreheadVsChin"]=signed(LABELS.index("chin"),LABELS.index("forehead"))
    evidence["bridgeVsNose"]=signed(LABELS.index("bridge"),LABELS.index("nose"))
    n=len(set(r["group"]for r in rows))
    by=[]
    for group in sorted({r["group"]for r in rows}):
        ix=[i for i,r in enumerate(rows)if r["group"]==group]
        by.append([np.abs(v[ix]-y[ix]).mean()for v in [pred,base,simple]])
    trials=np.random.default_rng(907).multinomial(n,[1./n]*n,size=2500)/n@np.asarray(by)
    def ci(i):return np.quantile(100*(1-trials[:,0]/trials[:,i]),[.025,.975]).round(4).tolist()
    return dict(groups=n,pairs=len(rows),directions=len(set(zip(az,el))),mae=m,plane=plane,
                nearest=nearest,zero=overall(np.zeros_like(y)),gainVsPlane=ratio(plane),
                gainVsNearest=ratio(nearest),gainVsPlaneCI95=ci(1),gainVsNearestCI95=ci(2),
                contrasts=evidence,patchMAE=(w@np.abs(pred-y)).round(6).tolist())


def select(path,out,device):
    import torch
    torch.set_num_threads(1)
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.05)
    if (out/"locked.json").exists():raise ValueError("Use a new folder")
    table=json.loads(path.read_text("utf8"))
    def subset(s):
        return [r for r in table["rows"]if split(r["group"])==s and (r["novel"]==(s=="dev"))]
    train,dev=subset("train"),subset("dev")
    assert not {r["group"]for r in train}&{r["group"]for r in dev}
    report=dict(format=PROTOCOL,policy=POLICY,primary="gainVsNearest",database=table["source"],
                rowHash=digest(path),backend=device,torch=str(torch.__version__),train={
                    "groups":len({r["group"]for r in train}),"directions":len({(r["az"],r["el"])for r in train}),
                    "pairs":len(train)},choices=[])
    passing=[]
    for cfg in CANDIDATES:
        net=fit(train,cfg,device)
        metrics=summary(dev,net,train)
        accepted=bool(metrics['gainVsPlane']>=POLICY["minUnseenMAEGain"] and
                      metrics["gainVsNearest"]>0 and
                      metrics["contrasts"]["upperCheek"]["agreement"]>=POLICY["minSignAgreement"])
        print(cfg[0],metrics["gainVsPlane"],metrics["gainVsNearest"],accepted,flush=True)
        report["choices"].append(dict(version=cfg[0],dev=metrics,accepted=accepted))
        if accepted:
            passing.append((metrics["gainVsNearest"],cfg[0],net))
    if device=="cuda":report["peakMiB"]=round(torch.cuda.max_memory_allocated()/1048576,3)
    if passing:
        _,ver,net=max(passing)
        save(out/"net.json",net)
        report.update(selected=ver,sha=digest(out/"net.json"))
    save(out/"locked.json",report)


def checks_on_side(rows):
    """Post hoc screen-side diagnostic, independent of the regressor.

    Compare against the frontal reference on both cheeks. Never turn a
    change in relative brightness into an absolute exposure instruction.
    """
    az,el,y,_=arrays(rows)
    a,b=PAIRS[list(PATCHES).index("upperCheek")]
    summary={}
    for name,mask in (("left",az<=-20),("right",az>=20)):
        relative=(y[:,b]-y[:,a])*np.sign(az)
        summary[name]=dict(n=int(mask.sum()),expectedSign=int((mask&(relative>0)).sum()),
                           aboveGap=int((mask&(relative>=POLICY["minGap"])).sum()))
    i=LABELS.index("nose")
    j=LABELS.index("underNose")
    for name,mask in (("low",el<=-15),("high",el>=15)):
        relative=(y[:,i]-y[:,j])*np.sign(el)
        summary[name]=dict(n=int(mask.sum()),noseAboveUnderSign=int((mask&(relative>0)).sum()))
    return summary


def audit(path,out,external):
    report=json.loads((out/"locked.json").read_text("utf8"))
    if not report.get("selected"):raise ValueError("No candidate qualified")
    if report["policy"]!=POLICY or report["rowHash"]!=digest(path) or report["sha"]!=digest(out/"net.json"):
        raise ValueError("Inputs or controls changed")
    net=json.loads((out/"net.json").read_text("utf8"))
    table=json.loads(path.read_text("utf8"))
    train=[r for r in table["rows"] if split(r["group"])=="train" and not r["novel"]]
    test=[r for r in table["rows"] if split(r["group"])=="test"]
    report["descriptiveOnly"]={"internal":checks_on_side(test)}
    report["heldOut"]={k:summary([r for r in test if r["novel"]==flag],net,train)
                       for k,flag in (("newAngles",True),("knownAngles",False))}
    new=report["heldOut"]["newAngles"]
    checks=dict(enoughGroups=new["groups"]>=POLICY["minFaces"],
                generalization=new["gainVsPlane"]>=POLICY["minUnseenMAEGain"] and new["gainVsNearestCI95"][0]>0,
                upperCheek=new["contrasts"]["upperCheek"]["agreement"]>=POLICY["minSignAgreement"])
    if external:
        source=json.loads(external.read_text("utf8"))
        if source["source"]!="POLAR" or source["format"]!=PROTOCOL:
            raise ValueError("Unknown transfer input")
        extra=summary(source["rows"],net,train)
        report["descriptiveOnly"]["transfer"]=checks_on_side(source["rows"])
        report["transfer"]={**extra, "coverage":source["counts"],"angleHash":source["angleHash"]}
        checks["transfer"]=(extra["groups"]>=POLICY["minTransferGroups"] and
                            extra["contrasts"]["upperCheek"]["agreement"]>=POLICY["minTransferSign"]
                            and extra["gainVsPlane"]>=POLICY["minTransferGain"])
    report["checks"]=checks
    # Always keep research-derived coefficients out of the shipping code.
    report["decision"]="qualitative-review" if checks.get("transfer") and all(checks.values()) else "research-only"
    print(report["selected"],checks,report["decision"])
    for k,v in report["heldOut"].items():
        print(k,v["pairs"],v["gainVsNearest"],v["contrasts"]["upperCheek"]["agreement"])
    save(out/("report.json" if external else "internal.json"),report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_subparsers(dest="mode",required=True)
    y=mode.add_parser("yale")
    y.add_argument("archive",type=Path)
    el=mode.add_parser("polar")
    el.add_argument("folder",type=Path)
    el.add_argument("angles",type=Path)
    el.add_argument("detector",type=Path)
    f=mode.add_parser("fit")
    f.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    a=mode.add_parser("audit")
    a.add_argument("--external",type=Path)
    for sub in (y,el,f,a):
        sub.add_argument("data",type=Path)
    for sub in (f,a):
        sub.add_argument("out",type=Path)
    args=p.parse_args()
    cv.setNumThreads(1)
    if args.mode in ("yale","polar"):
        data=yale(args.archive)if args.mode=="yale"else polar(args.folder,args.angles,args.detector)
        print(data["source"],len(data["rows"]),data.get("counts"))
        save(args.data,data)
    elif args.mode=="fit":
        select(args.data,args.out,args.device)
    else:
        audit(args.data,args.out,args.external)
