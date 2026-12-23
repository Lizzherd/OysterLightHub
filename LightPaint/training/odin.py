"""Odin. Estimate global lighting intervals on a grid disjoint from the scoring grid.

Run 'prepare' on an image manifest and its precomputed observations, then
'fit' without any new blind labels. 'audit' evaluates a locked candidate.
Only numerical summaries and decision trees may be shared.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import fit as base
from near_duplicates import image
from upgrade import LIMITS, export_booster

FORMAT = 'OysterLightLab/Odin/1'
ASSETS = Path(__file__).resolve().parents[1] / 'assets'
BASE = ASSETS / 'portrait-model.json'
NAMES = base.TARGETS['field']
FEATURES = base.FEATURES + [
    'shadowP10','brightP85','brightP97','peak','upperSpread','tailSpread',
    'over230','over250','redHigh','redLow','redMid','chromaLow','chromaHigh',
    'signTop','signBottom','sideRange','sideMeanGap','topMeanGap','centerSpread',
    'borderSpread','meanDeviation','stepMedian','stepP75','stepP95','stepMean',
    'tileContrast','tileRange','sparseColorGap','sparseLumaGap'
]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def baseline_hashes():
    # Original Windows trial locks used CRLF. The published text has LF.
    # Permit exactly those two line-ending conventions, keeping model checks
    # on the candidate and private images byte-exact.
    data = BASE.read_bytes().replace(b'\r\n', b'\n')
    return (hashlib.sha256(data).hexdigest(), hashlib.sha256(data.replace(b'\n', b'\r\n')).hexdigest())


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(s) for s in f if s.strip()]


def write(path, obj, *, small=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    text=json.dumps(obj, indent=None if small else 2, separators=(',', ':') if small else None, allow_nan=False, ensure_ascii=False)
    path.write_bytes((text+'\n').encode('utf8'))


def q(a, percentile):
    v=a.ravel()
    i=(len(v)-1)*percentile//100
    return int(np.partition(v,i)[i])


def features(bgr):
    """Use 24 x 24 cell centres. No pixel overlaps a 48 x 48 scoring centre."""
    h,w=bgr.shape[:2]
    if min(w,h)<96:
        raise ValueError('Need 96 pixels on each side for disjoint sampling')
    coord=np.arange(1,48,2,dtype=np.int64)
    pixels=bgr[np.ix_(coord*h//48,coord*w//48)].astype(np.float64)
    b,g,r=pixels.transpose(2,0,1)
    y=np.floor(.2126*r+.7152*g+.0722*b+.5).astype(np.int32)
    red=(r-b).astype(np.int32)
    chroma=(pixels.max(2)-pixels.min(2)).astype(np.int32)
    center=y[6:18,6:18]
    edge=np.ones_like(y,bool)
    edge[4:-4,4:-4]=False
    border=y[edge]
    left,right,top,bottom=y[:,:8],y[:,-8:],y[:8,:],y[-8:,:]
    out=[*[q(y,p)for p in (5,25,50,75,95,99)],q(center,50),q(border,50),
         q(top,50)-q(bottom,50),abs(q(left,50)-q(right,50)),q(red,50),
         q(chroma,50),q(chroma,90),q(red,90)-q(red,10)]
    warm=y>=out[3]
    low=y<=out[1]
    steps=np.concatenate([np.abs(np.diff(y,axis=i)).ravel() for i in (0,1)])
    tiles=y.reshape(4,6,4,6).sum((1,3))
    gap=abs(q(left,80)-q(right,80))
    out.extend([
        q(y,10),q(y,85),q(y,97),int(y.max()),out[4]-out[3],out[5]-out[4],
        int((y>230).sum()),int((y>250).sum()),
        q(red[warm],50),q(red[low],50),q(red[~(warm|low)],50) if (~(warm|low)).any() else out[10],
        q(chroma[low],50),q(chroma[warm],50),
        q(top,80),q(bottom,80),gap,abs(int(left.sum()-right.sum())),int(top.sum()-bottom.sum()),
        q(center,80)-q(center,20),q(border,80)-q(border,20),int(np.abs(y-out[2]).sum()),
        q(steps,50),q(steps,75),q(steps,95),int(steps.sum()),
        q(tiles,75)-q(tiles,25),int(tiles.max()-tiles.min()),
        q(red[warm],50)-q(red[low],50),q(top,80)-q(bottom,80)
    ])
    if len(out)!=len(FEATURES):
        raise ValueError('Feature contract mismatch')
    # A free, untrained comparator given the same sparse image.
    def few(a):
        v=a.ravel()
        return int(np.sort(v)[(len(v)-1)*995//1000])
    naive=[few(y)-q(y,90),((int((y>=240).sum())*100000+y.size//2)//y.size)/1000,
        q(red[y>=q(y,80)],50)-q(red[y<=q(y,20)],50),q(chroma[y<=q(y,20)],50),
        abs(q(left,90)-q(right,90)),q(top,90)-q(bottom,90),q(steps,80)]
    return out,naive


def prepare(manifest, observations, output, jobs):
    if output.resolve() in {manifest.resolve(),observations.resolve()}:
        raise ValueError('Output may not replace inputs')
    people={r['id']:r for r in read(manifest)}
    measured=[r for r in read(observations) if 'field' in r and not r.get('excluded')]
    def process(row):
        photo=people[row['id']]
        folder=manifest.resolve().parent
        src=(folder/photo['file']).resolve(strict=True)
        if not src.is_relative_to(folder) or digest(src)!=row['bytesHash']:
            raise ValueError('Input photo mismatch')
        if any(row[k]!=photo[k] for k in ('author','work','source')):
            raise ValueError('Observation identity mismatch')
        x,naive=features(image(folder,photo))
        return {**row,'odin':x,'untrained':naive}
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix('.partial')
    cv.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=jobs)as pool,tmp.open('w',encoding='utf8')as f:
        for i,value in enumerate(pool.map(process,measured),1):
            print(json.dumps(value,allow_nan=False),file=f)
            if not i%1500:print('Prepared',i,flush=True)
    tmp.replace(output)
    print('Prepared',len(measured),output.name,flush=True)


# All hyperparameters and thresholds are fixed before looking at the blind
# set. The median and pinball objectives are averaged over author groups.
QUANTILES = [.25, .50, .75]
POLICY = {
    'minGainVsV12Percent': 5, 'minGainVsSparsePercent': 1,
    'minPinballGainVsV12Percent': 2, 'maxLossPerTargetVsV12Percent': 0,
    'minBandCoverage': .35, 'maxBandCoverage': .65, 'minAuthors': 40,
    'sparseInputGrid': 24, 'scoringGrid': 48, 'minDimension': 96,
}
CONFIGS = [
    ('1.3.0-rc.1', False, False, False, 72, 9),
    ('1.3.0-rc.2', True, True, False, 66, 8),
    ('1.3.0-rc.3', True, True, True, 66, 8),
    ('1.3.0-rc.4', True, False, True, 100, 11),
]
ROUND = 5


def sample(rows, sparse):
    x = np.asarray([r['odin'] for r in rows], dtype=float)
    proxy = np.asarray([r['untrained'] for r in rows], dtype=float)
    if x.shape[1] != len(FEATURES) or proxy.shape[1]!=len(NAMES):
        raise ValueError("Feature version mismatch")
    if sparse:
        x = np.concatenate((x, proxy),axis=1)
    return x,proxy


def groups(rows):
    authors,index = np.unique([r['author'] for r in rows],return_inverse=True)
    return 1/(np.bincount(index)[index]*len(authors))


def vector(values):
    return np.round(values,ROUND).tolist()


def reduce_mae(a,b):
    return 100*(a-b)/np.maximum(.000001,a)


def metrics(rows,pred):
    y=np.asarray([r['field'] for r in rows],float)
    wt=groups(rows)
    d=y[:,:,None]-pred
    e=wt@np.abs(d[:,:,1])
    p=wt@np.maximum(d*QUANTILES,d*(np.array(QUANTILES)-1)).mean(2)
    covered=wt@((d[:,:,0]>=0)&(d[:,:,2]<=0))
    return {'mae':vector(e),'pinball':vector(p),'coverage':vector(covered),
            'width':vector(wt@(pred[:,:,2]-pred[:,:,0]))}


def triples(model, rows):
    if model.get('format')!=FORMAT:
        return np.array([base.predict(model,r['scene'],deployed=True)for r in rows])
    x,proxy=sample(rows,model['includeSparse'])
    y=np.empty((len(rows),len(NAMES),3),dtype=float)
    for i,cols in enumerate(model['models']):
        for j,est in enumerate(cols):
            med=est['base']
            y[:,i,j]=[med+sum(base.tree_output(t,row)for t in est['trees']) for row in x]
    if model['residual']:y+=proxy[:,:,None]
    return clamp(y)


def clamp(y):
    limits=np.asarray(LIMITS)
    y=np.clip(y,limits[None,:,0,None],limits[None,:,1,None])
    y[:,:,0]=np.minimum(y[:,:,0],y[:,:,1])
    y[:,:,2]=np.maximum(y[:,:,2],y[:,:,1])
    return y


def comparisons(rows,reference,y):
    obs=np.array([r['field'] for r in rows])
    proxy=np.array([r['untrained'] for r in rows])
    wt=groups(rows)
    sparse=wt@np.abs(obs-proxy)
    fixed=wt@np.abs(obs-np.asarray(reference['baseline'])[:,1])
    prev=metrics(rows,triples(reference,rows))
    now=metrics(rows,y)
    gain=reduce_mae(np.array(prev['mae']),np.array(now['mae']))
    pp=reduce_mae(np.array(prev['pinball']),np.array(now['pinball']))
    result={'n':base.counts(rows),'candidate':now,'v12':prev,
        'sparseMAE':vector(sparse),'fixedMAE':vector(fixed),
        'gainVsV12Pct':vector(gain),'meanGainVsV12Pct':round(float(gain.mean()),4),
        'meanGainVsFixedPct':round(float(reduce_mae(fixed,now['mae']).mean()),4),
        'meanGainVsSparsePct':round(float(reduce_mae(sparse,now['mae']).mean()),4),
        'meanPinballGainVsV12Pct':round(float(pp.mean()),4)}
    # The validation gate is fixed in advance. Report failures even if
    # the arithmetic mean rises. Sparse proxy is never used as the target.
    result['meetsValidationRule']=bool(result['n']['authors']>=POLICY['minAuthors']
        and min(gain)>=-POLICY['maxLossPerTargetVsV12Percent']
        and result['meanGainVsV12Pct']>=POLICY['minGainVsV12Percent']
        and result['meanPinballGainVsV12Pct']>=POLICY['minPinballGainVsV12Percent']
        and result['meanGainVsSparsePct']>=POLICY['minGainVsSparsePercent']
        and min(now['coverage'])>=POLICY['minBandCoverage']
        and max(now['coverage'])<=POLICY['maxBandCoverage'])
    return result


def build(rows, validation, config):
    label,use_proxy,residual,expanded,rounds,leaves=config
    wt=base.sample_weights(rows)
    wt/=wt.mean()
    x,proxy=sample(rows,use_proxy)
    y=np.asarray([r['field']for r in rows])- (proxy if residual else 0.)
    valid,v_proxy=sample(validation,use_proxy)
    packed=[]
    mx=0.
    forecasts=[]
    for col,target in enumerate(y.T):
        triple=[]
        tmp=[]
        for qv in QUANTILES:
            est=HistGradientBoostingRegressor(
                loss='absolute_error' if qv==.5 else 'quantile',
                quantile=qv if qv!=.5 else None,
                max_leaf_nodes=leaves,max_iter=rounds,min_samples_leaf=36,
                learning_rate=.07,l2_regularization=2,early_stopping=False,
                random_state=base.SEED).fit(x,target,sample_weight=wt)
            output,err=export_booster(est,valid)
            triple.append(output)
            tmp.append(est.predict(valid)+(v_proxy[:,col] if residual else 0.))
            mx=max(mx,err)
        packed.append(triple)
        forecasts.append(np.stack(tmp,axis=1))
    model={'format':FORMAT,'version':label,'baseline':'1.2.0','includeSparse':use_proxy,
           'residual':residual,'expanded':expanded,'features':FEATURES,
           'targets':NAMES,'limits':LIMITS,'count':len(rows),'models':packed}
    return model,clamp(np.stack(forecasts,axis=1)),float(mx)


def check_splits(*sets):
    for key in ('author','work','bytesHash','id'):
        seen=set()
        for group in sets:
            vals={r[key]for r in group}
            if vals&seen:raise ValueError('Repeated cross-split '+key)
            seen.update(vals)
    allrows=[r for group in sets for r in group]
    if len(list(base.dedupe(allrows)))!=len(allrows):
        raise ValueError('Duplicate / mirrored image in observations')


def fit_model(sources, new_samples, out):
    reference=json.loads(BASE.read_text('utf8'))['field']
    train=[r for r in sources if base.partition(r['author'])=='train']
    val=[r for r in sources if base.partition(r['author'])=='validation']
    test_ids=[r for r in sources if base.partition(r['author'])=='test']
    if any(base.partition(r['author'])!='train'for r in new_samples):
        raise ValueError('New photographs must belong to training authors')
    check_splits(train+new_samples,val,test_ids)
    trial={'format':FORMAT,'baselineSha256':baseline_hashes()[0],'policy':POLICY,'targets':NAMES,
           'mainTraining':base.counts(train),'expansion':base.counts(new_samples),
           'validation':base.counts(val),'candidates':[]}
    selected=None
    for config in CONFIGS:
        if config[3] and not new_samples:continue
        label=config[0]
        use=train+new_samples if config[3] else train
        print('Training',label,len(use),flush=True)
        model,pred,err=build(use,val,config)
        stats=comparisons(val,reference,pred)
        record={'version':label,'config':dict(zip(
            ['includeSparse','residual','expanded','iterations','leaves'],config[1:],strict=True)),
            'train':base.counts(use),'validation':stats,'maxPythonExportError':err}
        trial['candidates'].append(record)
        write(out/(label+'.json'),model,small=True)
        # Lock using only validation. Small differences in the score have
        # little practical meaning, so record the whole table.
        rank=stats['meanGainVsV12Pct']+.35*stats['meanPinballGainVsV12Pct']
        if stats['meetsValidationRule'] and (selected is None or rank>selected[0]):
            selected=(rank,label,model)
        print('Checked',label,stats['meanGainVsV12Pct'],stats['meanGainVsSparsePct'],
              stats['meanPinballGainVsV12Pct'],stats['gainVsV12Pct'],stats['candidate']['coverage'],flush=True)
        write(out/'development.json',trial)
    trial['selected']=selected[1] if selected else None
    if selected:
        ready=selected[2]
        ready['sourceVersion']=selected[1]
        ready['version']='1.3.0'
        write(out/'odin.json',ready,small=True)
        trial['modelSha256']=digest(out/'odin.json')
    write(out/'locked.json',trial)
    print('Locked',trial['selected'],flush=True)

def bootstrap(rows, reference, proposed):
    """Resample authors, keeping all views by the same author together."""
    authors,indices=np.unique([r['author']for r in rows],return_inverse=True)
    support=np.bincount(indices)
    observed=np.array([r['field']for r in rows])
    m0=triples(reference,rows)[:,:,1]
    m1=proposed[:,:,1]
    m2=np.array([r['untrained']for r in rows])
    def aggregate(x):
        a=np.zeros((len(authors),len(NAMES)),float)
        np.add.at(a,indices,np.abs(observed-x))
        return a/support[:,None]
    a,b,c=map(aggregate,[m0,m1,m2])
    rng=np.random.default_rng(743)
    boot=rng.multinomial(len(authors),np.ones(len(authors))/len(authors),2000)/len(authors)
    delta=reduce_mae(boot@a,boot@b)
    proxy=reduce_mae(boot@c,boot@b)
    return {'unit':'author','draws':2000,'seed':743,
            'gainVsV12CI95':vector(np.quantile(delta.mean(1),[.025,.975])),
            'gainVsSparseCI95':vector(np.quantile(proxy.mean(1),[.025,.975])),
            'meanGainVsSparseFirstSix':round(float(reduce_mae(c.mean(0),b.mean(0))[:6].mean()),4),
            'targetGainVsSparse':vector(reduce_mae(c.mean(0),b.mean(0)))}


def audit(folder,root):
    trial=json.loads((folder/'locked.json').read_text('utf8'))
    if not trial['selected'] or trial.get('modelSha256')!=digest(folder/'odin.json') or trial['baselineSha256'] not in baseline_hashes():
        raise ValueError('Lock and baseline must match the two models')
    model=json.loads((folder/'odin.json').read_text('utf8'))
    ref=json.loads(BASE.read_text('utf8'))['field']
    main=read(root/'clean12-base-odin.ndjson')
    more=read(root/'odin13-train-odin.ndjson')
    val=[r for r in main if base.partition(r['author'])=='validation']
    check={'test':[r for r in main if base.partition(r['author'])=='test'],
           'external':read(root/'clean12-external-odin.ndjson'),
           'blind':read(root/'odin13-blind-odin.ndjson')}
    check_splits([r for r in main if base.partition(r['author'])=='train']+more,val,*check.values())
    trial['version']=model['version']
    trial['audit']={'splitKeys':['author','work','id','bytesHash','mirror and ordinary dHash at distance <= 4'],
                    'trainingManifestAdditions':base.counts(more),'deduplicationPassed':True}
    trial['checks']={}
    for name,rows in check.items():
        y=triples(model,rows)
        result=comparisons(rows,ref,y)
        result.update(bootstrap(rows,ref,y))
        trial['checks'][name]=result
        print(name,result['meanGainVsV12Pct'],result['meanGainVsSparsePct'],
              result['meanGainVsSparseFirstSix'],result['gainVsV12CI95'],
              result['targetGainVsSparse'],result['candidate']['coverage'],flush=True)
    write(folder/'odin-validation.json',trial)



def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest='mode',required=True)
    prep=modes.add_parser('prepare')
    for n in ['manifest','observations','output']:
        prep.add_argument(n,type=Path)
    prep.add_argument('--jobs',type=int,choices=range(1,9),default=3)
    train=modes.add_parser('fit')
    train.add_argument('source',type=Path)
    train.add_argument('output',type=Path)
    train.add_argument('--add',type=Path)
    test=modes.add_parser('audit')
    test.add_argument('folder',type=Path)
    test.add_argument('root',type=Path)
    args=p.parse_args()
    if args.mode=='audit':
        audit(args.folder,args.root)
        return
    if args.mode=='prepare':
        prepare(args.manifest,args.observations,args.output,args.jobs)
    elif args.mode=='fit':
        fit_model(read(args.source),read(args.add) if args.add else [],args.output)


if __name__=='__main__':
    main()
