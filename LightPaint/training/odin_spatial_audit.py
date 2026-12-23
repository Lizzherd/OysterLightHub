"""Evaluate the locked Odin spatial model. Report author-paired uncertainty and matched controls."""
from pathlib import Path
import argparse
import json
import numpy as np
import odin as old
from odin_spatial import bundle,evaluate,ORIGINAL,TARGETS


def paired(rows,model,previous):
    authors,idx=np.unique([r['author']for r in rows],return_inverse=True)
    target=np.array([r['field']for r in rows],float)
    wt=np.bincount(idx)
    def cluster(errors):
        return np.stack([np.bincount(idx,weights=col)/wt for col in errors.T],1)
    rng=np.random.default_rng(5627)
    n=len(authors)
    sample=rng.multinomial(n,np.ones(n)/n,size=2000)/n
    def interval(ref,new):
        z=old.reduce_mae(sample@cluster(ref),sample@cluster(new))
        return old.vector(np.quantile(z.mean(1),[.025,.975]))
    mean=previous[:,:,1].copy()
    control=previous.copy()
    for i,r in enumerate(rows):
        if r['views4'] is not None:
            v=np.array(r['views4'][:4])
            mean[i]=v.mean(0)
            control[i]=np.quantile(v,[.25,.5,.75],axis=0).T
    abs_err=np.abs(model[:,:,1]-target)
    def pin(pred):
        d=target[:,:,None]-pred
        return np.maximum(d*old.QUANTILES,d*(np.array(old.QUANTILES)-1)).mean(2)
    return dict(draws=2000,unit='author',seed=5627,
        maeVs13CI95=interval(np.abs(previous[:,:,1]-target),abs_err),
        maeVsMeanCI95=interval(np.abs(mean-target),abs_err),
        pinballVsQuartilesCI95=interval(pin(control),pin(model)))


def report(folder,main,extra,destination):
    lock=json.loads((folder/'lock.json').read_text('utf8'))
    name=lock.get('chosen')
    if not name or Path(name).name!=name:
        raise ValueError('No locked candidate')
    if old.digest(folder/name)!=lock['sha256'] or old.digest(ORIGINAL)!=lock['baselineHash']:
        raise ValueError('Evaluation must not change either model')
    net=json.loads((folder/name).read_text('utf8'))
    training=bundle(*main,'train')
    validation=bundle(*main,'validation')
    sets={'test':bundle(*main,'test')}
    for key,obs,features in extra:
        if key in sets:
            raise ValueError('Repeated study key')
        sets[key]=bundle(Path(obs),Path(features))
    # Supplementary art portraits can share authors with the COS corpus.
    # Remove their complete author groups before reading any predictions.
    removed={}
    if 'portrait' in sets:
        other=training+validation+[r for key,rows in sets.items() if key!='portrait' for r in rows]
        seen={r['author'] for r in other}
        rejected=[r for r in sets['portrait'] if r['author'] in seen]
        removed['portrait']={'authors':len({r['author']for r in rejected}),'images':len(rejected)}
        sets['portrait']=[r for r in sets['portrait'] if r['author'] not in seen]
    old.check_splits(training,validation,*sets.values())
    report={'model':net['version'],'targets':TARGETS,'selection':lock,'excluded':removed,'samples':{}}
    for key,rows in sets.items():
        m,y,prev=evaluate(rows,net)
        m['paired']=paired(rows,y,prev)
        report['samples'][key]=m
        print(key,m['n']['images'],m['passed'],*[round(m[k],3)for k in ('maeVs13','meanGainVsMean','pinballVsQuartiles')],
              m['paired']['maeVsMeanCI95'],m['paired']['pinballVsQuartilesCI95'],flush=True)
    old.write(destination,report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fitted',type=Path)
    p.add_argument('observations',type=Path)
    p.add_argument('views',type=Path)
    p.add_argument('report',type=Path)
    p.add_argument('--extra',action='append',nargs=3,default=[],metavar=('KEY','OBSERVATIONS','VIEWS'))
    args=p.parse_args()
    report(args.fitted,(args.observations,args.views),args.extra,args.report)
