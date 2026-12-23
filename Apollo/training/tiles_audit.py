"""Compare global segmentation with refinement at the same inference budget.

The overview cap can be lowered for a controlled loss-of-detail simulation on
small labelled validation JPEGs. Neither track resizes the reference mask.
"""
import argparse
from pathlib import Path
from collections import defaultdict
import copy
import hashlib
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import segment
import tile_fusion as fusion
from inference import Models, cv, np
from labels import SCENE
from tile_inference import Detector
from tile_votes import collect


def boundaries(a,valid):
    edge = np.zeros_like(valid)
    for i,j in ((np.s_[1:,:],np.s_[:-1,:]),(np.s_[:,1:],np.s_[:,:-1])):
        pair = (a[i]!=a[j]) & valid[i] & valid[j]
        edge[i] |= pair
        edge[j] |= pair
    return edge


def metrics(raw,nodes,truth,kind,targets):
    labels = ['']+[n['label'] for n in nodes]
    codes = np.zeros(256,np.int16)
    for i,k in enumerate(labels):
        if kind=='semantic':
            codes[i] = SCENE.index(k)+1 if k in SCENE else -1
        else:
            codes[i] = int(k in targets)
    pred = codes[raw[:,:,0]]
    valid = truth>0 if kind=='semantic' else np.ones_like(truth,bool)
    a,b = boundaries(pred,valid),boundaries(truth,valid)
    r=max(1,round(.003*min(a.shape)))
    precision = np.count_nonzero(a&fusion.close_to(b,r))/max(1,a.sum())
    recall = np.count_nonzero(b&fusion.close_to(a,r))/max(1,b.sum())
    f1 = 2*precision*recall/max(1e-12,precision+recall)
    if kind=='semantic':
        score = (pred[valid]==truth[valid]).mean()
    else:
        score = np.count_nonzero(pred & truth)/max(1,np.count_nonzero(pred | truth))
    return [round(float(score)*100,5),round(float(f1)*100,5)]


def read(folder,row,key,flag):
    file = (folder/row[key]).resolve()
    if not file.is_relative_to(folder.resolve()):
        raise ValueError('Unexpected file name')
    data = file.read_bytes()
    if row.get(key+'Sha256') and hashlib.sha256(data).hexdigest()!=row[key+'Sha256']:
        raise ValueError('Validation input changed')
    return cv.imdecode(np.frombuffer(data,np.uint8),flag)


def evaluate(net,folder,row,caps):
    kind = row['kind']
    if kind not in ('semantic','binary'):
        raise ValueError('Unsupported reference type')
    rgb = cv.cvtColor(read(folder,row,'image',cv.IMREAD_COLOR),cv.COLOR_BGR2RGB)
    # Indexed PNG values are class IDs. Preserve the palette indices.
    from PIL import Image
    path=(folder/row['mask']).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError('Invalid reference name')
    if row.get('maskSha256') and hashlib.sha256(path.read_bytes()).hexdigest()!=row['maskSha256']:
        raise ValueError('Validation mask changed')
    truth = np.asarray(Image.open(path),np.int16)
    if kind=='binary':
        truth = (truth>0).astype(np.int16)
    h,w = rgb.shape[:2]
    if truth.shape != (h,w):
        raise ValueError('Expected aligned masks')
    summaries=[]
    for cap in caps:
        ratio = min(1.,cap/max(w,h))
        small = cv.resize(rgb,(round(w*ratio),round(h*ratio)),interpolation=cv.INTER_AREA)
        report = segment.process(net,cv.imencode('.png', small[:,:,::-1])[1].tobytes())
        raw = fusion.project(fusion.decode_report(report),w,h)
        before = metrics(raw,report['nodes'],truth,kind,row['apolloLabels'])
        result = fusion.run(net,small,rgb,report)
        after = metrics(fusion.decode_report(result['native']),result['nodes'],truth,kind,row['apolloLabels'])
        summaries.append(dict(kind=kind,cap=cap,overview=before,detail=after,
                              pixels=h*w,tiles=result['refinement']['tiles']))
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--caps',nargs='+',type=int,default=[1800,480])
    args = p.parse_args()
    if args.output.resolve()==args.manifest.resolve() or args.output.suffix.lower()!='.json':
        p.error('Choose a separate JSON result')
    rows = [json.loads(s) for s in args.manifest.read_text('utf-8-sig').splitlines() if s.strip()]
    model = Models()
    start = time.monotonic()
    groups = defaultdict(list)
    for j,row in enumerate(rows,1):
        records = evaluate(model,args.manifest.parent,row,args.caps)
        for data in records:
            groups[(data['kind'],data['cap'])].append(data)
        print(j,len(rows),round(time.monotonic()-start,2),flush=True)
    results = []
    for (kind,cap),group in groups.items():
        a,b = (np.array([v[k] for v in group]) for k in ('overview','detail'))
        item = dict(kind=kind,cap=cap,count=len(group),meanOverview=a.mean(0).round(4).tolist(),
                    meanDetail=b.mean(0).round(4).tolist(),wins=(b>a).sum(0).tolist(),
                    ties=(b==a).sum(0).tolist(),losses=(b<a).sum(0).tolist())
        print(item,flush=True)
        results.append(dict(**item,measurements=group))
    summary = dict(version=fusion.VERSION,manifestDigest=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                   metrics={'semantic':['owner accuracy','class-agnostic contour F1'],
                            'binary':['target IoU','target contour F1']},
                   device=model.devices(),groups=results)
    args.output.write_text(json.dumps(summary,indent=2)+'\n','utf8')


if __name__=='__main__':
    main()
