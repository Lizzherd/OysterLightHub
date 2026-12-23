"""Measure background regions only. Grouped portraits and landscapes stay distinct."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from segment import mask_file,pixels,read

OBJECTS={'wall':[0],'building':[1,25,48],'sky':[2],'floor':[3],'tree':[4,72],
'ceiling':[5],'path':[6,11,52,91],'window':[8],'grass':[9,29],'earth':[13,46,94],
'door':[14],'table':[15,33,64,70],'mountain':[16,68],'plant':[17],'curtain':[18],
'water':[21,26,60,109,113,128],'rock':[34],'lamp':[36,82,85,87],'flower':[66],
'furniture':[7,10,19,23,24,30,35,44,62,69],'railing':[32,38,95],'stairs':[53,59,121],
'vehicle':[20,80,83,102,116,127],'mirror':[27],'pillar':[42,84],'sculpture':[132]}
LOOKUP=np.zeros(256,np.uint8)
for idx,ids in enumerate(OBJECTS.values(),1):
    LOOKUP[ids]=idx
KERNEL=np.ones((3,3),np.uint8)
PERSON_GUARD=cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9))


def measure(folder,entry,root,landscape=False):
    mask=cv.imdecode(np.fromfile(mask_file(folder,entry),np.uint8),cv.IMREAD_GRAYSCALE)
    if mask is None or mask.shape!=(256,128):
        raise ValueError('Expected a pair of 128 x 128 masks')
    label,conf=mask[:128],mask[128:]
    person=label==12
    face=cv.erode((person&(conf>=153)).astype(np.uint8),KERNEL)!=0
    base={k:entry[k]for k in ('author','id','source')}
    region={}
    row=dict(**base,background=region,reason=None)
    if (person.mean()>.005 if landscape else face.mean()<.018):
        row['reason']='person' if landscape else 'noReliablePerson'
        return row
    guard=cv.dilate(person.astype(np.uint8),PERSON_GUARD)!=0
    kinds=LOOKUP[label]
    stable=(cv.erode(kinds,KERNEL)==cv.dilate(kinds,KERNEL))&(conf>=153)&~guard
    found=np.where(np.bincount(kinds[stable],minlength=len(OBJECTS)+1)[1:]>=164)[0]
    if not len(found):
        row['reason']='smallOrUncertain'
        return row
    picture=cv.resize(pixels(root,entry),(128,128),interpolation=cv.INTER_AREA).astype(np.float32)
    # These are display code values, not linear light or absolute temperatures.
    lum=picture@[.2126,.7152,.0722]
    rb=picture[:,:,0]-picture[:,:,2]
    median=np.median(lum)
    redblue=np.median(rb)
    person_value=None if landscape else np.median(lum[face])
    for index in found:
        m=stable & (kinds==index+1)
        area=lum[m]
        p5,mid,p95=np.percentile(area,[5,50,95])
        stats=[mid-median,p95-mid,mid-p5,np.median(rb[m])-redblue]
        if person_value is not None:stats.append(mid-person_value)
        region[list(OBJECTS)[index]]=np.round(stats,2).tolist()
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('masks',type=Path)
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--landscape',action='store_true')
    p.add_argument('--jobs',type=int,default=3)
    args=p.parse_args()
    if args.output.resolve()==args.manifest.resolve():
        p.error('Choose separate paths')
    items=read(args.manifest)
    cv.setNumThreads(1)
    def task(r):return measure(args.masks,r,args.manifest.parent,args.landscape)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        stats=list(pool.map(task,items))
    args.output.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in stats),'utf8')
    print('photos',len(items),'usable',sum(bool(r['background'])for r in stats),
          'regions',sum(len(r['background']) for r in stats))


if __name__=='__main__':main()
