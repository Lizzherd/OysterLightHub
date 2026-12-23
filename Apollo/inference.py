"""Fixed, offline RGB inference for Apollo. No account, subprocess or network access."""
import math
import os

from registry import model_path
import apollo_compute as compute
import cv2 as cv
import numpy as np
import onnxruntime as ort

from labels import COCO

THREADS = max(1,min(6,(os.cpu_count() or 2)//2))
cv.setNumThreads(1)
MEAN = np.array([.485, .456, .406],np.float32)
STD = np.array([.229,.224,.225],np.float32)


def tensor(rgb, size, method=cv.INTER_LINEAR):
    view=cv.resize(rgb,size,interpolation=method)
    return np.ascontiguousarray(((view.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1)[None])


def top(scores):
    # Softmax dispersion is a confidence hint, never a calibrated probability.
    index=scores.argmax(0).astype(np.uint8)
    scores-=scores.max(0)
    np.exp(scores,out=scores)
    return index, 1/scores.sum(0)


def paste_scores(scores,w,h):
    # Resize only the logits of classes that can plausibly win. Interpolate
    # logits before argmax to keep small contours smoother than nearest labels.
    present=np.unique(scores.argmax(0))
    picked=np.zeros((h,w),np.uint8)
    win=np.full((h,w),-np.inf,dtype=np.float32)
    for k in present:
        field=cv.resize(scores[k],(w,h))
        flag=field>win
        picked[flag]=k
        np.maximum(win,field,out=win)
    _,conf=top(scores)
    return picked, cv.resize(conf,(w,h))


def components(mask,minimum):
    count, raster, boxes, _=cv.connectedComponentsWithStats(mask.astype(np.uint8),8)
    for i in sorted(range(1,count),key=lambda i:-boxes[i,4]):
        if boxes[i,4]<minimum:break
        yield raster==i


def union(mask,minimum):
    n,p,stats,_=cv.connectedComponentsWithStats(mask.astype(np.uint8),8)
    take=stats[:,4]>=minimum
    take[0]=False
    return take[p]


def bbox(mask, margin=.0):
    x,y,w,h=cv.boundingRect(mask.astype(np.uint8))
    h0,w0=mask.shape
    return max(0,round(x-margin*w)),max(0,round(y-margin*h)),min(w0,round(x+w*(1+margin))),min(h0,round(y+h*(1+margin)))


def dilate(mask,r):
    return cv.dilate(mask.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE,(r*2+1,r*2+1)))!=0


def crop_square(rgb,cx,cy,span):
    w=round(span)
    x,y=round(cx-w/2),round(cy-w/2)
    h0,w0=rgb.shape[:2]
    a,b=max(0,x),max(0,y)
    c,d=min(x+w,w0),min(y+w,h0)
    patch=cv.copyMakeBorder(rgb[b:d,a:c],b-y,y+w-d,a-x,x+w-c,cv.BORDER_REPLICATE)
    return patch,(slice(b,d),slice(a,c)),(slice(b-y,d-y),slice(a-x,c-x))


class Models:
    def __init__(self,adapters=True):
        self.adapters=adapters
        self.fused=False
        self.nets={}
        self.yunet=None
        self.sif_detector=None
        self.dms=None
        self.dms_device='cuda' if compute.cuda_room(1350) else 'cpu'
        self.used=set()

    def devices(self):
        report={k:compute.name(self.nets[k]) for k in sorted(self.used)}
        if self.dms is not None:
            report['material']=self.dms_device.upper()
        if self.yunet is not None:
            report['locator']='CPU'
        return report

    def onnx(self,key):
        if key not in self.nets:
            self.nets[key]=compute.session(ort,model_path(key),THREADS)
        return self.nets[key]

    def run(self,key,img,size,all_outputs=False):
        view=tensor(img,size,cv.INTER_LANCZOS4 if key=='human' else cv.INTER_LINEAR)
        out=compute.run_onnx(ort,self.nets,key,lambda:model_path(key),THREADS,view,all_outputs)
        self.used.add(key)
        return [x[0] for x in out]

    def scene(self,rgb,*,eous_full_frame=True):
        h,w=rgb.shape[:2]
        z=self.run('ade2',rgb,(512,512))[0]
        # Extra overlapping square views on panoramas retain distant objects.
        if max(h,w)/min(h,w)>1.70:
            landscape=w>h
            short,long=sorted((h,w))
            n=min(4,math.ceil(long/short))
            size=round(128*min(4,long/short))
            target=(size,128) if landscape else (128,size)
            mix=np.stack([cv.resize(v,target) for v in z])
            support=np.ones(mix.shape[1:],np.float32)
            taper=np.minimum(1,np.minimum(np.arange(1,129),np.arange(128,0,-1))/18).astype(np.float32)
            taper=taper[None,:] if landscape else taper[:,None]
            for offset in np.linspace(0,long-short,n,dtype=int):
                tile=rgb[:,offset:offset+short] if landscape else rgb[offset:offset+short]
                part=self.run('ade2',tile,(512,512))[0]
                j=round(offset*(size-128)/(long-short))
                sel=(slice(None),slice(j,j+128))if landscape else (slice(j,j+128),slice(None))
                mix[(slice(None),*sel)]+=part*taper
                support[sel]+=taper
            z=mix/support
        base=paste_scores(z,w,h)
        if not eous_full_frame:
            return base  # Tile inference must never overwrite the full-frame report.
        from eous import refine
        return refine(self,rgb,base,full_frame=True)

    def instances(self,rgb):
        h,w=rgb.shape[:2]
        _, logits, masks=self.run('objects',rgb,(312,312),True)
        confidence=1/(1+np.exp(-np.clip(logits,-50,50)))
        kept=[]
        for j in np.argsort(-confidence.max(1)):
            k=int(confidence[j].argmax())
            score=float(confidence[j,k])
            if score<.35 or len(kept)>=24:break
            if k not in COCO or (k!=1 and score<.46):continue
            prob=cv.resize(masks[j],(w,h))
            mask=union(prob>0,max(12,w*h*.00008))
            count=int(mask.sum())
            if count<max(64,.0009*h*w):continue
            if any(code==k and 2*np.count_nonzero(mask & prev)/(count+np.count_nonzero(prev))>.64 for code,_,prev in kept):continue
            kept.append((k,score,mask))
        return kept

    def sif_face(self,rgb):
        """Keep a separate, local-only detector to match Yggdrasil training."""
        if self.sif_detector is None:
            self.sif_detector=cv.FaceDetectorYN.create(str(model_path('locator')),'',(320,320),.72,.3,1500)
        height,width=rgb.shape[:2]
        if min(height,width)<128 or max(height,width)>2.23*min(height,width):return None
        scale=min(2.,704/max(height,width))
        view=cv.resize(rgb,(round(width*scale),round(height*scale)),
                       interpolation=cv.INTER_AREA if scale<1 else cv.INTER_LINEAR)
        self.sif_detector.setInputSize((view.shape[1],view.shape[0]))
        detected=self.sif_detector.detect(cv.cvtColor(view,cv.COLOR_RGB2BGR))[1]
        if detected is None:return None
        faces=sorted((v for v in detected if v[2]/scale>=23 and np.isfinite(v).all()),
                     key=lambda v:-v[2]*v[3]*v[-1])
        if not faces or (len(faces)>1 and faces[1][2]>.47*faces[0][2]):return None
        face=faces[0]
        x,y,w,h=(face[:4]/scale).tolist()
        if face[-1]<.78 or w<max(36,.06*min(width,height)):return None
        return dict(x=x,y=y,w=w,h=h,score=float(face[-1]),width=width,height=height,
                    points=(face[4:14].reshape(5,2)/scale).tolist())

    def faces(self,rgb):
        if self.yunet is None:
            self.yunet=cv.FaceDetectorYN.create(str(model_path('locator')),'',(320,320),.67,.30,2400)
        h,w=rgb.shape[:2]
        found=[]
        for scale in [1.,min(1.6,840/max(w,h))]:
            if scale!=1. and abs(scale-1)<.12:continue
            view=cv.resize(rgb,(round(w*scale),round(h*scale))) if scale!=1 else rgb
            self.yunet.setInputSize((view.shape[1],view.shape[0]))
            f=self.yunet.detect(cv.cvtColor(view,cv.COLOR_RGB2BGR))[1]
            if f is None:continue
            for row in f:
                x,y,bw,bh=(row[:4]/scale).tolist()
                cx,cy=x+bw/2,y+.48*bh
                if min(bw,bh)<23 or not(0<cx<w and 0<cy<h):continue
                if any(np.hypot(cx-X,cy-Y)<.55*max(bw,B) for X,Y,B,_,_ in found):continue
                found.append((cx,cy,bw,bh,float(row[-1])))
        return sorted(found,key=lambda t:-(t[2]*t[3]*t[4]))[:10]

    def person(self,patch):
        h,w=patch.shape[:2]
        z=self.run('human',patch,(384,576))[0]
        # A flip consensus makes small, unstable accessory labels less dominant.
        flip=self.run('human',np.ascontiguousarray(patch[:,::-1]),(384,576))[0]
        human=(z+flip[:,:,::-1])/2
        # Feed the same *raw* features and spatial grid as the ATR probe.
        # paste_scores performs a softmax in place and must happen afterwards.
        z=self.run('clothes',patch,(512,512))[0]
        fused=None
        if self.adapters:
            from aethon import fuse
            def grid(a):
                return np.stack([cv.resize(layer,(128,176))for layer in a])
            fused=fuse(grid(human),grid(z))
        body,conf=paste_scores(human,w,h)
        if fused is None:
            gear,gconf=paste_scores(z,w,h)
        else:
            self.fused=True
            key,gconf=paste_scores(fused,w,h)
            # Left/right classes were paired before fitting. Restore a single
            # canonical class per pair; components determine the image side.
            gear=np.asarray([0,1,2,3,4,5,6,7,8,9,11,12,14,16,17],np.uint8)[key]
        return body,conf,gear,gconf

    def face_scores(self,square):
        z=self.run('face',square,(512,512))[0]
        if self.adapters and os.environ.get('OYSTER_APOLLO_BASELINE')!='1':
            # Research candidates are addressable by an explicit allow-listed version only.
            experiment=os.environ.get('OYSTER_PYROIS_VERSION')
            if experiment:
                from pyrois import refine
                updated=refine(z,square,experiment=experiment)
                if updated is not None:
                    z=updated
                    self.pyrois_version=experiment
        return z

    def face_parts(self,rgb,det):
        cx,cy,bw,bh,_=det
        square,where,inside=crop_square(rgb,cx,cy-.035*bh,1.68*max(bh,bw))
        z=self.face_scores(square)
        seg,prob=paste_scores(z,square.shape[1],square.shape[0])
        return where,seg[inside],prob[inside]

    def material(self,rgb):
        import torch
        if self.dms is None:
            torch.set_num_threads(THREADS)
            if not compute.cuda_room(1050):
                self.dms_device='cpu'
        h,w=rgb.shape[:2]
        scale=512/max(w,h)
        size=(max(64,math.ceil(w*scale)),max(64,math.ceil(h*scale)))
        view=tensor(rgb,size,cv.INTER_LANCZOS4)
        def forward():
            if self.dms is None:
                self.dms=torch.jit.load(str(model_path('material')),map_location=self.dms_device).eval()
            with torch.inference_mode():
                x=torch.from_numpy(view).to(self.dms_device)
                z=self.dms.decoder(self.dms.encoder(x),size[1],size[0])[0].cpu().numpy()
            if not np.isfinite(z).all():
                raise FloatingPointError('Non-finite material scores')
            return z
        try:
            z=forward()
        except (RuntimeError,MemoryError,NotImplementedError,FloatingPointError):
            if self.dms_device=='cpu':raise
            self.dms=None
            self.dms_device='cpu'
            z=None
        if z is None:
            torch.cuda.empty_cache()
            z=forward()
        mat,confidence=paste_scores(z,w,h)
        mat+=1
        mat[(confidence<.35)|(mat==9)]=0
        return mat,confidence
