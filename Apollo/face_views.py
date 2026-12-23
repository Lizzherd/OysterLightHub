"""Bounded original-resolution face views for subjects cut by the tile grid.

A local view is never a new face detector or a new person ID. Both sampled
fields of view must agree and the result must be next to a corresponding
whole-frame part of the same person. The method is optional pending audit.
"""
from inference import cv, np
from labels import FACE

PARTS = {'面部','眼睛','眉毛','鼻子','上唇','下唇','口腔'}
LABEL = np.array([FACE.index(x) if x in PARTS else 0 for x in FACE],np.uint8)


def view(net,rgb,face,factor,roi):
    """Feed a square whose samples come directly from the original image.

    Warp with replicated borders to cap intermediate allocations even when a
    partly cropped face covers the entire high-resolution input.
    """
    cx,cy,bw,bh,score=face
    span=max(64,1.68*max(bw,bh)*factor)
    x,y=cx-span*.5,cy-.035*bh-span*.5
    step=span/512
    affine=np.array([[step,0,x+.5*step-.5],[0,step,y+.5*step-.5]],np.float64)
    square=cv.warpAffine(rgb,affine,(512,512),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,
                         borderMode=cv.BORDER_REPLICATE)
    field=net.face_scores(square)
    left,top,right,bottom=roi
    # All planes use an identical sampling grid; the global IDs themselves
    # are never linearly interpolated.
    shift=np.array([[1/step,0,(left+.5-x)/step-.5],[0,1/step,(top+.5-y)/step-.5]])
    def restore(z,flags):
        return cv.warpAffine(z,shift,(right-left,bottom-top),flags=flags|cv.WARP_INVERSE_MAP,
                             borderMode=cv.BORDER_CONSTANT,borderValue=0)
    label=field.argmax(0).astype(np.uint8)
    field-=field.max(0)
    np.exp(field,out=field)
    q=1/field.sum(0)
    return restore(LABEL[label],cv.INTER_NEAREST),restore(q,cv.INTER_LINEAR)


def reconcile(planes,nodes,person,a,pa,b,pb,radius,elliptic):
    """Only revise the shared boundary of two existing facial features."""
    owner,part,material=(planes[:,:,i] for i in range(3))
    labels=np.zeros(256,np.uint8)
    for node in nodes:
        if node['parent']==person and node['label'] in PARTS:
            labels[node['id']]=FACE.index(node['label'])
    base=labels[part]
    agree=(owner==person)&(a==b)&(a!=0)&(base!=0)&(base!=a)&elliptic
    agree&=(pa>=.73)&(pb>=.69)
    changed=0
    if not np.any(agree):
        return changed
    original=part.copy()
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
    eligible=agree.copy()
    # Preserve the core of every feature and all boundaries with occluders.
    # Tiny labels with no core cannot be reduced.
    for idx in np.unique(original[agree]):
        mask=(original==idx)
        if mask.sum()<min(24,4*radius):
            eligible[mask]=False
            continue
        core=cv.erode(mask.astype(np.uint8),kernel)>0
        if core.any():
            eligible[core]=False
        elif labels[idx]!=FACE.index('面部'):
            eligible[mask]=False
    for code in np.unique(a[eligible]):
        candidates=np.where(labels==code)[0]
        near=np.zeros(a.shape,np.uint8)
        blocked=np.zeros(a.shape,bool)
        for candidate in candidates:
            hit=cv.dilate((original==candidate).astype(np.uint8),kernel)>0
            blocked|=hit&(near!=0)
            near[hit]=candidate
        here=eligible&(a==code)&(near!=0)&~blocked
        part[here]=near[here]
        material[here]=0  # Do not carry a stale material vote across the new boundary.
        changed+=int(here.sum())
    return changed


def assist(net,rgb,output,nodes,source_size,faces,scale):
    h,w=rgb.shape[:2]
    pw,ph=source_size
    used=set()
    count=0
    changes=0
    people={n['id'] for n in nodes if n['kind']=='person'}
    if not people or not faces or scale<=1.08:
        return dict(centeredFaces=0,facePixels=0)
    for det in faces[:8]:
        cx,cy,bw,bh,score=det
        if score<.80 or min(bw,bh)<40:
            continue
        cx,cy,bw,bh=cx*w/pw,cy*h/ph,bw*w/pw,bh*h/ph
        # Skip tiny faces and huge outliers to bound per-face allocations.
        if max(bw,bh)>2100 or min(bw,bh)<75:
            continue
        l,t=max(0,int(cx-.6*bw)),max(0,int(cy-.6*bh))
        r,d=min(w,round(cx+.6*bw)),min(h,round(cy+.6*bh))
        if min(r-l,d-t)<48:
            continue
        yy,xx=np.ogrid[t:d,l:r]
        norm=((xx-cx)/bw)**2+((yy-cy)/bh)**2
        patch=output[t:d,l:r]
        central=patch[:,:,0][norm<.11]
        if central.size==0:
            continue
        counts=np.bincount(central,minlength=256)
        person=int(counts.argmax())
        if person not in people or person in used or counts[person]<.91*central.size:
            continue
        face=(cx,cy,bw,bh,score)
        a,pa=view(net,rgb,face,1.,(l,t,r,d))
        b,pb=view(net,rgb,face,1.13,(l,t,r,d))
        changes+=reconcile(patch,nodes,person,a,pa,b,pb,min(9,max(2,round(scale*1.7))),norm<.32)
        used.add(person)
        count+=1
    return dict(centeredFaces=count,facePixels=changes)
