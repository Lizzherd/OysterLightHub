"""Refine the global Apollo map using independent, overlapping native views.

Identity is assigned exactly once, in the whole image. Predictions in a
window are class observations, never instance IDs. Evidence may move a
nearby contour or add a subordinate, reviewable detail. It cannot substitute
a different object for the interior of an existing one.
"""
import base64
import hashlib
import math
import os
import time

from inference import cv, np, compute
from labels import MATERIAL_KEYS, MATERIAL, SCENE, COCO
from regions import material_allowed
from tile_inference import Detector, PARTS
from tile_votes import collect, OBJECTS

VERSION = '1.1.0'
FACE = {'面部', '眼睛', '眼镜', '眉毛', '口腔', '上唇', '下唇', '鼻子', '耳饰', '耳朵'}
# Broad surfaces and ambiguous fragments never become new objects on a
# local vote alone. Small props need independent agreement and remain marked.
BROAD = {'人物', '墙面', '地面', '天花板', '天空', '海面', '水面', '山体', '建筑',
         '衣物', '道路', '陆地', '田野', '沙地', '草地', '树木', '房屋', '旗帜', '窗帘'}
FLORA = {'花卉', '植物', '盆栽'}
FLORA_CODES = [OBJECTS.index(k) for k in FLORA]
PERSON = OBJECTS.index('人物')


def choose_workers():
    manual = os.environ.get('OYSTER_APOLLO_WORKERS', '')
    if manual in ('1', '2', '3'):
        return int(manual)
    if compute.ACTIVE == 'cuda' and (os.cpu_count() or 1) >= 6:
        return 3
    return 2 if (os.cpu_count() or 1) >= 6 else 1


def decode_report(report):
    encoded = np.frombuffer(base64.b64decode(report['mask'], validate=True), np.uint8)
    return cv.cvtColor(cv.imdecode(encoded, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)


def project(raw, width, height):
    return cv.resize(raw, (width, height), interpolation=cv.INTER_NEAREST_EXACT)


def close_to(mask, radius):
    """Square upper bound on displacement, including diagonal edges."""
    return cv.dilate(mask.astype(np.uint8), np.ones((2*radius+1,)*2,np.uint8)) != 0


def align(leaf, rgb, radius):
    """Local joint colour/spatial vote at hard contours, never interpolate IDs.

    For an isolated edge, prefer the neighbouring side whose original pixels
    resemble the centre. Abstain in flat areas and at multi-way crossings.
    """
    if radius < 1 or min(leaf.shape) < 3:
        return leaf
    colour = cv.GaussianBlur(rgb, (3,3), .8).astype(np.int16)
    out = leaf
    for r in sorted({1, radius},reverse=True):
        k = np.ones((2*r+1,)*2, np.uint8)
        hi = cv.dilate(out,k)
        lo = cv.erode(out,k)
        y,x = np.where(hi != lo)
        if not y.size:
            break
        next_map = out.copy()
        for start in range(0,y.size,65536):
            sl = slice(start,start+65536)
            u,v = x[sl],y[sl]
            ref = colour[v,u]
            c = out[v,u]
            alternative = np.where(c==hi[v,u], lo[v,u], hi[v,u])
            keep = np.zeros(len(c), np.float32)
            take = keep.copy()
            reject = (c!=hi[v,u]) & (c!=lo[v,u])
            furthest = np.zeros(len(c), np.int16)
            for dx,dy in ((0,1),(0,-1),(1,0),(-1,0),(-1,-1),(1,1),(1,-1),(-1,1)):
                b = np.clip(v+dy*r,0,out.shape[0]-1)
                a = np.clip(u+dx*r,0,out.shape[1]-1)
                q = out[b,a]
                delta = np.abs(colour[b,a]-ref).max(1)
                np.maximum(delta,furthest,out=furthest)
                weight = 1./(1.+(delta.astype(np.float32)/13.)**2)
                keep += weight*(q==c)
                take += weight*(q==alternative)
                reject |= (q!=c) & (q!=alternative)
            move = ~reject & (furthest>=15) & (take>keep+1.15)
            next_map[v[move],u[move]] = alternative[move]
        out = next_map
    return out


class Atlas:
    def __init__(self, nodes):
        self.nodes = nodes
        self.parent = np.arange(256,dtype=np.uint8)
        self.category = np.zeros(256,np.uint8)
        self.parts = np.zeros(256,np.uint8)
        self.fine = np.zeros(256,bool)
        self.human = np.zeros(256,bool)
        self.background = np.zeros(256,bool)
        self.background[0] = True
        self.allowed = np.zeros((256,len(MATERIAL_KEYS)),bool)
        for n in nodes:
            i, name, kind = n['id'],n['label'],n['kind']
            self.parent[i] = n['parent'] or i
            if not n['parent'] and name in OBJECTS:
                self.category[i] = OBJECTS.index(name)
            if kind=='part' and name in PARTS:
                self.parts[i] = PARTS.index(name)
            self.fine[i] = name in FACE
            self.human[i] = kind=='person'
            self.background[i] = kind=='scene'
            self.allowed[i] = [material_allowed(name,key,kind) for key in MATERIAL_KEYS]


def adjust_ids(ids, targets, lookup, moving, distance, parent=None, parents=None):
    """Project the nearest compatible global ID, abstaining at ID collisions."""
    result = ids.copy()
    if not moving.any():
        return result
    candidates = np.unique(ids)
    for i in candidates:
        k = lookup[i]
        if not k:
            continue
        eligible = moving & (targets==k) & (ids!=i)
        if parent is not None:
            eligible &= parent==parents[i]
        if not eligible.any():
            continue
        near = close_to(ids==i, distance)
        rivals = candidates[(lookup[candidates]==k) & (candidates!=i)]
        if len(rivals):
            near &= ~close_to(np.isin(ids,rivals),distance)
        result[eligible & near] = i
    return result


def refine_window(rgb, base, v, wide, atlas, scale):
    owner,part,mat = [base[:,:,k] for k in range(3)]
    anchor = atlas.category[owner]
    distance = min(28,max(4,round(scale*4)))
    # A nearby boundary and a second agreeing zoom are both required to move
    # a global owner. Single-scale input can only fill an unassigned border.
    if wide is not None:
        same = (v.owner==wide.owner) & (wide.owner_q>=109)
        vote = same & (v.owner_q>=152)
    else:
        vote = (v.owner_q>=183) & (owner==0)
    allow = vote & (anchor!=v.owner) & (part==0)
    # One person's region must never grow through another person's part.
    moved = adjust_ids(owner,v.owner,atlas.category,allow,distance)
    part = np.where(owner==moved,part,0).astype(np.uint8)
    human = atlas.human[moved]
    if wide is not None:
        nearby = (v.part==wide.part) & (wide.part_q>=67)
    else:
        nearby = part==0
    part_vote = (v.part!=0) & human & nearby & (v.part_q>=106)
    part_vote &= (atlas.parts[part]!=v.part) & (~atlas.fine[part] | (v.part_q>=158))
    refined = adjust_ids(part,v.part,atlas.parts,part_vote,
                         max(3,round(distance*.6)),moved,atlas.parent)
    # Align the combined leaf map so that parts never end up outside a parent.
    leaf = np.where(refined!=0,refined,moved)
    snapped = align(leaf,rgb,min(6, max(1,round(scale*.9))))
    # Colour alone must not swap nearby people, instance IDs, accessories or
    # individual eyes. A local colour edge can still refine a plain silhouette
    # by a few pixels. Leave a high-confidence cross-scale dispute untouched.
    target_parent=atlas.parent[snapped]
    transfer=(moved!=target_parent)
    sibling=(atlas.category[moved]==atlas.category[target_parent]) & (moved!=0)
    protect=atlas.fine[leaf] | atlas.fine[snapped]
    protect |= transfer & ((refined!=0) | (target_parent!=snapped) | sibling)
    # Preserve sub-part identities when a connected label occurs twice.
    protect |= (refined!=0) & (snapped!=leaf) & (atlas.parts[leaf]==atlas.parts[snapped])
    if wide is not None:
        protect |= (v.owner!=wide.owner)&(v.owner_q>=160)&(wide.owner_q>=140)
    snapped[protect] = leaf[protect]
    moved = atlas.parent[snapped]
    refined = np.where(moved==snapped,0,snapped).astype(np.uint8)
    change = (owner!=moved) | (base[:,:,1]!=refined)
    # Existing reliable material evidence takes priority. Fill only holes, and
    # clear stale surface codes when an owner or part has moved.
    updated = mat.copy()
    updated[change] = 0
    if wide is not None:
        stable = (wide.material==v.material) & (wide.material_q>=130) & (v.material_q>=146)
    else:
        stable = (v.material_q>=193) & ~atlas.background[moved]
    pick = stable & (updated==0) & atlas.allowed[snapped,v.material]
    updated[pick] = v.material[pick]
    tentative = np.zeros_like(owner)
    if wide is not None:
        free = atlas.background[moved] & (refined==0) & (atlas.category[moved]!=v.owner)
        clear = (v.owner==wide.owner) & (v.owner_q>=172) & (wide.owner_q>=134)
        # A small plant/flower may only be coarse foliage in the larger view.
        foliage = (np.isin(v.owner,FLORA_CODES) & (v.owner_q>=119) &
                   ((np.isin(wide.owner,FLORA_CODES) & (wide.owner_q>=96)) |
                    ((v.material==MATERIAL_KEYS.index('foliage')) & (v.material_q>=165))))
        candidate = free & (clear | foliage)
        tentative[candidate] = v.owner[candidate]
    return np.stack((moved, refined, updated),axis=2), tentative


def zoom_crop(v, rect, width, height):
    """Sample by document coordinates to keep adjacent processing bands identical."""
    from tile_votes import Votes
    x,y,X,Y = rect
    h,w = v.owner.shape
    xx = np.minimum(w-1, ((np.arange(x,X)+.5)*w/width).astype(np.int32))
    yy = np.minimum(h-1, ((np.arange(y,Y)+.5)*h/height).astype(np.int32))
    return Votes(*(a[yy[:,None],xx[None,:]] for a in vars(v).values()))


def refine(rgb, base, votes, wide, atlas, scale, block=1280):
    from tile_votes import Votes
    h,w = rgb.shape[:2]
    out = np.empty_like(base)
    tentative = np.zeros((h,w),np.uint8)
    metrics = dict(boundaryPixels=0, materialPixels=0, unresolvedPixels=0)
    for y in range(0,h,block):
        for x in range(0,w,block):
            # The halo exceeds all dilations, colour kernels and alignment
            # passes combined. A block only writes its non-overlapping centre.
            X, Y = min(w,x+block), min(h,y+block)
            l,t,r,b = max(0,x-64),max(0,y-64),min(w,X+64),min(h,Y+64)
            tile = np.s_[t:b,l:r]
            core = np.s_[y-t:Y-t,x-l:X-l]
            dst = np.s_[y:Y,x:X]
            view = Votes(*(v[tile] for v in vars(votes).values()))
            context = zoom_crop(wide,(l,t,r,b),w,h) if wide is not None else None
            a,s = refine_window(rgb[tile],base[tile],view,context,atlas,scale)
            out[dst] = a[core]
            tentative[dst] = s[core]
            before,after = base[dst],out[dst]
            metrics['boundaryPixels'] += int(np.count_nonzero(
                (before[:,:,0]!=after[:,:,0]) | (before[:,:,1]!=after[:,:,1])))
            metrics['materialPixels'] += int(np.count_nonzero(before[:,:,2]!=after[:,:,2]))
            # An unaccepted class disagreement is only an observation, never a
            # ground truth error or automatic replacement.
            if context is not None:
                conflict = ((context.owner[core]!=view.owner[core]) &
                            (view.owner_q[core]>=160) & (context.owner_q[core]>=140))
                metrics['unresolvedPixels'] += int(np.count_nonzero(conflict))
    return out, tentative, metrics


def extra_details(output, tentative, report, votes):
    """Append small background details without changing any existing ID.

    Connected components run once over the full projected map. A tile edge
    therefore cannot split a detail or create an extra instance.
    """
    nodes = report['nodes']
    h,w = output.shape[:2]
    ph,pw = report['height'],report['width']
    local = project(tentative,pw,ph)
    owner = project(output[:,:,0],pw,ph)
    # Use IDs as keys only, never average them.
    components = []
    for k in np.unique(local):
        label = OBJECTS[k]
        if not k or label in BROAD:
            continue
        count, raster, stats, _ = cv.connectedComponentsWithStats((local==k).astype(np.uint8),8)
        for j in range(1,count):
            x,y,dx,dy,n = map(int,stats[j])
            if n < max(18,.000082*local.size) or n>.024*local.size or min(dx,dy)<3:
                continue
            region = raster[y:y+dy,x:x+dx]==j
            parent_ids = owner[y:y+dy,x:x+dx][region]
            hist = np.bincount(parent_ids,minlength=256)
            parent = int(hist.argmax())
            if hist[parent]<.62*n:
                continue
            if parent and (nodes[parent-1]['kind']!='scene' or nodes[parent-1]['label']==label):
                continue
            components.append((n,int(k),parent,x,y,dx,dy,region))
    added = []
    for _,k,parent,x,y,dx,dy,region in sorted(components,key=lambda z:-z[0]):
        if len(added)>=12 or len(nodes)>=250:
            break
        left,top = int(x*w/pw),int(y*h/ph)
        right,bottom = math.ceil((x+dx)*w/pw),math.ceil((y+dy)*h/ph)
        roi = np.s_[top:bottom,left:right]
        raw = output[roi]
        pick = (project(region.astype(np.uint8),right-left,bottom-top)!=0)
        pick &= (tentative[roi]==k) & (raw[:,:,0]==parent) & (raw[:,:,1]==0)
        if pick.sum() < .000046*w*h:
            continue
        q = float(votes.owner_q[roi][pick].mean()/255.)
        label = OBJECTS[k]
        if q < (.52 if label in FLORA else .70):
            continue
        # Reject thin coincidences that would be hard to find on the preview.
        center = cv.distanceTransform(np.pad(pick.astype(np.uint8),1),cv.DIST_L2,3)[1:-1,1:-1]
        b,a = np.unravel_index(center.argmax(),center.shape)
        if center[b,a] < 2:
            continue
        i = len(nodes)+1
        raw[:,:,int(bool(parent))][pick] = i
        material = raw[:,:,2]
        mat = votes.material[roi]
        ok = np.asarray([material_allowed(label,key,'scene') for key in MATERIAL_KEYS])
        take = pick & ok[mat] & (votes.material_q[roi]>160)
        material[take] = mat[take]
        label_count = sum(r['label']==label for r in nodes)
        nodes.append(dict(id=i,parent=parent,kind='detail' if parent else 'scene',
                          label=label,name=label+' · 局部'+(' '+str(label_count+1) if label_count else ''),
                          box=[round(left*1000/w,1),round(top*1000/h,1),
                               round(right*1000/w,1),round(bottom*1000/h,1)],
                          anchor=[round((left+a+.5)*1000/w,1),round((top+b+.5)*1000/h,1)],
                          coverage=round(100*pick.sum()/(w*h),4),confidence=round(q,3),
                          needsReview=True,localCandidate=True,luma=[0,0,0],materials=[]))
        added.append(i)
    return added


def update_report(report, raw, preview, atlas):
    """Recompute preview statistics; never silently substitute another global ID."""
    height,width = preview.shape[:2]
    view = project(raw,width,height)
    gray = cv.cvtColor(preview,cv.COLOR_RGB2GRAY)
    for n in report['nodes']:
        mask = view[:,:,int(bool(n['parent']))]==n['id']
        if not mask.any():
            n['needsReview'] = True
            n['coverage'] = 0.
            continue
        x,y,w,h = cv.boundingRect(mask.astype(np.uint8))
        crop = mask[y:y+h,x:x+w].astype(np.uint8)
        depth = cv.distanceTransform(np.pad(crop,1),cv.DIST_L2,3)[1:-1,1:-1]
        v,u = np.unravel_index(depth.argmax(),depth.shape)
        n['box'] = [round(x*1000/width,1),round(y*1000/height,1),
                    round((x+w)*1000/width,1),round((y+h)*1000/height,1)]
        n['anchor'] = [round((x+u+.5)*1000/width,1),round((y+v+.5)*1000/height,1)]
        n['luma'] = np.percentile(gray[mask],[10,50,90]).round(1).tolist()
        n['coverage'] = round(100*mask.mean(),4)
        # Existing material reliabilities come from the global net. A newly
        # seen material is explicitly uncalibrated and is not lighting advice.
        counts = np.bincount(view[:,:,2][mask],minlength=len(MATERIAL))
        total = int(counts.sum())
        known = {a['id']:a for a in n['materials']}
        for idx in np.argsort(-counts):
            idx = int(idx)
            share = counts[idx]/total
            if share < .10 or len(known)>=3:
                break
            if idx==0 or idx in known:
                continue
            key = MATERIAL_KEYS[idx]
            known[idx] = dict(id=idx,key=key,label=MATERIAL[idx],share=round(float(share),3),
                              confidence=0.,uncertain=True,
                              conflict=not material_allowed(n['label'],key,n['kind']),localCandidate=True)
        n['materials'] = list(known.values())
    report['coverage'] = round(100*np.count_nonzero(view[:,:,0])/(width*height),2)
    return view


def pack(raw):
    ok,blob = cv.imencode('.png',raw[:,:,::-1],[cv.IMWRITE_PNG_COMPRESSION,4])
    if not ok:
        raise ValueError('Could not encode segmentation')
    return base64.b64encode(blob).decode('ascii')


def finalize(report, preview, rgb, votes, wide, stats, start=None, face_net=None):
    h,w = rgb.shape[:2]
    ph,pw = preview.shape[:2]
    scale = max(w/pw,h/ph)
    original = decode_report(report)
    base = project(original,w,h)
    atlas = Atlas(report['nodes'])
    raw, provisional, changes = refine(rgb,base,votes,wide,atlas,scale)
    del base
    extra = extra_details(raw,provisional,report,votes)
    del provisional
    if face_net is not None:
        from face_views import assist
        observations=assist(face_net,rgb,raw,report['nodes'],(pw,ph),
                            getattr(face_net,'overview_faces',()),scale)
        stats.update(observations)
    view = update_report(report,raw,preview,atlas)
    # The preview, original grid and ordered node labels are inseparable.
    outline = [(n['label'],n['parent']) for n in report['nodes']]
    key = hashlib.sha256()
    key.update(view)
    key.update(str(outline).encode('utf8'))
    key.update(f'|{w}x{h}|'.encode('ascii'))
    key.update(raw)
    report['signature'] = key.hexdigest()
    report['mask'] = pack(view)
    report['native'] = dict(width=w,height=h,mask=pack(raw))
    report['refinement'] = dict(version=VERSION,mode='global+tiles',width=w,height=h,
                                **stats,**changes,candidates=extra)
    if start is not None:
        report['refinement']['seconds'] = round(time.monotonic()-start,2)
    return report


def run(model, preview, original, report, workers=None):
    start = time.monotonic()
    h,w = original.shape[:2]
    ph,pw = preview.shape[:2]
    if w*h>120000000 or max(w,h)>30000 or min(w,h)<32 or pw>w or ph>h or abs(pw*h-ph*w)>max(w,h):
        raise ValueError('Original and overview do not match')
    detector = Detector(model)
    workers = choose_workers() if workers is None else workers
    person_ids = [n['id'] for n in report['nodes'] if n['kind']=='person']
    mask = np.isin(decode_report(report)[:,:,0],person_ids).astype(np.uint8)
    # A second zoom supplies context for the native level. For modest images
    # the whole view already covers this scale, so skip the extra model calls.
    wide, count = None, 0
    if max(w,h)>2650:
        size = (max(32,round(w/2.5)),max(32,round(h/2.5)))
        context = cv.resize(original,size,interpolation=cv.INTER_AREA)
        wide, summary = collect(context,project(mask,*size),detector,workers)
        count = summary['tiles']
    size = 1024 if max(w,h)>1800 else min(768,max(384,round(max(w,h)*.60)))
    votes, stats = collect(original,project(mask,w,h),detector,workers,size,size//4)
    stats['contextTiles'] = count
    use_faces=os.environ.get('OYSTER_APOLLO_FACE_VIEWS')=='1'
    return finalize(report,preview,original,votes,wide,stats,start,model if use_faces else None)
