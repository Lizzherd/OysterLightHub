"""Fuse visible masks. IDs are local to one preview, never identities or depth estimates."""
import math
import os
from inference import Models,bbox,components,cv,dilate,np,union
from labels import BODY,COCO,FACE,SCENE,MATERIAL,MATERIAL_KEYS


# Apply a conflict check after both independent networks have run. Never
# change a pixel to a material that DMS did not actually predict.
APPEARANCE={
    '头发':{'hair','fur','fabric'},'面部':{'skin'},'上唇':{'skin'},'下唇':{'skin'},'鼻子':{'skin'},
    '眉毛':{'hair','skin'},'眼睛':set(),'颈部':{'skin','fabric'},'耳朵':{'skin'},
    '耳饰':{'metal','gem','plastic','glass'},'眼镜':{'glass','metal','plastic','clearPlastic'},
    '首饰':{'metal','gem','glass','plastic','fabric'},'天空':{'sky'},
}
CLOTH={'上衣','裤子','连衣裙','半身裙','帽子','腰带','围巾','鞋','包袋','窗帘','衣物'}
for name in CLOTH:
    APPEARANCE[name]={'fabric','leather','fur','metal','plastic','rubber','gem','paper'}
MIXED={'衣物','眼镜','帽子','摩托车','自行车','车辆','鞋','手','足部','首饰','耳饰','包袋','裤子'}
DISPUTED={'sky','ice','snow','water','fire','hair','skin'}


def material_allowed(category,key,kind):
    if not key or key=='unknown':return False
    if category in APPEARANCE:return key in APPEARANCE[category]
    if kind=='person':return key not in ('ice','snow','fire','sky','soil','water','stone','asphalt')
    if kind=='part':return key not in ('ice','snow','fire','soil','sky','stone','water','asphalt')
    if key in ('skin','hair'):return False
    if key=='sky':return category=='天空'
    if key=='ice':return category in ('水面','河流','山体','湖面')
    if key=='water':return category in ('水面','河流','湖面','喷泉','海面','泳池','瀑布')
    return True


def trusted_mask(category,kind,mat,score):
    allowed=np.asarray([material_allowed(category,k,kind) for k in MATERIAL_KEYS])
    return allowed[mat]&(score>=.43)

def face_intersects(mask,face):
    x,y,w,h,_=face
    a,b=int(x),int(y)
    t=max(3,round(.23*min(w,h)))
    return mask[max(0,b-t):b+t,max(0,a-t):a+t].mean()>.10


def person_seeds(instances,semantic,confidence,faces):
    h,w=semantic.shape
    people=[(s,m.copy()) for k,s,m in instances if k==1]
    used=np.zeros_like(semantic,bool)
    for _,m in people: used|=m
    # Rescue missed people only where the scene parser and face detector agree
    # or where the scene segment is substantial. Never invent an invisible body.
    for p in components((semantic==12)&(confidence>.32),max(60,.001*h*w)):
        if (p&used).sum()>.21*p.sum():continue
        if p.mean()<.013 and not any(face_intersects(p,f) for f in faces):continue
        people.append((float(np.median(confidence[p])),p))
        used|=p
    for f in faces:
        if not any(face_intersects(p,f) for _,p in people):
            cx,cy,bw,bh,s=f
            p=np.zeros_like(semantic,np.uint8)
            cv.ellipse(p,(int(cx),int(cy)),(max(2,int(.51*bw)),max(2,int(.52*bh))),0,0,360,1,-1)
            people.append((s,p!=0))
    people=sorted(people,key=lambda t:-int(t[1].sum()))[:8]
    return sorted(people,key=lambda t:bbox(t[1])[0])


def human_parts(net,rgb,seed,nearby,available,faces):
    h,w=seed.shape
    x,y,X,Y=bbox(seed,.13)
    roi=np.s_[y:Y,x:X]
    body,conf,gear,gconf=net.person(rgb[roi])
    # A cropped parser may expand a hand far beyond a wrist or a sword.
    allowed=dilate((seed|nearby)[roi],max(2,round(.035*min(X-x,Y-y)))) & available[roi]
    footprint=(body>0)&(conf>.48)&allowed
    data=np.zeros((h,w),np.uint8)
    score=np.zeros((h,w),np.float32)
    names={i:n for i,n in enumerate(BODY)}
    indexes={n:k for k,n in names.items()}
    def put(region,mask,part,q):
        if part not in indexes:
            indexes[part]=len(names)
            names[indexes[part]]=part
        data[region][mask]=indexes[part]
        score[region][mask]=q[mask]

    for k in np.unique(body[footprint]):
        put(roi,footprint&(body==k),BODY[k],conf)
    # Use independent evidence to recover footwear and accessories or fill clear holes.
    for k,label in [(1,'帽子'),(2,'头发'),(3,'眼镜'),(4,'上衣'),(5,'半身裙'),(6,'裤子'),(7,'连衣裙'),
                    (8,'腰带'),(9,'鞋'),(10,'鞋'),(12,'腿'),(13,'腿'),(14,'手臂'),(15,'手臂'),(16,'包袋'),(17,'围巾')]:
        flag=(gear==k)&(gconf>.62)&allowed
        if label=='鞋':
            flag&=(body==15)|(body==14)|(body==0)|(body==6)
        elif label in ('眼镜','腰带','帽子','包袋','围巾'):
            flag&=(gconf>conf+.08)|(body==0)
        else:
            flag&=(data[roi]==0)&(gconf>.73)
        if flag.any():put(roi,flag,label,gconf)
    # An isolated hand label inside a detected hairstyle often represents a
    # bright ornament. Keep it for review only if it touches a possible arm.
    for det in faces:
        region,face,p=net.face_parts(rgb,det)
        x0,y0=region[1].start,region[0].start
        yy,xx=np.ogrid[:p.shape[0],:p.shape[1]]
        fx,fy,fw,fh,_=det
        prior=((xx+x0-fx)/fw)**2+((yy+y0-fy)/fh)**2
        # Refine facial parts locally, do not replace the outfit with a crop edge.
        for k in np.unique(face):
            if k in (0,16):continue
            name=FACE[k]
            gate=1.05 if name in ('帽子','头发','颈部','项链','耳饰') else .64
            flag=(face==k)&(p>.38)&(prior<gate)&available[region]
            if name=='头发':
                flag&=(data[region]==0)|(data[region]==indexes['头发'])|(prior<.42)
            if flag.any():put(region,flag,name,p)
    min_pixels=max(5,int(seed.sum()*.00022))
    details=[]
    for k,label in names.items():
        if not k:continue
        part=data==k
        if not part.any():continue
        small=label in ('眉毛','眼睛','鼻子','上唇','下唇','口腔','耳饰','耳朵','项链','首饰','眼镜')
        minimum=max(3,int(seed.sum()*.000022)) if small else min_pixels
        if label in ('手','足部','鞋','眼睛','眉毛','耳饰','耳朵','腿','手臂'):
            groups=list(components(part,minimum))[:2]
            groups.sort(key=lambda m:bbox(m)[0])
        else:
            groups=[union(part,minimum)]
        if not small:groups=[m for m in groups if m.sum()>=max(10,min_pixels*3)]
        for j,m in enumerate(groups):
            if not m.any():continue
            side=('画面左' if j==0 else '画面右') if len(groups)==2 else ''
            details.append((label,side,m,float(score[m].mean())))
    return details


def indoor_background(sem,confidence,owner,people):
    # The calibration set contains indoor scenes only. Require both convincing
    # interior fixtures and a room envelope. Keep unknown pixels, people,
    # foreground instances and possible exterior views out of the adapter.
    clear=confidence>=.56
    def regions(indices):
        return np.isin(sem,indices)&clear
    fixture=regions([5,7,10,18,19,23,35,37,45,47,49,50,65,70,89])
    envelope=regions([0,3,5])
    external=regions([1,2,4,6,9,11,13,16,21,26,29,34,46,48,52,60,68,72,94,109,113,128])
    if fixture.mean()<.024 or envelope.mean()<.16 or external.mean()>.018:
        return None
    avoid=people|(sem==12)|(owner!=0)|external|(sem==8)
    safe=clear&~dilate(avoid,max(2,round(.012*min(owner.shape))))
    return safe if safe.any()else None

def scan(net,rgb):
    net.fused=False
    h,w=rgb.shape[:2]
    net.pyrois_version=None
    sem,sem_conf=net.scene(rgb)
    instances=net.instances(rgb)
    faces=net.faces(rgb)
    net.overview_faces=tuple(faces)  # Internal only. Tiles may cut through a face.
    mat,mc=net.material(rgb)
    result=Map(rgb,mat,mc)
    people=person_seeds(instances,sem,sem_conf,faces)
    reserved=np.zeros((h,w),bool)
    for _,m in people:reserved|=m
    # For overlapping detections the smaller, more specific visible object wins.
    # Assignment is a two-dimensional ownership heuristic, not a depth order.
    for k,score,m in sorted(instances,key=lambda t:int(t[2].sum())):
        if k==1:continue
        region=m & (result.owner==0)
        if region.sum()<h*w*.0008:continue
        if (m&reserved).sum()>.65*m.sum() and k not in (27,28,31,32,33):continue
        result.add(COCO[k],region,'instance',score)
    for j,(s,seed) in enumerate(people,1):
        available=result.owner==0
        competing=np.zeros((h,w),bool)
        for k,(_,other) in enumerate(people,1):
            if j!=k:competing|=other
        seed=seed & available
        if seed.sum()<80:continue
        far=max(2,min(40,round(math.sqrt(seed.sum())*.08)))
        near=(sem==12)&dilate(seed,far)&~competing
        seen=[f for f in faces if face_intersects(seed,f)]
        details=human_parts(net,rgb,seed,near,available&(~competing|seed),seen)
        for f in seen:faces.remove(f)
        full=(seed|near)&available
        for _,_,m,_ in details:full|=m
        # Refine tiny material patches using their surrounding person crop.
        # Preserve the full-frame result elsewhere and report unresolved gaps.
        x,y,X,Y=bbox(full,.13)
        if j<=3 and min(X-x,Y-y)>48 and full.mean()<.48:
            sl=np.s_[y:Y,x:X]
            detail,confidence=net.material(rgb[sl])
            for part,_,mask,_ in details:
                choose=(mask[sl] & trusted_mask(part,'part',detail,confidence)
                    & ((confidence>mc[sl]-.075)|~trusted_mask(part,'part',mat[sl],mc[sl])))
                mat[sl][choose]=detail[choose]
                mc[sl][choose]=confidence[choose]
        pid=result.add('人物',full,'person',s,title='人物 '+str(j))
        for name,side,m,conf in details:
            result.add(name,m,'part',conf,parent=pid,title=side+name)
    adjusted=0
    # Experimental reliability scores did not generalize to actual viewer
    # regions. Keep the DMS material classes and gate only this calibration.
    if net.adapters and os.environ.get('OYSTER_PHLEGON_ADAPTER')=='1':
        from phlegon import calibrate,available as calibrated
        if calibrated():
            zone=indoor_background(sem,sem_conf,result.owner,reserved)
            if zone is not None:
                # Preserve the original DMS class decisions and the p=.35 floor.
                scores=mc[zone]
                revised=calibrate(mat[zone],scores)
                adjusted=int(np.count_nonzero(revised!=scores))
                # Calibrated probabilities control explanations and review.
                # Keep pixel IDs and geometry tied to the original DMS scores.
                if adjusted:
                    result.reliability=mc.copy()
                    result.reliability[zone]=revised
    # Keep parts with distinct silhouettes as separate scene regions.
    possible=[]
    for k in np.unique(sem):
        free=(sem==k)&(result.owner==0)&(sem_conf>.24)
        if k==12:continue
        cutoff=max(32,h*w*.0014)
        if free.sum()<cutoff:continue
        for index,m in enumerate(components(free,cutoff)):
            if index>=4:break
            score=float(sem_conf[m].mean())
            if score>=.35:possible.append((int(m.sum()),int(k),score,m))
    for _,k,score,m in sorted(possible,key=lambda t:-t[0])[:32]:
        result.add(SCENE[k],m,'scene',score)
    result.add_surfaces()
    report=result.export()
    report['adapters']={'aethon':net.fused,'phlegonPixels':adjusted}
    if getattr(net,'eous_report',None):
        report['adapters']['eous']=net.eous_report
    if getattr(net,'pyrois_version',None):
        report['adapters']['pyroisExperiment']=net.pyrois_version
    if net.fused:
        from aethon import active_version
        report['adapters']['aethonVersion']=active_version()
    return report


class Map:
    def __init__(self,rgb,materials,confidence):
        self.h,self.w=rgb.shape[:2]
        self.light=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
        self.owner=np.zeros(self.light.shape,np.uint8)
        self.part=np.zeros_like(self.owner)
        self.material=materials
        self.conf=confidence
        self.reliability=confidence
        self.nodes=[]
        self.index={}

    def surface(self,mask,category,kind):
        # Report what the visual material network saw, not a fixed class dictionary.
        # A material label unsupported by scene context stays uncertain.
        values=self.material[mask]
        probabilities=self.reliability[mask]
        counts=np.bincount(values,minlength=len(MATERIAL))
        votes=[]
        for i in np.argsort(-counts):
            i=int(i)
            fraction=counts[i]/len(values)
            if fraction<.07:break
            if i==0:continue
            score=float(probabilities[values==i].mean())
            key=MATERIAL_KEYS[i]
            conflict=not material_allowed(category,key,kind)
            votes.append(dict(id=i,key=key,label=MATERIAL[i],share=round(fraction,3),
                              confidence=round(score,3),uncertain=bool(score<.57 or conflict or fraction<.22),conflict=conflict))
            if len(votes)==3:break
        return sorted(votes,key=lambda v:(v['conflict'],v['uncertain'],-v['share']))

    def add(self,category,mask,kind,confidence,parent=0,title=None):
        if len(self.nodes)>=250 or not mask.any():return 0
        node_id=len(self.nodes)+1
        if parent:
            if np.any(self.owner[mask]!=parent):
                raise ValueError('Part outside person')
            self.part[mask]=node_id
        else:
            self.owner[mask]=node_id
        x,y,X,Y=bbox(mask)
        # This interior anchor cannot land in a hole, unlike a box centroid.
        patch=mask[y:Y,x:X].astype(np.uint8)
        dt=cv.distanceTransform(np.pad(patch,1),cv.DIST_L2,3)[1:-1,1:-1]
        b,a=np.unravel_index(dt.argmax(),dt.shape)
        def point(u,v):
            return [round(float(u)*1000/self.w,1),round(float(v)*1000/self.h,1)]
        box=[*point(x,y),*point(X,Y)]
        light=np.percentile(self.light[mask],[10,50,90]).round(1).tolist()
        mats=self.surface(mask,category,kind)
        if kind!='person':
            ids=self.material[mask]
            good=trusted_mask(category,kind,ids,self.conf[mask])
            self.material[mask]=np.where(good,ids,0)
        review=bool(confidence<.56 or category in MIXED or (mats and mats[0]['conflict']))
        if title is None:
            count=self.index.get(category,0)+1
            self.index[category]=count
            title=category+(' '+str(count) if count>1 else '')
        self.nodes.append(dict(id=node_id,parent=parent,kind=kind,label=category,name=title,
             box=box,anchor=point(x+a+.5,y+b+.5),coverage=round(100*mask.mean(),4),
             needsReview=review,confidence=round(float(confidence),3),luma=light,materials=mats))
        return node_id

    def add_surfaces(self):
        # Only subdivide a sufficiently large background. All candidate patches
        # are inside one owner, so a material in another object cannot be selected.
        for node in self.nodes.copy():
            if node['kind']not in ('scene','instance') or node['coverage']<1.8:continue
            mid=node['id']
            owner=self.owner==mid
            count=owner.sum()
            found=[]
            for k in np.unique(self.material[owner]):
                if not k or MATERIAL_KEYS[k] in DISPUTED:continue
                good=owner & (self.material==k)&(self.conf>.61)
                if not .007*count<good.sum()<.82*count:continue
                for region in components(good,max(105,.0013*self.h*self.w)):
                    found.append((int(region.sum()),int(k),region))
            for _,k,region in sorted(found,key=lambda q:-q[0])[:5]:
                label=node['name']+' · '+MATERIAL[k]
                self.index[label]=self.index.get(label,0)+1
                suffix=' '+str(self.index[label])if self.index[label]>1 else ''
                self.add(MATERIAL[k],region,'surface',self.conf[region].mean(),mid,label+suffix)
        for n in self.nodes:
            if n['kind']=='person':
                m=(self.owner==n['id'])&(self.part==0)
                self.material[m]=np.where(trusted_mask(n['label'],'person',self.material[m],self.conf[m]),self.material[m],0)

    def export(self):
        import base64,hashlib
        # Exact PNG channels after RGB decoding: parent object, fine part, material.
        raw=np.stack([self.owner,self.part,self.material],axis=2)
        packed=cv.imencode('.png',raw[:,:,::-1],[cv.IMWRITE_PNG_COMPRESSION,4])[1].tobytes()
        outline=[(n['label'],n['parent'])for n in self.nodes]
        key=hashlib.sha256(raw.tobytes()+str(outline).encode('utf8')).hexdigest()
        return dict(format='OysterLightLab/Apollo/1',version='1.0.0',width=self.w,height=self.h,
          signature=key,nodes=self.nodes,materials=[dict(id=i,key=k,label=MATERIAL[i])for i,k in enumerate(MATERIAL_KEYS)],
          channels=['object','part','material'],coverage=round(100*np.count_nonzero(self.owner)/self.owner.size,2),
          mask=base64.b64encode(packed).decode('ascii'))
