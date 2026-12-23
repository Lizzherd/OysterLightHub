// Pixel review is identical in the panel and on the local service. Scores are display values.
(function(root,make){
  if(typeof module==='object'&&module.exports)module.exports=make(require('./paint'));
  else root.OysterReview=make(root.OysterPaint);
})(globalThis,function(P){
  'use strict';
  const scopes={portrait:'人像',product:'静物与产品',scene:'场景与建筑',general:'通用'};
  const portrait='仅对真实低调人像的自然补光生效。参考相邻颈部和手部，脸部主光优先一层暖中性 softlight，图层约 45–56%，2 至 3 笔低流量 15–32%，主笔羽化约脸宽的 20–30%，边缘逐步衰减。保留刘海投影、虹膜、唇色和鼻翼，避免硬挖眼圈、描边、叠加多层全明度滤色或额外白点。低位反射主要接颈部与手。检查脸颈差，勿让脸部自发光。按脸大小、光源和原片调整，明确的创作要求优先。';
  const guides={
    face:['脸颈亮度差扩大','让面部与颈侧共同受光，降低颊部重复笔触的流量，回光接到颈侧，保留下颌影。'],
    skin:['面颊提亮过多','减小面光覆盖和叠加强度，先用一层低流量柔光顺脸部转折铺开。'],
    eye:['眼部提亮过多','避免滤色覆盖眼窝、虹膜和眼线，沿眼眶柔和减弱主光。'],
    lip:['唇色可能变浅','减少口周滤色和白色反射，保留唇线明暗与原妆。'],
    spill:['光线进入保护区','顺实际遮挡轮廓扣回溢光，软度只向可见受光面延伸。'],
    contrast:['背光面比目标提亮更多','重新核对相机方向与灯光入射方向，在受光面塑形，让背面保留接触阴影。'],
    white:['原高光继续变亮','抑制明亮区域的滤色与线性减淡，让白纱、云层或反光仍有纹理。'],
    clip:['新增通道饱和','将高亮反射限制在必要的切面，减弱已有亮点的增亮幅度。'],
    channelFloor:['颜色通道降到零','深色衣料或高饱和颜色可能出现色块。请检查 PS 校样中的暗端通道，先减弱局部减光和偏色，必要时打开「保护接近归零的通道」。'],
    nearwhite:['接近纯白的面积增加','先看白纱、浅发与灯罩的纹理。把已有亮部从增亮蒙版柔和扣回，保留有方向的小面积反光。'],
    detail:['局部纹理反差下降','先检查环境压光与局部曲线有没有重复覆盖。比较开关图层的局部反差，保护织物或发束，再调整流量。'],
    tint:['保护色偏移','分离染色光与亮度层，减弱保护区内的有色漫反射，避免全局串色。'],
    emptyMask:['生成了空蒙版','每层先画出受光面，再在这一层扣除遮挡。不要将擦除笔触单独放在新图层。'],
    contactEdge:['接触边缘出现较强暗带','放大核对接触点附近的指尖、鞋面或物体轮廓。如果阴影越界，保护主体并提高「保护区羽化」，或用低流量橡皮擦修正。保留合理的贴地投影。'],
    contact:['接触影可能压到主体','核查手指、鞋面或产品底边。接触影只留在承接面的缝隙，已有深影时减小流量，擦回物体表面。'],
    bounce:['局部反光的远处增亮更强','检查近处和远处是否确为同材质、同朝向且无遮挡。核实后再按距离、遮挡和面朝向调整范围，保留原有纹理和镜面高光。'],
    still:['几乎看不到变化','先核对蒙版与选区交集、灯位和目标，确认有效覆盖后再调整强度。']
  };
  // Apollo reports in the browser and the smaller guidance sent to Astra
  // use different field names for the same uncertainty flag.
  function subjectFor(choice,mode,regions=[],edits={}){
    if(choice!=='auto'||mode!=='create')return choice;
    const person=regions.some(n=>n.kind==='person'&&n.coverage>=1&&
      !(n.review??(n.needsReview&&!edits?.[n.id]?.name?.trim())));
    return person?'portrait':choice;
  }
  function scopeFor(choice,message,scene,probes=[]){
    if(Object.hasOwn(scopes,choice))return choice;
    const s=(message||'')+' '+(scene?.lights||[]).filter(l=>l.active!==false&&l.intensity!==0)
      .flatMap(l=>[l.name,l.relight?.subject]).join(' ');
    if(/人像|肖像|人物|模特|写真|面部|五官|皮肤|肤色|脸|颊|刘海|颈部|眼神|\bcosplay\b|cos正片|\b(?:portrait|skin|face)\b/i.test(s))return 'portrait';
    if(/商品|静物|产品|瓶身|包装|珠宝|金属件|product|still life/i.test(s))return 'product';
    if(probes.some(p=>['cheek','cheek2','neck','eye','lip'].includes(p.role)))return 'portrait';
    if(/风景|街景|建筑|景观|树林|天空|室内|landscape|interior|architecture/i.test(s))return 'scene';
    return 'general';
  }
  const round=n=>Math.round(n*10)/10;
  const luma=(a,i)=>a[i]*.2126+a[i+1]*.7152+a[i+2]*.0722;
  function sampleArea(w,h,p){
    const cx=p.x*w/1000,cy=p.y*h/1000,r=Math.max(1,p.radius*Math.min(w,h)/1000);
    return {role:p.role,cx,cy,r2:r*r,x0:Math.max(0,Math.floor(cx-r)),x1:Math.min(w,Math.ceil(cx+r)),
      y0:Math.max(0,Math.floor(cy-r)),y1:Math.min(h,Math.ceil(cy+r)),
      a:0,b:0,u:0,v:0,rg:0,bg:0,n:0};
  }
  function sampleStrip(g,w,data,out,top,bottom){
    const {cx,cy,x0,x1,r2}=g;
    for(let y=Math.max(top,g.y0);y<Math.min(bottom,g.y1);y++){
      for(let x=x0;x<x1;x++){
        const i=(y*w+x)*4,j=i-4*w*top;
        if(!data[i+3]||(y+.5-cy)**2+(x+.5-cx)**2>r2)continue;
        const a=luma(data,i),b=luma(out,j);
        g.n++;g.a+=a;g.b+=b;g.u+=a*a;g.v+=b*b;
        g.rg+=out[j]-out[j+1]-data[i]+data[i+1];
        g.bg+=out[j+2]-out[j+1]-data[i+2]+data[i+1];
      }
    }
  }
  function sampled({a,b,u,v,rg,bg,n,role}){
    if(!n)return null;
    const sd=(sum,q)=>round(Math.sqrt(Math.max(0,q/n-(sum/n)**2)));
    return {role,n,before:round(a/n),after:round(b/n),delta:round((b-a)/n),
      sdBefore:sd(a,u),sdAfter:sd(b,v),cast:round(Math.max(Math.abs(rg),Math.abs(bg))/n)};
  }
  // A single well-preserved contact probe can miss an adjacent finger.
  // Take the 90th percentile just outside the same object. This is a hint:
  // a real contact shadow can legitimately be dark.
  function contactArea({width:w,height:h,apollo},p){
    if(!apollo||!p||apollo.data?.length!==w*h*4)return null;
    const ox=Math.min(w-1,Math.floor(p.x*w/1000)),oy=Math.min(h-1,Math.floor(p.y*h/1000));
    const raw=apollo.data,id=raw[4*(oy*w+ox)];
    if(!id)return null;
    const r=Math.max(5,Math.ceil(Math.max(14,3*p.radius)*(Math.min(w,h)/1000)));
    return {ox,oy,raw,id,r,drops:[]};
  }
  function contactStrip(g,{width:w,height:h,data},out,top,bottom){
    const {ox,oy,raw,id,r,drops}=g;
    for(let y=Math.max(1,oy-r,top);y<=Math.min(h-2,oy+r,bottom-1);y++){
      for(let x=Math.max(1,ox-r);x<=Math.min(w-2,ox+r);x++){
        if((x-ox)**2+(y-oy)**2>r*r)continue;
        const j=4*(y*w+x);
        if(!data[j+3]||raw[j]===id)continue;
        if(raw[j-4]!==id&&raw[j+4]!==id&&raw[j-w*4]!==id&&raw[j+w*4]!==id)continue;
        drops.push(luma(data,j)-luma(out,j-4*w*top));
      }
    }
  }
  // One reducer for the canvas and Photoshop's streamed original-size proof.
  // Only the reference, a bounded output strip and a few scalar statistics
  // have to coexist. Pixel coordinates always refer to the complete image.
  // A second cheek probe may belong to a different subject. Assign only
  // anonymous, per-report groups when the Apollo region is unambiguous.
  function separatePeople(img,probes){
    const {width:w,height:h,data,apollo}=img,raw=apollo?.data;
    if(raw?.length!==w*h*4||!Array.isArray(apollo.nodes))return null;
    const people=new Set(apollo.nodes.filter(n=>n.kind==='person').map(n=>n.id));
    if(people.size<2)return null;
    const ids=new Map(),groups=new Map();
    for(const p of probes){
      if(!['cheek','cheek2','neck'].includes(p.role))continue;
      const {cx,cy,r2,x0,x1,y0,y1}=sampleArea(w,h,p);
      const id=raw[4*(Math.min(h-1,Math.floor(cy))*w+Math.min(w-1,Math.floor(cx)))];
      if(!people.has(id))continue;
      let total=0,owned=0;
      for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){
        const j=(y*w+x)*4;
        if(!data[j+3]||(x+.5-cx)**2+(y+.5-cy)**2>r2)continue;
        total++;
        if(raw[j]===id)owned++;
      }
      if(total<4||owned<total*.9)continue;
      if(!ids.has(id))ids.set(id,ids.size+1);
      groups.set(p.role,ids.get(id));
    }
    return ids.size>1?groups:null;
  }
  function collector(img,points){
    const {width:w,height:h,data:a}=img,probes=P.validProbes(points);
    if(!w||!h||a?.length!==w*h*4)throw Error('校样原片尺寸不符。');
    const areas=probes.map(p=>sampleArea(w,h,p));
    const groups=separatePeople(img,probes);
    const edge=contactArea(img,probes.find(p=>p.role==='contact'));
    let top=0;
    const totals={count:0,changed:0,clipped:0,floor:0,near:0,brighter:0,darker:0};
    function add(out){
      const bottom=top+out.length/(w*4);
      if(!Number.isInteger(bottom)||bottom<=top||bottom>h||out.BYTES_PER_ELEMENT!==1)
        throw Error('校样像素行数不符。');
      for(let i=top*w*4,j=0;j<out.length;i+=4,j+=4){
        if(!a[i+3])continue;
        totals.count++;
        if(a[i]===out[j]&&a[i+1]===out[j+1]&&a[i+2]===out[j+2])continue;
        const z=luma(out,j)-luma(a,i);
        if(Math.abs(z)>=2){totals.changed++;if(z>0)totals.brighter++;else totals.darker++;}
        // A pre-existing blue limit must not hide a new limit on red.
        if(a[i]<255&&out[j]===255||a[i+1]<255&&out[j+1]===255||a[i+2]<255&&out[j+2]===255)totals.clipped++;
        if(a[i]>0&&out[j]===0||a[i+1]>0&&out[j+1]===0||a[i+2]>0&&out[j+2]===0)totals.floor++;
        if(Math.min(a[i],a[i+1],a[i+2])<250&&Math.min(out[j],out[j+1],out[j+2])>=250)totals.near++;
      }
      for(const area of areas)if(area.y0<bottom&&area.y1>top)sampleStrip(area,w,a,out,top,bottom);
      if(edge)contactStrip(edge,img,out,top,bottom);
      top=bottom;
    }
    function finish(){
      if(top!==h)throw Error('校样尚未读取完毕。');
      const drops=edge?.drops;
      let drop;
      if(drops?.length>=5){
        drops.sort((a,b)=>a-b);
        drop=round(drops[Math.floor((drops.length-1)*.9)]);
      }
      const values=areas.map(sampled).filter(Boolean);
      if(groups)for(const v of values)if(groups.has(v.role))v.person=groups.get(v.role);
      return result(totals,values,drop);
    }
    return {add,finish};
  }
  function evaluate(img,out,points){
    const scan=collector(img,points);
    scan.add(out);
    return scan.finish();
  }
  function result({count,changed,clipped,floor,near,brighter,darker},values,drop){
    const d=Object.fromEntries(values.map(s=>[s.role,s]));
    const pct=z=>Math.round(100000*z/Math.max(1,count))/1000;
    const tests={clip:pct(clipped),channelFloor:pct(floor),nearwhite:pct(near),still:pct(changed)};
    const cheeks=[d.cheek,d.cheek2].filter(Boolean);
    if(cheeks.length){
      const separate=cheeks.some(c=>c.person)&&d.cheek?.person!==d.cheek2?.person;
      const mean=list=>round(list.reduce((z,s)=>z+s.delta,0)/list.length);
      tests.skin=separate?Math.max(...cheeks.map(s=>s.delta)):mean(cheeks);
      if(d.neck){
        const same=cheeks.filter(c=>c.person===d.neck.person);
        if(same.length)tests.face=round(mean(same)-d.neck.delta);
      }
    }
    if(d.eye)tests.eye=d.eye.delta;
    if(d.lip)tests.lip=d.lip.delta;
    if(d.protected)tests.spill=Math.abs(d.protected.delta);
    if(d.lit&&d.shade)tests.contrast=round(d.shade.delta-d.lit.delta);
    if(d.highlight?.before>=210)tests.white=d.highlight.delta;
    if(d.texture?.sdBefore>=6)tests.detail=round(100*(1-d.texture.sdAfter/d.texture.sdBefore));
    if(d.neutral)tests.tint=d.neutral.cast;
    if(d.contact){
      tests.contact=-d.contact.delta;
      if(drop!==undefined)tests.contactEdge=drop;
    }
    if(d.nearBounce&&d.farBounce)tests.bounce=round(d.farBounce.delta-d.nearBounce.delta);
    const limits={clip:.05,channelFloor:.10,nearwhite:.01,face:16,skin:28,eye:12,lip:16,spill:6,contrast:6,white:3,detail:24,tint:10,contact:12,contactEdge:20,bounce:8};
    const flags=Object.keys(tests).filter(k=>k==='still'?tests[k]<.005:tests[k]>limits[k]&&(k!=='nearwhite'||near>=4));
    return {values,tests,flags,brighter:pct(brighter),darker:pct(darker),newClips:clipped,newChannelFloors:floor,newNearWhites:near};
  }
  // Compare two local renders on the same grid. Leave all other layers
  // in place, including nonlinear adjustments above this light.
  function relightChecks(img,scene,plan,masks,gain=100,clip=null,full=null){
    const {width:w,height:h}=img,out=[];
    for(const [i,lamp] of (scene?.lights||[]).entries()){
      if(lamp.intensity===0||lamp.active===false||lamp.relight?.mode!=='create')continue;
      const source=i+1,target=lamp.relight.target;
      const linked=l=>l.source===source||l.supports?.includes(source);
      const active=plan.layers.filter(l=>linked(l)&&l.visible!==false&&l.opacity>0);
      const result={source,layers:active.length,shared:active.some(l=>l.supports?.length>0),target:!!target};
      out.push(result);
      if(!active.length){result.status=plan.layers.some(linked)?'muted':'unlinked';continue;}
      full??=P.composite(img,plan.layers,masks,gain,clip);
      const off=P.composite(img,plan.layers.map(l=>linked(l)?{...l,visible:false}:l),masks,gain,clip);
      const x=target&&target.x*w/1000,y=target&&target.y*h/1000,r=Math.max(1.5,Math.min(w,h)*.01);
      let changed=0,count=0,signed=0,abs=0,hit=0,valid=0;
      for(let j=0;j<w*h;j++){
        const k=j*4;
        if(!img.data[k+3])continue;
        const v=Math.max(Math.abs(full[k]-off[k]),Math.abs(full[k+1]-off[k+1]),Math.abs(full[k+2]-off[k+2]));
        if(v)changed++;
        if(!target||(j%w+.5-x)**2+(Math.floor(j/w)+.5-y)**2>r*r)continue;
        count++;
        if(clip&&!clip[j])continue;
        valid++;if(v)hit++;
        signed+=luma(full,k)-luma(off,k);abs+=v;
      }
      result.changedPixels=changed;
      if(target&&valid){
        result.delta=round(signed/valid);
        result.meanChannelShift=round(abs/valid);
        result.targetChangedPct=round(hit/valid*100);
      }
      result.status=!count&&target?'transparent':target&&!valid?'outside':!changed?'unchanged':
        target&&!hit?'miss':target&&abs/valid<1?'weak':result.shared?'shared':'changed';
    }
    return out;
  }
  const lampIssues={muted:'关联图层已隐藏或强度为零',unlinked:'没有可追踪的关联图层',transparent:'落点附近缺少有效像素',
    outside:'落点在选区外',unchanged:'开关关联图层没有可见差异',miss:'关联层有变化，但受光点周围没有变化',
    weak:'受光点附近的变化很弱'};
  function lampWarning(checks){
    return checks.filter(c=>Object.hasOwn(lampIssues,c.status)).map(c=>'光源 '+c.source+' · '+lampIssues[c.status]).join('。');
  }
  function inspect(img,plan,gain=100,clip=null){
    const masks=plan.layers.map(l=>P.mask(l,img));
    return evaluate(img,P.composite(img,plan.layers,masks,gain,clip),plan.probes);
  }
  const format='OysterLightLab/Experience/1';
  const empty=()=>({format,enabled:true,record:true,builtin:true,study:true,lessons:[],patterns:[]});
  const must=check=>{if(!check)throw Error('经验文件格式无效，请从「复盘与经验」导出后再导入。');};
  function validate(raw){
    must(raw?.format===format&&typeof raw.enabled==='boolean'&&typeof raw.record==='boolean'&&typeof raw.builtin==='boolean');
    must(raw.study===undefined||typeof raw.study==='boolean');
    must(Array.isArray(raw.lessons)&&raw.lessons.length<=100&&Array.isArray(raw.patterns)&&raw.patterns.length<=Object.keys(scopes).length*Object.keys(guides).length);
    const seen=new Set();
    function unique(k){must(!seen.has(k));seen.add(k);}
    function field(v,limit){
      must(typeof v==='string'&&v.trim().length>0&&v.length<=limit);
      return v.trim().replace(/[\u0000-\u001f\u007f]/g,' ');
    }
    const lessons=raw.lessons.map(l=>{
      must(l&&Object.hasOwn(scopes,l.scope)&&typeof l.scope==='string'&&typeof l.enabled==='boolean');
      const problem=field(l.problem,120),action=field(l.action,360),evidence=field(l.evidence,220);
      unique(JSON.stringify([l.scope,problem,action]));
      return {scope:l.scope,problem,action,evidence,enabled:l.enabled};
    });
    const patterns=raw.patterns.map(p=>{
      must(p&&typeof p.scope==='string'&&Object.hasOwn(scopes,p.scope)&&typeof p.code==='string'&&Object.hasOwn(guides,p.code));
      unique(p.scope+'-'+p.code);
      for(const k of ['passed','failed'])must(Number.isSafeInteger(p[k])&&p[k]>=0&&p[k]<=1000000000);
      must(typeof p.enabled==='boolean');
      return {scope:p.scope,code:p.code,passed:p.passed,failed:p.failed,enabled:p.enabled};
    });
    return {format,enabled:raw.enabled,record:raw.record,builtin:raw.builtin,study:raw.study!==false,lessons,patterns};
  }
  function activePattern(p){return p.enabled&&p.passed>p.failed;}
  // A previous observation is eligible only for the same document, selection and rig.
  // Re-run both plans at the SAME points. New warnings prevent a positive result.
  function compare(before,now){
    const resolved=[],persisted=[],unverified=[];
    for(const code of before?.flags||[]){
      if(!Object.hasOwn(now.tests,code))unverified.push(code);
      else if(now.flags.includes(code))persisted.push(code);
      else resolved.push(code);
    }
    const added=before?now.flags.filter(k=>!before.flags.includes(k)):[];
    return {resolved,persisted,added,unverified};
  }
  function update(profile,scope,comparison,used){
    if(!profile.enabled||!profile.record||!Object.hasOwn(scopes,scope))return;
    for(const code of new Set(used)){
      if(!Object.hasOwn(guides,code))continue;
      const pass=comparison.resolved.includes(code)&&!comparison.added.length&&!comparison.persisted.length&&!comparison.unverified.length;
      if(!pass&&!comparison.persisted.includes(code))continue;
      let entry=profile.patterns.find(p=>p.scope===scope&&p.code===code);
      if(!entry){
        entry={scope,code,passed:0,failed:0,enabled:true};profile.patterns.push(entry);
      }
      const counter=pass?'passed':'failed';
      if(entry.enabled&&entry[counter]<1000000000)entry[counter]++;
    }
  }
  function select(profile,scope,previous,mode='enhance'){
    const data=validate(profile);
    const disabled=code=>data.patterns.some(p=>p.scope===scope&&p.code===code&&!p.enabled);
    if(!data.enabled)return {scope,principles:[],lessons:[],patterns:[],retry:[]};
    // The low-key fill recipe assumes the existing key remains in place.
    const principles=mode==='enhance'&&data.builtin&&['portrait','general'].includes(scope)?[portrait]:[];
    const lessons=data.lessons.filter(l=>l.enabled&&(l.scope===scope||l.scope==='general'))
      .sort((a,b)=>Number(a.scope==='general')-Number(b.scope==='general')).slice(0,6)
      .map(l=>({scope:l.scope,problem:l.problem,action:l.action}));
    const patterns=data.patterns.filter(p=>p.scope===scope&&activePattern(p))
      .map(p=>({code:p.code,problem:guides[p.code][0],action:guides[p.code][1]}));
    const retry=(previous?.flags||[]).filter(code=>!disabled(code)).map(code=>({
      code,problem:guides[code][0],observed:previous.tests[code],action:guides[code][1]
    }));
    return {scope,principles,lessons,patterns:patterns.filter(p=>!retry.some(r=>p.code===r.code)),retry};
  }
  function parameters(plan){
    const visible=plan.layers.filter(l=>l.visible!==false&&l.opacity>0);
    const flow=[],feather=[],localFeather=[],blends={},methods={};
    let strokes=0,erasers=0,gradients=0,local=0,colors=0;
    for(const l of visible){
      const method=l.adjustment?.kind||(l.finish?.curve?.length?'curves':'solid');
      methods[method]=(methods[method]||0)+1;
      blends[l.blend]=(blends[l.blend]||0)+1;
      if(l.colorRange)colors++;
      for(const part of [l,...(l.patches||[])])for(const r of part.regions){
        const controls=r.shape==='brush'?r.points:[r];
        if(!controls.some(p=>p.flow>0))continue;
        if(r.op==='erase'){erasers++;continue;}
        strokes++;
        if(part!==l)local++;
        if(r.shape==='gradient')gradients++;
        const soft=part===l?feather:localFeather;
        for(const p of controls){
          if(p.flow<=0)continue;
          flow.push(p.flow);
          for(const width of [p.feather,p.featherLeft])if(Number.isFinite(width))soft.push(width);
        }
      }
    }
    const range=a=>a.length?[Math.min(...a),Math.max(...a)].map(n=>Math.round(n*100)/100):[];
    return {layers:visible.length,blends,methods,strokes,erasers,gradients,local,colors,
      flow:range(flow),feather:range(feather),localFeather:range(localFeather)};
  }
  return {format,empty,validate,portrait,scopes,subjectFor,scopeFor,guides,relightChecks,lampWarning,inspect,evaluate,collector,compare,update,select,activePattern,parameters};
});
