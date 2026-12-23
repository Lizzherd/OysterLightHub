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
    nearwhite:['接近纯白的面积增加','先看白纱、浅发与灯罩的纹理。把已有亮部从增亮蒙版柔和扣回，保留有方向的小面积反光。'],
    detail:['局部纹理反差下降','优先用柔光保留局部反差，避免大面积高流量覆盖材质。'],
    tint:['保护色偏移','分离染色光与亮度层，减弱保护区内的有色漫反射，避免全局串色。'],
    emptyMask:['生成了空蒙版','每层先画出受光面，再在这一层扣除遮挡。不要将擦除笔触单独放在新图层。'],
    contactEdge:['接触边缘出现较强暗带','放大核对接触点附近的指尖、鞋面或物体轮廓。如果阴影越界，保护主体并提高「保护区羽化」，或用低流量橡皮擦修正。保留合理的贴地投影。'],
    contact:['接触影可能压到主体','核查手指、鞋面或产品底边。接触影只留在承接面的缝隙，已有深影时减小流量，擦回物体表面。'],
    bounce:['局部反光的远处增亮更强','检查近处和远处是否确为同材质、同朝向且无遮挡。核实后再按距离、遮挡和面朝向调整范围，保留原有纹理和镜面高光。'],
    still:['几乎看不到变化','先核对蒙版与选区交集、灯位和目标，确认有效覆盖后再调整强度。']
  };
  function scopeFor(choice,message,scene,probes=[]){
    if(Object.hasOwn(scopes,choice))return choice;
    const s=(message||'')+' '+(scene?.lights||[]).filter(l=>l.active!==false).map(l=>l.name).join(' ');
    if(/人像|肖像|人物|模特|写真|面部|五官|皮肤|肤色|脸|颊|刘海|颈部|眼神|\bcosplay\b|cos正片|\b(?:portrait|skin|face)\b/i.test(s))return 'portrait';
    if(/商品|静物|产品|瓶身|包装|珠宝|金属件|product|still life/i.test(s))return 'product';
    if(probes.some(p=>['cheek','cheek2','neck','eye','lip'].includes(p.role)))return 'portrait';
    if(/风景|街景|建筑|景观|树林|天空|室内|landscape|interior|architecture/i.test(s))return 'scene';
    return 'general';
  }
  const round=n=>Math.round(n*10)/10;
  const luma=(a,i)=>a[i]*.2126+a[i+1]*.7152+a[i+2]*.0722;
  function sample(img,out,p){
    const {width:w,height:h,data}=img,cx=p.x*w/1000,cy=p.y*h/1000,r=Math.max(1,p.radius*Math.min(w,h)/1000);
    let a=0,b=0,u=0,v=0,rg=0,bg=0,n=0;
    for(let y=Math.max(0,Math.floor(cy-r));y<Math.min(h,cy+r);y++)
      for(let x=Math.max(0,Math.floor(cx-r));x<Math.min(w,cx+r);x++){
        const i=(y*w+x)*4;
        if(!data[i+3]||(y+.5-cy)**2+(x+.5-cx)**2>r*r)continue;
        const l=luma(data,i),m=luma(out,i);
        n++;a+=l;b+=m;u+=l*l;v+=m*m;
        rg+=out[i]-out[i+1]-data[i]+data[i+1];
        bg+=out[i+2]-out[i+1]-data[i+2]+data[i+1];
      }
    if(!n)return null;
    const sd=(sum,q)=>round(Math.sqrt(Math.max(0,q/n-(sum/n)**2)));
    return {role:p.role,n,before:round(a/n),after:round(b/n),delta:round((b-a)/n),
      sdBefore:sd(a,u),sdAfter:sd(b,v),cast:round(Math.max(Math.abs(rg),Math.abs(bg))/n)};
  }
  // A single well-preserved contact probe can miss an adjacent finger.
  // Measure the 90th percentile of darkening just outside the same object.
  // This is a review hint; a real cast shadow can legitimately be dark.
  function contactEdge(img,out,p){
    const {width:w,height:h,apollo,data}=img;
    if(!apollo||!p||apollo.data?.length!==w*h*4)return;
    const ox=Math.min(w-1,Math.floor(p.x*w/1000)),oy=Math.min(h-1,Math.floor(p.y*h/1000));
    const raw=apollo.data,id=raw[4*(oy*w+ox)];
    if(!id)return;
    const unit=Math.min(w,h)/1000,r=Math.max(5,Math.ceil(Math.max(14,3*p.radius)*unit));
    const drops=[];
    for(let y=Math.max(1,oy-r);y<=Math.min(h-2,oy+r);y++){
      for(let x=Math.max(1,ox-r);x<=Math.min(w-2,ox+r);x++){
        if((x-ox)**2+(y-oy)**2>r*r)continue;
        const j=4*(y*w+x);
        if(!data[j+3]||raw[j]===id)continue;
        if(raw[j-4]!==id&&raw[j+4]!==id&&raw[j-w*4]!==id&&raw[j+w*4]!==id)continue;
        drops.push(luma(data,j)-luma(out,j));
      }
    }
    if(drops.length<5)return;
    drops.sort((a,b)=>a-b);
    return round(drops[Math.floor((drops.length-1)*.9)]);
  }
  function evaluate(img,out,points){
    const probes=P.validProbes(points),values=probes.map(p=>sample(img,out,p)).filter(Boolean);
    const d=Object.fromEntries(values.map(s=>[s.role,s]));
    let count=0,changed=0,clipped=0,near=0,brighter=0,darker=0;
    for(let i=0;i<img.data.length;i+=4){
      const a=img.data;if(!a[i+3])continue;
      count++;
      if(a[i]===out[i]&&a[i+1]===out[i+1]&&a[i+2]===out[i+2])continue;
      const z=luma(out,i)-luma(a,i);
      if(Math.abs(z)>=2){changed++;if(z>0)brighter++;else darker++;}
      if(Math.max(a[i],a[i+1],a[i+2])<255&&Math.max(out[i],out[i+1],out[i+2])===255)clipped++;
      if(Math.min(a[i],a[i+1],a[i+2])<250&&Math.min(out[i],out[i+1],out[i+2])>=250)near++;
    }
    const pct=z=>Math.round(100000*z/Math.max(1,count))/1000;
    const tests={clip:pct(clipped),nearwhite:pct(near),still:pct(changed)};
    const cheeks=[d.cheek,d.cheek2].filter(Boolean);
    if(cheeks.length){
      tests.skin=round(cheeks.reduce((z,s)=>z+s.delta,0)/cheeks.length);
      if(d.neck)tests.face=round(tests.skin-d.neck.delta);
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
      const drop=contactEdge(img,out,probes.find(p=>p.role==='contact'));
      if(drop!==undefined)tests.contactEdge=drop;
    }
    if(d.nearBounce&&d.farBounce)tests.bounce=round(d.farBounce.delta-d.nearBounce.delta);
    const limits={clip:.05,nearwhite:.01,face:16,skin:28,eye:12,lip:16,spill:6,contrast:6,white:3,detail:24,tint:10,contact:12,contactEdge:20,bounce:8};
    const flags=Object.keys(tests).filter(k=>k==='still'?tests[k]<.005:tests[k]>limits[k]&&(k!=='nearwhite'||near>=4));
    return {values,tests,flags,brighter:pct(brighter),darker:pct(darker),newClips:clipped,newNearWhites:near};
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
  function select(profile,scope,previous){
    const data=validate(profile);
    const disabled=code=>data.patterns.some(p=>p.scope===scope&&p.code===code&&!p.enabled);
    if(!data.enabled)return {scope,principles:[],lessons:[],patterns:[],retry:[]};
    const principles=data.builtin&&['portrait','general'].includes(scope)?[portrait]:[];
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
  return {format,empty,validate,portrait,scopes,scopeFor,guides,inspect,evaluate,compare,update,select,activePattern,parameters};
});
