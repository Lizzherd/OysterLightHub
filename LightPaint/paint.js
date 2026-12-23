// Shared by the preview, the model adapter and Photoshop MCP. No code from a plan is executed.
(function(root,create){
  const api=create(typeof module==='object'&&module.exports?require('./precision'):root.OysterPrecision,
    typeof module==='object'&&module.exports?require('./adjustments'):root.OysterAdjustments);
  if(typeof module==='object' && module.exports)module.exports=api;
  else root.OysterPaint=api;
})(globalThis,function(F,A){
  'use strict';
  const model='gpt-6.3-astra';
  const sceneInstruction='使用 3D 布光指定的方向、光色和光质。根据受光面与遮挡自主分配笔触、反射和投影，保留主体细节。';
  const modeNames=Object.freeze({enhance:'增强原光',create:'主动造光'});
  function paintMode(value='enhance'){
    if(typeof value!=='string'||!Object.hasOwn(modeNames,value))throw Error('绘光模式需要 enhance 或 create。');
    return value;
  }
  function defaultRequest(mode,scene){
    if(paintMode(mode)==='create')return scene?.lights?.some(l=>l.active!==false&&l.intensity!==0)?
      '以有效的 3D 布光为设计依据，结合光影经验重新组织画面光感。':
      '观察照片的主体与空间，结合光影经验自主设计更适合这张照片的光线。';
    return scene?sceneInstruction:'';
  }
  const photoshopName=l=>{
    const ids=[l.source,...(l.supports||[])].filter(Boolean);
    return ids.length?'光源'+ids.join('+')+' · '+l.name:l.name;
  };
  const limits=Object.freeze({layers:12,regions:280,points:4608,perLayer:120,stroke:256});
  function remaining(plan){
    let regions=limits.regions,points=limits.points;
    for(const l of plan.layers)for(const part of [l,...(l.patches||[])])for(const r of part.regions){
      regions--;points-=r.points.length;
    }
    return {regions,points};
  }
  function strokeCount(layer){
    return layer.regions.length+(layer.patches||[]).reduce((n,p)=>n+p.regions.length,0);
  }
  function appendStroke(layer,line){
    if(strokeCount(layer)>=limits.perLayer)throw Error('本层笔画已达上限。');
    // Freeze legacy patches before writing to the main canvas again.
    for(const patch of layer.patches||[])patch.after??=layer.regions.length;
    layer.regions.push(line);
  }
  function hasCoverage(mask,selection=null){
    for(let i=0;i<mask.length;i++)if(mask[i]&&(!selection||selection[i]))return true;
    return false;
  }
  const blends={screen:'滤色',multiply:'正片叠底',softlight:'柔光',linearDodge:'线性减淡',normal:'正常',overlay:'叠加',darken:'变暗',lighten:'变亮',colorDodge:'颜色减淡',hardlight:'强光',color:'颜色',luminosity:'明度'};
  const tones={all:'全部明度',lights:'亮部',mids:'中间调',shadows:'暗部'};
  const clamp=(x,lo=0,hi=1)=>x<lo?lo:x>hi?hi:x;
  const ramp=x=>x<=0?0:x>=1?1:x*x*(3-2*x);
  const dict=(properties,required=Object.keys(properties))=>({type:'object',properties,required,additionalProperties:false});
  const text={type:'string'}, num={type:'number'}, one=values=>({...text,enum:values});
  const array=items=>({type:'array',items});
  const pointSchema=dict({x:num,y:num});
  const regionSchema=dict({shape:one(['ellipse','polygon','stroke']),op:one(['paint','erase']),
    points:array(pointSchema),radius:num,feather:num,flow:num});
  const drawingSchema={anyOf:[regionSchema,F.brushSchema,F.gradientSchema]};
  const layerFields={name:text,source:{type:'integer'},purpose:text,color:text,blend:one(Object.keys(blends)),
    opacity:num,tones:one(Object.keys(tones)),regions:array(drawingSchema),supports:array({type:'integer'}),finish:F.finishSchema,adjustment:A.schema,colorRange:F.colorRangeSchema};
  const roles={lit:'目标受光面',shade:'背光面',protected:'遮挡保护区',cheek:'受光颊',cheek2:'另一侧面颊',
    neck:'颈侧',eye:'眼部',lip:'唇部',highlight:'原有高光',texture:'纹理',neutral:'需保色区域',background:'背景',
    contact:'接触处的物体表面',nearBounce:'近处反射面',farBounce:'同材质较远处'};
  const probes=array(dict({role:one(Object.keys(roles)),x:num,y:num,radius:num}));
  const schema=dict({summary:text,layers:array(dict(layerFields)),probes});
  const zoneKeys=['targets','protect'];
  const zoneList=dict({targets:array({type:'integer'}),protect:array({type:'integer'})});
  const zoneFields={...zoneList.properties,signature:text,fillGaps:{type:'boolean'},
    targetFeather:{type:'integer',minimum:0,maximum:25},protectFeather:{type:'integer',minimum:0,maximum:25}};
  const apolloSchema=dict({summary:text,layers:array(dict({...layerFields,
    areas:dict({...zoneList.properties,protectFeather:zoneFields.protectFeather,targetFeather:zoneFields.targetFeather})})),probes});
  const refineSchema=dict({summary:text,regions:array(drawingSchema)});
  function validArea(area){
    if(!area||typeof area!=='object')throw Error('Apollo 蒙版范围无效。');
    const out={};
    for(const key of zoneKeys){
      if(!Array.isArray(area[key])||area[key].length>64||
        area[key].some(n=>!Number.isInteger(n)||n<1||n>250))throw Error('区域编号无效。');
      out[key]=[...new Set(area[key])];
    }
    if(out.targets.some(n=>out.protect.includes(n)))throw Error('同一区域不能既保护又绘制。');
    if(area.protectFeather!==undefined){
      if(!Number.isInteger(area.protectFeather)||area.protectFeather<0||area.protectFeather>25)throw Error('保护区羽化应为 0 至 25 的整数。');
      if(out.protect.length&&area.protectFeather)out.protectFeather=area.protectFeather;
    }
    if(area.targetFeather!==undefined){
      if(!Number.isInteger(area.targetFeather)||area.targetFeather<0||area.targetFeather>25)throw Error('绘制区羽化应为 0 至 25 的整数。');
      if(out.targets.length&&area.targetFeather)out.targetFeather=area.targetFeather;
    }
    if(area.fillGaps!==undefined&&typeof area.fillGaps!=='boolean')throw Error('补齐空洞选项无效。');
    if(out.targets.length&&area.fillGaps)out.fillGaps=true;
    if(area.signature!==undefined){
      if(typeof area.signature!=='string'||!/^[a-f0-9]{64}$/.test(area.signature))throw Error('Apollo 标注签名无效。');
      out.signature=area.signature;
    }
    return out;
  }
  function bindAreas(plan,map,attach=false){
    for(const layer of plan.layers){
      if(layer.areas===undefined)continue;
      const a=validArea(layer.areas);
      const ids=[...a.targets,...a.protect];
      if(!ids.length){delete layer.areas;continue;}
      if(!map||!(/^[a-f0-9]{64}$/.test(map.signature))||(a.signature!==map.signature&&(!attach||a.signature)))throw Error('这份方案依赖另一张 Apollo 标注。请使用原照片与对应的模型版本重新解析。');
      const nodes=new Set(map.nodes.map(n=>n.id));
      if(ids.some(n=>!nodes.has(n)))throw Error('绘光范围引用了不存在的标注，请重新检查。');
      layer.areas={...a,signature:map.signature};
    }
    return plan;
  }
  // Fill only enclosed, unlabeled part islands. A boundary touching a
  // different owner, part, material, protected pixel or image edge vetoes
  // the whole component. Never edit the Apollo map or its signed archive.
  const gapLimits=short=>({extent:Math.min(128,Math.floor(.045*short)),
    area:Math.min(6000,Math.floor(.0012*short*short))});
  function bridgeGaps(bits,img,no,limits){
    const {apollo:map,width:w,height:h,data:rgb}=img;
    const {extent,area}=limits;
    if(area<1||extent<1||!rgb||rgb.length!==bits.length*4)return;
    const raw=map.data,seen=new Uint8Array(bits.length);
    const queue=new Int32Array(Math.min(area+1,bits.length)),d=[-w-1,-w,1-w,-1,1,w-1,w,w+1];
    const allowed=new Map(map.nodes.filter(n=>n.kind==='part'&&Number.isInteger(n.parent)).map(n=>[n.id,n.parent]));
    if(!allowed.size)return;
    for(let k=w+1;k<bits.length-w-1;k++){
      const ix=k*4,owner=raw[ix],mat=raw[ix+2];
      if(!owner||!mat||raw[ix+1]||bits[k]||seen[k]||no[owner])continue;
      let part=0,bad=false,head=0,length=1,edges=0,err=0;
      let xmin=w,xmax=0,ymin=h,ymax=0;
      queue[0]=k;seen[k]=1;
      while(head<length&&!bad){
        const p=queue[head++],x=p%w,y=Math.floor(p/w),j=p*4;
        xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);
        ymin=Math.min(ymin,y);ymax=Math.max(ymax,y);
        if(!x||!y||x===w-1||y===h-1||rgb[j+3]!==255||
           xmax-xmin>=extent||ymax-ymin>=extent){bad=true;break;}
        for(const step of d){
          const q=p+step,u=q*4,id=raw[u+1];
          if(raw[u]!==owner||raw[u+2]!==mat||no[id]){bad=true;break;}
          if(!id){
            if(seen[q]===1)continue;
            if(seen[q]===2||length>=area){bad=true;break;}
            seen[q]=1;queue[length++]=q;
          }else{
            if(!bits[q]||allowed.get(id)!==owner||(part&&part!==id)||rgb[u+3]!==255){
              bad=true;break;
            }
            part=id;edges++;
            const jump=Math.max(Math.abs(rgb[j]-rgb[u]),Math.abs(rgb[j+1]-rgb[u+1]),Math.abs(rgb[j+2]-rgb[u+2]));
            if(jump>56){bad=true;break;}
            err+=jump;
          }
        }
      }
      const valid=!bad&&edges>0&&err<=edges*14;
      for(let i=0;i<length;i++){
        const p=queue[i];seen[p]=2;
        if(valid)bits[p]=1;
      }
    }
  }
  function areaGate(layer,img,featherWidth,short=Math.min(img.width,img.height)){
    if(!layer.areas)return null;
    const {width:w,height:h,apollo:map}=img;
    bindAreas({layers:[layer]},map);
    if(!layer.areas)return null;
    const {targets,protect}=layer.areas;
    const yes=new Uint8Array(256),no=new Uint8Array(256),bits=new Uint8Array(w*h);
    if(!map.data||map.data.length!==bits.length*4)throw Error('Apollo 标注尺寸不匹配。');
    for(const n of targets)yes[n]=1;
    for(const n of protect)no[n]=1;
    for(let i=0,j=0;i<bits.length;i++,j+=4){
      const obj=map.data[j],part=map.data[j+1];
      bits[i]=(!targets.length||yes[obj]||yes[part])&&!no[obj]&&!no[part]?1:0;
    }
    if(layer.areas.fillGaps)bridgeGaps(bits,img,no,gapLimits(short));
    // Inner antialiasing only. No halo is allowed into an excluded object.
    const gate=bits.slice();
    for(let y=1;y<h-1;y++)for(let i=y*w+1;i<(y+1)*w-1;i++){
      if(bits[i])gate[i]=4+bits[i-1]+bits[i+1]+bits[i-w]+bits[i+w];
    }
    for(let y=0;y<h;y++){
      gate[y*w]=bits[y*w]*8;gate[y*w+w-1]=bits[y*w+w-1]*8;
    }
    for(let x=0;x<w;x++){gate[x]=bits[x]*8;gate[x+w*(h-1)]=bits[x+w*(h-1)]*8;}
    const active=layer.areas;
    let result=gate;
    if(active.protectFeather)
      result=featherProtection(gate,map.data,no,w,h,featherWidth??short*active.protectFeather/1000);
    if(active.targetFeather){
      const inside=featherProtection(gate,map.data,null,w,h,short*active.targetFeather/1000);
      // Take the more conservative fade once at shared boundaries.
      if(result===gate)return inside;
      for(let i=0;i<result.length;i++)result[i]=Math.min(inside[i],result[i]);
    }
    return result;
  }
  // A segmentation can miss a few pixels of a fingertip or a narrow prop.
  // Only feather outwards from explicit protection, never into it or outside a target.
  // Two chamfer passes keep the cost linear for large previews.
  function featherProtection(gate,raw,no,w,h,width){
    const d=new Float32Array(w*h),diag=Math.SQRT2;
    for(let i=0,j=0;i<d.length;i++,j+=4){
      const stop=no?no[raw[j]]||no[raw[j+1]]:!gate[i];
      d[i]=stop?0:width+1;
    }
    for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i++){
      if(!d[i])continue;
      let v=d[i];
      if(x)v=Math.min(v,d[i-1]+1);
      if(y){
        v=Math.min(v,d[i-w]+1);
        if(x)v=Math.min(v,d[i-w-1]+diag);
        if(x<w-1)v=Math.min(v,d[i-w+1]+diag);
      }
      d[i]=v;
    }
    for(let y=h-1,i=d.length-1;y>=0;y--)for(let x=w-1;x>=0;x--,i--){
      if(!d[i])continue;
      let v=d[i];
      if(x<w-1)v=Math.min(v,d[i+1]+1);
      if(y<h-1){
        v=Math.min(v,d[i+w]+1);
        if(x)v=Math.min(v,d[i+w-1]+diag);
        if(x<w-1)v=Math.min(v,d[i+w+1]+diag);
      }
      d[i]=v;
    }
    for(let i=0;i<d.length;i++){
      d[i]=gate[i]*ramp((d[i]-.5)/width);
    }
    return d;
  }
  // The model emits geometry only. The panel attaches the renderer
  // version on creation so users can mix legacy and new strokes.
  const editableBrush=dict({...F.brushSchema.properties,brushVersion:{const:2}},F.brushSchema.required);
  const editableDrawing={anyOf:[regionSchema,editableBrush,F.gradientSchema]};
  const editableSchema=dict({summary:text,layers:array(dict({...layerFields,regions:array(editableDrawing),
    finish:dict(F.finishSchema.properties,F.finishSchema.required.filter(k=>k!=='rangeSource'&&k!=='clipGuard'&&k!=='shadowGuard')),
    areas:dict(zoneFields,[...zoneKeys,'signature']),
    patches:array(dict({box:array(num),regions:array(editableDrawing),after:{type:'integer'}},['box','regions'])),visible:{type:'boolean'}},
    Object.keys(layerFields).filter(k=>!['finish','supports','adjustment','colorRange'].includes(k)))),probes},['summary','layers']);
  // Ignore a misplaced optional reading instead of losing an otherwise valid lighting plan.
  function validProbes(items){
    const seen=new Set(),out=[];
    if(Array.isArray(items))for(const p of items.slice(0,32)){
      if(!p||typeof p.role!=='string'||!Object.hasOwn(roles,p.role)||seen.has(p.role))continue;
      if(![p.x,p.y,p.radius].every(Number.isFinite)||p.x<0||p.x>1000||p.y<0||p.y>1000||p.radius<=0||p.radius>50)continue;
      out.push({role:p.role,x:p.x,y:p.y,radius:p.radius});seen.add(p.role);
    }
    return out;
  }
  const clean=(v,max)=>typeof v==='string'?v.replace(/[\u0000-\u001F\u007F]/g,' ').trim().slice(0,max):'';
  const check=(ok,msg)=>{if(!ok)throw new Error(msg);};
  function range(v,min,max,key){
    check(Number.isFinite(v)&&v>=min&&v<=max,key+' 范围应为 '+min+' 到 '+max);
    return v;
  }
  function validate(input){
    check(input&&Array.isArray(input.layers)&&input.layers.length>=1&&input.layers.length<=limits.layers,'每份方案需要 1 至 12 个绘光图层');
    let count=0,total=0;
    const layers=input.layers.map((l,i)=>{
      const title='第 '+(i+1)+' 层';
      check(l&&clean(l.name,45)&&typeof l.color==='string'&&/^#[0-9a-f]{6}$/i.test(l.color),title+' 的图层名或颜色无效');
      check(Object.hasOwn(blends,l.blend)&&Object.hasOwn(tones,l.tones),title+' 的混合模式或明度范围无效');
      check(Number.isInteger(l.source)&&l.source>=0&&l.source<=8,title+' 引用的光源编号无效');
      check(l.visible===undefined||typeof l.visible==='boolean',title+' 可见性无效');
      check(Array.isArray(l.regions)&&l.regions.length&&l.regions.length<=limits.perLayer,title+' 需要 1 至 120 个绘制区域');
      let layerCount=0;
      function validRegion(r){
        check(r&&['paint','erase'].includes(r.op)&&['ellipse','polygon','stroke','brush','gradient'].includes(r.shape),title+' 绘制区域类型无效');
        const n=r.points?.length;
        check(Array.isArray(r.points)&&n<=(['stroke','brush'].includes(r.shape)?limits.stroke:80)&&
          (r.shape==='ellipse'?n===2:n>=(r.shape==='polygon'?3:1)),title+' 的区域点数无效');
        count+=n;total++;layerCount++;
        check(count<=limits.points&&total<=limits.regions&&layerCount<=limits.perLayer,'方案过于复杂，请减少笔画');
        if(r.shape==='brush')return F.validBrush(r);
        if(r.shape==='gradient')return F.validGradient(r);
        const points=r.points.map(p=>({x:range(p.x,-1000,2000,'X'),y:range(p.y,-1000,2000,'Y')}));
        return {shape:r.shape,op:r.op,points,radius:range(r.radius,0,1500,'半径'),feather:range(r.feather,0,1500,'羽化'),flow:range(r.flow,0,100,'流量')};
      }
      const regions=l.regions.map(validRegion);
      const extra={};
      if(l.finish!==undefined)extra.finish=F.validFinish(l.finish);
      if(l.colorRange!=null)extra.colorRange=F.validColorRange(l.colorRange);
      if(l.adjustment!=null){
        check(!extra.finish?.curve.length,title+' 只能有一种调整类型');
        extra.adjustment=A.valid(l.adjustment);
      }
      if(l.supports!==undefined)extra.supports=F.validSources(l.supports,l.source);
      if(l.patches!==undefined){
        check(Array.isArray(l.patches)&&l.patches.length<=24,'单层最多保留 24 处局部精修。');
        let previous=0;
        extra.patches=l.patches.map(p=>{
          check(p&&Array.isArray(p.regions)&&p.regions.length>0&&p.regions.length<=32,'局部精修需要 1 至 32 个区域。');
          const after=p.after===undefined?regions.length:p.after;
          check(Number.isInteger(after)&&after>=previous&&after<=regions.length,'局部精修与全图笔触顺序不正确。');
          previous=after;
          return {box:F.validBox(p.box),regions:p.regions.map(validRegion),...(p.after===undefined?{}:{after})};
        });
      }
      return {name:clean(l.name,45),source:l.source,...extra,...(l.areas===undefined?{}:{areas:validArea(l.areas)}),purpose:clean(l.purpose,240),
        color:l.color.toUpperCase(),blend:l.blend,opacity:range(l.opacity,0,100,'不透明度'),tones:l.tones,regions,visible:l.visible!==false};
    });
    const result={summary:clean(input.summary,700),layers};
    if(Array.isArray(input.probes))result.probes=validProbes(input.probes);
    return result;
  }
  // Signed-distance primitives in image space. Normalize each coordinate separately;
  // brush radius and feather use the short side so a dab is round on any canvas.
  function region(mask,w,h,r,frame={width:w,height:h,left:0,top:0}){
    if(r.shape==='brush')return F.brush(mask,w,h,r,frame);
    if(r.shape==='gradient')return F.gradient(mask,w,h,r,frame);
    const unit=Math.min(frame.width,frame.height)/1000;
    const pts=r.points.map(p=>[p.x*frame.width/1000-frame.left,p.y*frame.height/1000-frame.top]);
    const radius=Math.max(0.5,r.radius*unit),soft=Math.max(0.65,r.feather*unit);
    const pad=soft+(r.shape==='stroke'?radius:0)+1;
    const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
    let padX=pad,padY=pad;
    if(r.shape==='ellipse'){
      const rx=Math.max(1,Math.abs(xs[1]-xs[0])),ry=Math.max(1,Math.abs(ys[1]-ys[0]));
      padX*=rx/Math.min(rx,ry);padY*=ry/Math.min(rx,ry);
    }
    const left=clamp(Math.floor(Math.min(...xs)-padX),0,w),top=clamp(Math.floor(Math.min(...ys)-padY),0,h);
    const right=clamp(Math.ceil(Math.max(...xs)+padX),0,w),bottom=clamp(Math.ceil(Math.max(...ys)+padY),0,h);
    const flow=r.flow/100,erase=r.op==='erase',poly=r.shape==='polygon';
    function put(i,d){
      const alpha=flow*ramp(0.5+d/(2*soft));
      mask[i]=erase?mask[i]*(1-alpha):mask[i]+(1-mask[i])*alpha;
    }
    if(r.shape==='ellipse'){
      const cx=(xs[0]+xs[1])/2,cy=(ys[0]+ys[1])/2;
      const rx=Math.max(.5,Math.abs(xs[1]-xs[0])/2),ry=Math.max(.5,Math.abs(ys[1]-ys[0])/2);
      const ref=Math.min(rx,ry);
      for(let y=top;y<bottom;y++){
        const ny=((y+.5-cy)/ry)**2;
        for(let x=left;x<right;x++){
          const d=(1-Math.sqrt(((x+.5-cx)/rx)**2+ny))*ref;
          if(d>-soft)put(y*w+x,d);
        }
      }
      return;
    }
    // Draw the maximum falloff of each segment once, including the joints.
    // Restrict each pass to its padded segment box instead of testing every pixel against every point.
    const width=right-left,height=bottom-top;
    if(!width||!height)return;
    const dist=new Float32Array(width*height);dist.fill(Infinity);
    const signs=poly?new Uint8Array(width*height):null;
    for(let j=poly?0:Math.min(1,pts.length-1);j<pts.length;j++){
      const [ax,ay]=pts[j?j-1:poly?pts.length-1:0],[bx,by]=pts[j];
      const dx=bx-ax,dy=by-ay,inv=1/(dx*dx+dy*dy||1);
      const x0=Math.max(left,Math.floor(Math.min(ax,bx)-pad)),x1=Math.min(right,Math.ceil(Math.max(ax,bx)+pad));
      const y0=Math.max(top,Math.floor(Math.min(ay,by)-pad)),y1=Math.min(bottom,Math.ceil(Math.max(ay,by)+pad));
      for(let y=y0;y<y1;y++){
        const yy=y+.5-ay,row=(y-top)*width;
        if(poly&&((ay>y+.5)!==(by>y+.5))){
          const cross=Math.ceil(ax+dx*yy/dy-.5);
          if(cross>left)signs[row+Math.min(right,cross)-left-1]^=1;
        }
        for(let x=x0;x<x1;x++){
          const xx=x+.5-ax,t=clamp((xx*dx+yy*dy)*inv);
          const d=(xx-t*dx)**2+(yy-t*dy)**2,i=row+x-left;
          if(d<dist[i])dist[i]=d;
        }
      }
    }
    for(let y=top;y<bottom;y++){
      let inside=0;
      for(let x=right-1;x>=left;x--){
        const i=(y-top)*width+x-left;
        if(poly)inside^=signs[i];
        const d=poly?(inside?1:-1)*Math.sqrt(dist[i]):radius-Math.sqrt(dist[i]);
        if(d>-soft)put(y*w+x,d);
      }
    }
  }
  // Geometry uses document coordinates throughout. A tile merely sets the output viewport.
  function mask(layer,img,clip=null,tile=null){
    const {width:W,height:H,data}=img;
    const {left=0,top=0,width:w=W,height:h=H,depth=8}=tile||{};
    if(![w,h,left,top].every(Number.isSafeInteger)||left<0||top<0||w<1||h<1||left+w>W||top+h>H||
       ![8,16].includes(depth)||data.length!==4*W*H||clip&&clip.length!==W*H)throw Error('绘光窗口与原片不匹配。');
    const raw=new Float32Array(w*h),finish=layer.finish;
    const frame={width:W,height:H,left,top,image:img,tileX:left,tileY:top,edgeAware:finish?.edgeAware||0};
    let offset=0;
    const paintThrough=stop=>{
      for(;offset<stop;offset++){
        const r=layer.regions[offset];
        if(r.shape==='brush'||r.flow>0)region(raw,w,h,r,frame);
      }
    };
    for(const edit of layer.patches||[]){
      paintThrough(edit.after??layer.regions.length);
      const box=F.boxAt(edit.box,W,H);
      const x0=Math.max(0,box.left-left),y0=Math.max(0,box.top-top);
      const x1=Math.min(w,box.left+box.width-left),y1=Math.min(h,box.top+box.height-top);
      if(x1<=x0||y1<=y0)continue;
      const temp=raw.slice();
      const window={...frame,width:box.width,height:box.height,left:left-box.left,top:top-box.top};
      for(const r of edit.regions)region(temp,w,h,r,window);
      const fade=Math.max(1,Math.min(box.width,box.height)*.025);
      for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){
        const xx=x+left-box.left+.5,yy=y+top-box.top+.5,i=y*w+x;
        const a=ramp(Math.min(xx,box.width-xx,yy,box.height-yy)/fade);
        raw[i]+=a*(temp[i]-raw[i]);
      }
    }
    paintThrough(layer.regions.length);
    const out=depth===16?new Uint16Array(w*h):new Uint8Array(w*h),max=depth===16?65535:255;
    const colorGate=layer.colorRange&&F.colorGate(layer.colorRange);
    const regional=tile?.gateRegion;
    if(regional){
      let i=0;while(i<raw.length&&raw[i]<=0)i++;
      if(i===raw.length)return out;
    }
    const gate=regional?regional({left,top,width:w,height:h}):tile?.gate||areaGate(layer,img);
    const gw=regional?w:tile?.gateWidth||W,gh=regional?h:tile?.gateHeight||H;
    if(gate&&gate.length!==gw*gh)throw Error('保护遮罩尺寸不匹配。');
    for(let y=0,i=0;y<h;y++){
      const gy=Math.min(gh-1,Math.floor((y+top+.5)*gh/H));
      for(let x=0;x<w;x++,i++){
        if(raw[i]<=0)continue;
        const index=(top+y)*W+left+x,p=index*4;
        const v=data[p]*.2126+data[p+1]*.7152+data[p+2]*.0722,L=v/255;
        let a=raw[i]*data[p+3]/255;
        if(layer.tones==='lights')a*=ramp((L-.16)/.59);
        if(layer.tones==='shadows')a*=1-ramp((L-.15)/.64);
        if(layer.tones==='mids')a*=ramp((L-.025)/.34)*(1-ramp((L-.65)/.33));
        if(finish)a*=F.toneWeight(v,Math.max(data[p],data[p+1],data[p+2]),finish,
          finish.shadowGuard?Math.min(data[p],data[p+1],data[p+2]):255);
        if(colorGate&&a>0)a*=colorGate(data[p],data[p+1],data[p+2]);
        if(clip)a*=clip[index]/255;
        if(gate){
          const gx=Math.min(gw-1,Math.floor((x+left+.5)*gw/W)),j=regional?i:gy*gw+gx;
          if(!gate[j])continue;
          a*=gate[j]/8;
          if(!regional&&(gw!==W||gh!==H)&&gate[j]<8){
            // Conservative, inside-only interpolation. A protected pixel stays zero.
            const dx=(x+left+.5)*gw/W-gx-.5,dy=(y+top+.5)*gh/H-gy-.5;
            if(gx>0&&dx<0&&!gate[j-1]||gx<gw-1&&dx>0&&!gate[j+1])a*=ramp(1-2*Math.abs(dx));
            if(gy>0&&dy<0&&!gate[j-gw]||gy<gh-1&&dy>0&&!gate[j+gw])a*=ramp(1-2*Math.abs(dy));
          }
        }
        out[i]=Math.round(max*clamp(a));
      }
    }
    return out;
  }
  // Explain attenuation at a single preview probe using the same mask renderer.
  // Redraw only the probe window. A dynamic range needs the pre-layer composite.
  function traceMask(image,layers,masks,index,point,gain=100,clip=null,cachedGate=undefined){
    const l=layers[index],{width:W,height:H}=image;
    const p=validProbes([{...point,role:'lit'}])[0];
    if(!l||!p||!masks[index]||masks[index].length!==W*H||clip&&clip.length!==W*H)
      throw Error('请在当前图层的照片上选择取样位置。');
    const r=Math.max(1,p.radius*Math.min(W,H)/1000),x=p.x*W/1000,y=p.y*H/1000;
    const left=Math.max(0,Math.floor(x-r)),top=Math.max(0,Math.floor(y-r));
    const width=Math.min(W,Math.ceil(x+r))-left,height=Math.min(H,Math.ceil(y+r))-top;
    const indices=[],local=[];
    for(let j=0;j<height;j++)for(let i=0;i<width;i++){
      const k=(j+top)*W+left+i;
      if((i+left+.5-x)**2+(j+top+.5-y)**2<=r*r&&image.data[k*4+3]){
        local.push(j*width+i);indices.push(k);
      }
    }
    if(!indices.length)return null;
    const size=indices.length,row={};
    const add=(key,values)=>{row[key]=values.reduce((a,b)=>a+b,0)/(size*255);};
    const loose={...l,tones:'all',colorRange:undefined,areas:undefined,
      finish:{...F.defaultFinish(),edgeAware:l.finish?.edgeAware||0}};
    const tile={width,height,left,top};
    const geometry=mask(loose,image,null,tile);
    const masksAt=(m,idx)=>Uint8Array.from(idx,i=>m[i]);
    add('stroke',masksAt(geometry,local));
    const gated=cachedGate!==undefined?cachedGate:l.areas?areaGate({...l},image):null;
    if(gated){
      tile.gate=gated;
      tile.gateWidth=W;tile.gateHeight=H;
      add('area',masksAt(mask(loose,image,null,tile),local));
    }
    const m={...l,areas:undefined,colorRange:undefined,finish:{...(l.finish||F.defaultFinish()),protectHighlights:0,clipGuard:false,shadowGuard:false}};
    if(l.tones!=='all'||m.finish.rangeSource!=='underlying'&&m.finish.range.some((v,i)=>v!==(i<2?0:255)))
      add('tone',masksAt(mask(m,image,null,tile),local));
    if(l.finish?.protectHighlights)
      add('highlight',masksAt(mask({...m,finish:{...l.finish,clipGuard:false,shadowGuard:false}},image,null,tile),local));
    if(l.finish?.clipGuard)
      add('clipGuard',masksAt(mask({...m,finish:{...l.finish,shadowGuard:false}},image,null,tile),local));
    if(l.finish?.shadowGuard)
      add('shadowGuard',masksAt(mask({...m,finish:l.finish},image,null,tile),local));
    let raw=masksAt(masks[index],indices);
    if(l.colorRange)add('color',raw);
    if(F.underlyingRange(l.finish)){
      const data=new Uint8ClampedArray(size*4);
      indices.forEach((k,i)=>data.set(image.data.subarray(k*4,k*4+4),i*4));
      const below=composite({width:size,height:1,data,depth:image.depth,profile:image.profile},layers.slice(0,index),
          masks.slice(0,index).map(a=>a?masksAt(a,indices):null),100,null,true);
      raw=F.blendMask(below,raw,l.finish,image.depth);
      add('dynamic',raw);
    }
    const v=Float32Array.from(raw);
    if(clip){
      v.forEach((a,i)=>{v[i]*=clip[indices[i]]/255;});
      add('selection',v);
    }
    v.forEach((a,i)=>{v[i]*=l.visible===false?0:l.opacity*.01;});
    add('opacity',v);
    if(gain!==100)add('gain',Float32Array.from(v,a=>a*gain*.01));
    const steps=Object.entries(row).map(([key,value])=>({key,value:Math.round(1000*value)/10}));
    return {samples:size,steps,total:steps.at(-1).value};
  }
  function blend(b,c,mode){
    if(mode==='darken')return Math.min(b,c);
    if(mode==='lighten')return Math.max(b,c);
    if(mode==='overlay')return b<.5?2*b*c:1-2*(1-b)*(1-c);
    if(mode==='hardlight')return c<.5?2*b*c:1-2*(1-b)*(1-c);
    if(mode==='colorDodge')return b===0?0:c===1?1:Math.min(1,b/(1-c));
    if(mode==='multiply')return b*c;
    if(mode==='screen')return 1-(1-b)*(1-c);
    if(mode==='linearDodge')return Math.min(1,b+c);
    if(mode==='softlight')return c<.5?b-(1-2*c)*b*(1-b):b+(2*c-1)*((b<=.25?((16*b-12)*b+4)*b:Math.sqrt(b))-b);
    return c;
  }
  // The input snapshot, masks, and display stay in sRGB. For a tagged Adobe
  // RGB document, estimate the stack in its document channels. Use D65
  // matrices from CSS Color 4 and the 563/256 transfer exponent. This cannot
  // recover colors which were already outside the original sRGB snapshot.
  let a98Tables;
  function profileTables(){
    if(a98Tables)return a98Tables;
    const srgb=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4;
    const display=x=>255*(x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055);
    function make(decode,encode,red,blue){
      const t=Float64Array.from({length:256},(_,i)=>decode(i/255));
      const G=new Uint8ClampedArray(256),R=new Uint8ClampedArray(65536),B=new Uint8ClampedArray(65536);
      for(let g=0;g<256;g++){
        G[g]=encode(t[g]);
        for(let c=0;c<256;c++){
          const d=t[c]-t[g],p=g*256+c;
          R[p]=encode(t[g]+red*d);
          B[p]=encode(t[g]+blue*d);
        }
      }
      return {R,G,B};
    }
    a98Tables={input:make(srgb,x=>255*clamp(x)**(256/563),.715125607,.958838052),
      output:make(x=>x**(563/256),display,1.39835574,1.04292899)};
    return a98Tables;
  }
  function toWorking(data){
    const {R,G,B}=profileTables().input;
    const result=new Uint8ClampedArray(data.length);
    for(let i=0;i<data.length;i+=4){
      const g=data[i+1],k=g<<8;
      result[i]=R[k+data[i]];result[i+1]=G[g];
      result[i+2]=B[k+data[i+2]];result[i+3]=data[i+3];
    }
    return result;
  }
  function toDisplay(out,start,src){
    const {R,G,B}=profileTables().output;
    for(let i=0;i<out.length;i+=4){
      const g=out[i+1],k=g<<8,old=start[i+1],p=old<<8;
      // Anchor the preview to unmodified source pixels, even at very dark
      // saturated colors with a large round-trip quantization step.
      const r=R[k+out[i]],b=B[k+out[i+2]];
      out[i]=r===0&&R[p+start[i]]!==0?0:src[i]+r-R[p+start[i]];
      out[i+1]=src[i+1]+G[g]-G[old];
      out[i+2]=b===0&&B[p+start[i+2]]!==0?0:src[i+2]+b-B[p+start[i+2]];
    }
  }
  function composite(img,layers,masks,gain=100,clip=null,working=false){
    const wide=img.profile==='a98';
    const start=wide?toWorking(img.data):img.data;
    const out=new Uint8ClampedArray(start);
    for(let z=0;z<layers.length;z++){
      const l=layers[z];
      if(l.visible===false||l.opacity===0)continue;
      const m=F.blendMask(out,masks[z],l.finish,img.depth);
      if(l.finish?.curve?.length){F.applyCurve(out,m,l);continue;}
      if(l.adjustment||l.blend==='color'||l.blend==='luminosity'){
        A.composite(out,m,l,blend,wide);continue;
      }
      const rgb=l.color.slice(1).match(/../g).map(x=>parseInt(x,16)/255);
      const tables=rgb.map(c=>Float32Array.from({length:256},(_,v)=>255*blend(v/255,c,l.blend)-v));
      for(let i=0;i<m.length;i++){
        const a=m[i]/255*l.opacity/100;
        if(a<=0)continue;
        for(let c=0;c<3;c++){const p=i*4+c;out[p]+=tables[c][out[p]]*a;}
      }
    }
    if(gain!==100||clip)for(let i=0;i<out.length;i+=4){
      const a=gain/100*(clip?clip[i/4]/255:1);
      for(let k=i;k<i+3;k++)out[k]=start[k]+(out[k]-start[k])*a;
    }
    if(wide&&!working)toDisplay(out,start,img.data);
    return out;
  }
  return {model,blends,tones,clamp,schema,apolloSchema,refineSchema,precision:F,adjustments:A,areaGate,gapLimits,bindAreas,editableSchema,roles,validProbes,validate,region,mask,traceMask,composite,remaining,limits,strokeCount,appendStroke,hasCoverage,sceneInstruction,modeNames,paintMode,defaultRequest,photoshopName};
});
