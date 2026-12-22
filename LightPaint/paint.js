// Shared by the preview, the model adapter and Photoshop MCP. No code from a plan is executed.
(function(root,create){
  const api=create();
  if(typeof module==='object' && module.exports)module.exports=api;
  else root.OysterPaint=api;
})(globalThis,function(){
  'use strict';
  const model='gpt-6.3-astra';
  const sceneInstruction='按 3D 布光场景逐盏绘制，遵守照片的空间、遮挡和原有材质。逐层标出对应的启用光源编号，保留接触影和主体细节。';
  const photoshopName=l=>l.source?'光源'+l.source+' · '+l.name:l.name;
  const limits=Object.freeze({layers:12,regions:280,points:4608,perLayer:120,stroke:256});
  function remaining(plan){
    let regions=limits.regions,points=limits.points;
    for(const l of plan.layers)for(const r of l.regions){regions--;points-=r.points.length;}
    return {regions,points};
  }
  function hasCoverage(mask,selection=null){
    for(let i=0;i<mask.length;i++)if(mask[i]&&(!selection||selection[i]))return true;
    return false;
  }
  const blends={screen:'滤色',multiply:'正片叠底',softlight:'柔光',linearDodge:'线性减淡',normal:'正常'};
  const tones={all:'全部明度',lights:'亮部',mids:'中间调',shadows:'暗部'};
  const clamp=(x,lo=0,hi=1)=>x<lo?lo:x>hi?hi:x;
  const ramp=x=>x<=0?0:x>=1?1:x*x*(3-2*x);
  const dict=(properties,required=Object.keys(properties))=>({type:'object',properties,required,additionalProperties:false});
  const text={type:'string'}, num={type:'number'}, one=values=>({...text,enum:values});
  const array=items=>({type:'array',items});
  const pointSchema=dict({x:num,y:num});
  const regionSchema=dict({shape:one(['ellipse','polygon','stroke']),op:one(['paint','erase']),
    points:array(pointSchema),radius:num,feather:num,flow:num});
  const layerFields={name:text,source:{type:'integer'},purpose:text,color:text,blend:one(Object.keys(blends)),
    opacity:num,tones:one(Object.keys(tones)),regions:array(regionSchema)};
  const roles={lit:'目标受光面',shade:'背光面',protected:'遮挡保护区',cheek:'受光颊',cheek2:'另一侧面颊',
    neck:'颈侧',eye:'眼部',lip:'唇部',highlight:'原有高光',texture:'纹理',neutral:'需保色区域',background:'背景',
    contact:'接触处的物体表面',nearBounce:'近处反射面',farBounce:'同材质较远处'};
  const probes=array(dict({role:one(Object.keys(roles)),x:num,y:num,radius:num}));
  const schema=dict({summary:text,layers:array(dict(layerFields)),probes});
  const editableSchema=dict({summary:text,layers:array(dict({...layerFields,visible:{type:'boolean'}},Object.keys(layerFields))),probes},['summary','layers']);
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
      const regions=l.regions.map(r=>{
        check(r&&['paint','erase'].includes(r.op)&&['ellipse','polygon','stroke'].includes(r.shape),title+' 绘制区域类型无效');
        const n=r.points?.length;
        check(Array.isArray(r.points)&&n<=(r.shape==='stroke'?limits.stroke:80)&&
          (r.shape==='ellipse'?n===2:n>=(r.shape==='polygon'?3:1)),title+' 的区域点数无效');
        count+=n;total++;check(count<=limits.points&&total<=limits.regions,'方案过于复杂，请减少笔画');
        const points=r.points.map(p=>({x:range(p?.x,-1000,2000,'X'),y:range(p?.y,-1000,2000,'Y')}));
        return {shape:r.shape,op:r.op,points,radius:range(r.radius,0,1500,'半径'),feather:range(r.feather,0,1500,'羽化'),flow:range(r.flow,0,100,'流量')};
      });
      return {name:clean(l.name,45),source:l.source,purpose:clean(l.purpose,240),
        color:l.color.toUpperCase(),blend:l.blend,opacity:range(l.opacity,0,100,'不透明度'),tones:l.tones,regions,visible:l.visible!==false};
    });
    const result={summary:clean(input.summary,700),layers};
    if(Array.isArray(input.probes))result.probes=validProbes(input.probes);
    return result;
  }
  // Signed-distance primitives in image space. Normalize each coordinate separately;
  // brush radius and feather use the short side so a dab is round on any canvas.
  function region(mask,w,h,r){
    const unit=Math.min(w,h)/1000;
    const pts=r.points.map(p=>[p.x*w/1000,p.y*h/1000]);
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
  function mask(layer,img,clip=null){
    const {width:w,height:h,data}=img,raw=new Float32Array(w*h);
    for(const r of layer.regions)if(r.flow>0)region(raw,w,h,r);
    const out=new Uint8Array(w*h);
    for(let i=0;i<out.length;i++){
      if(raw[i]<=0)continue;
      const p=i*4,L=(data[p]*.2126+data[p+1]*.7152+data[p+2]*.0722)/255;
      let a=raw[i]*data[p+3]/255;
      if(layer.tones==='lights')a*=ramp((L-.16)/.59);
      if(layer.tones==='shadows')a*=1-ramp((L-.15)/.64);
      if(layer.tones==='mids')a*=ramp((L-.025)/.34)*(1-ramp((L-.65)/.33));
      if(clip)a*=clip[i]/255;
      out[i]=Math.round(255*clamp(a));
    }
    return out;
  }
  function blend(b,c,mode){
    if(mode==='multiply')return b*c;
    if(mode==='screen')return 1-(1-b)*(1-c);
    if(mode==='linearDodge')return Math.min(1,b+c);
    if(mode==='softlight')return c<.5?b-(1-2*c)*b*(1-b):b+(2*c-1)*((b<=.25?((16*b-12)*b+4)*b:Math.sqrt(b))-b);
    return c;
  }
  function composite(img,layers,masks,gain=100,clip=null){
    const out=new Uint8ClampedArray(img.data);
    for(let z=0;z<layers.length;z++){
      const l=layers[z],m=masks[z];
      if(l.visible===false||l.opacity===0)continue;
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
      for(let k=i;k<i+3;k++)out[k]=img.data[k]+(out[k]-img.data[k])*a;
    }
    return out;
  }
  return {model,blends,tones,clamp,schema,editableSchema,roles,validProbes,validate,region,mask,composite,remaining,limits,hasCoverage,sceneInstruction,photoshopName};
});
