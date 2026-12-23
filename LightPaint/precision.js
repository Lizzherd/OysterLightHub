// Fine brush and tone controls shared by the canvas and the Photoshop renderer.
// All brush coordinates are in a drawing frame, independent of render tile size.
(function(root, make){
  const value=make();
  if(typeof module==='object'&&module.exports)module.exports=value;
  else root.OysterPrecision=value;
})(globalThis,function(){
  'use strict';
  const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(x,b));
  const smooth=x=>x<=0?0:x>=1?1:x*x*(3-2*x);
  const mix=(a,b,t)=>a+(b-a)*t;
  const bounded=(v,a,b,label)=>{
    if(!Number.isFinite(v)||v<a||v>b)throw Error(label+' 超出范围 '+a+'–'+b);
    return v;
  };
  const coord=x=>bounded(x,-1000,2000,'笔触坐标');
  const num={type:'number'},string={type:'string'},integer={type:'integer'};
  const dict=properties=>({type:'object',additionalProperties:false,properties,required:Object.keys(properties)});
  const array=items=>({type:'array',items});
  const gradientStyles={linear:'线性',radial:'径向',reflected:'对称',diamond:'菱形'};
  const gradientSchema=dict({shape:{...string,enum:['gradient']},op:{...string,enum:['paint','erase']},
    style:{...string,enum:Object.keys(gradientStyles)},points:array(dict({x:num,y:num})),
    flow:num,midpoint:num,smoothness:num});
  function validGradient(g){
    if(g?.shape!=='gradient'||!Object.hasOwn(gradientStyles,g.style)||!['paint','erase'].includes(g.op)||
       !Array.isArray(g.points)||g.points.length!==2)throw Error('渐变需要类型、操作和两个端点。');
    const [a,b]=g.points.map(p=>({x:coord(p?.x),y:coord(p?.y)}));
    if(Math.hypot(a.x-b.x,a.y-b.y)<.001)throw Error('渐变的两个端点太近，请拉开距离。');
    return {shape:'gradient',op:g.op,style:g.style,points:[a,b],flow:bounded(g.flow,0,100,'流量'),
      midpoint:bounded(g.midpoint,1,99,'渐变中点'),smoothness:bounded(g.smoothness,0,100,'渐变平滑度')};
  }
  function gradient(mask,w,h,r,frame){
    const [a,b]=r.points;
    // Pixel-space vectors preserve a round hotspot on non-square canvases.
    const x0=a.x*frame.width/1000,y0=a.y*frame.height/1000;
    const dx=(b.x-a.x)*frame.width/1000,dy=(b.y-a.y)*frame.height/1000;
    const length2=dx*dx+dy*dy;
    if(!length2||!r.flow)return;
    const inv=1/length2,q=r.midpoint/(100-r.midpoint),ease=r.smoothness/100;
    const erase=r.op==='erase',flow=r.flow/100;
    for(let y=0,k=0;y<h;y++){
      const v=frame.top+y+.5-y0;
      for(let x=0;x<w;x++,k++){
        const u=frame.left+x+.5-x0,along=(u*dx+v*dy)*inv;
        let t=along;
        if(r.style==='radial')t=Math.sqrt((u*u+v*v)*inv);
        else if(r.style==='reflected')t=Math.abs(along);
        else if(r.style==='diamond')t=Math.abs(along)+Math.abs((u*dy-v*dx)*inv);
        if(t>=1)continue;
        if(t<=0)t=0;
        else t=t/(t+(1-t)*q);
        const alpha=flow*(1-mix(t,smooth(t),ease));
        mask[k]=erase?mask[k]*(1-alpha):mask[k]+(1-mask[k])*alpha;
      }
    }
  }

  // Static selection sampled on the original image. A protected tone can
  // only reduce coverage, never add pixels outside the selected object.
  const colorRangeSchema={anyOf:[{type:'null'},dict({mode:{...string,enum:['include','protect']},
    colors:array(string),tolerance:num,feather:num,lightness:num})]};
  function validColorRange(v){
    if(!v||!['include','protect'].includes(v.mode)||!Array.isArray(v.colors)||
       v.colors.length<1||v.colors.length>6)throw Error('颜色范围需要 1 至 6 个取样色。');
    const colors=Array.from(v.colors,c=>{
      if(typeof c!=='string'||!/^#[\dA-Fa-f]{6}$/.test(c))throw Error('取样色应为 #RRGGBB。');
      return c.toUpperCase();
    });
    return {mode:v.mode,colors,tolerance:bounded(v.tolerance,0,60,'颜色容差'),
      feather:bounded(v.feather,.1,60,'颜色过渡'),lightness:bounded(v.lightness,0,100,'明度权重')};
  }
  const linear=Float64Array.from({length:256},(_,i)=>{
    const v=i/255;
    return v<=.04045?v/12.92:((v+.055)/1.055)**2.4;
  });
  function oklab(out,r,g,b){
    r=linear[r];g=linear[g];b=linear[b];
    const l=Math.cbrt(.4122214708*r+.5363325363*g+.0514459929*b);
    const m=Math.cbrt(.2119034982*r+.6806995451*g+.1073969566*b);
    const s=Math.cbrt(.0883024619*r+.2817188376*g+.6299787005*b);
    out[0]=100*(.2104542553*l+.793617785*m-.0040720468*s);
    out[1]=100*(1.9779984951*l-2.428592205*m+.4505937099*s);
    out[2]=100*(.0259040371*l+.7827717662*m-.808675766*s);
    return out;
  }
  function colorGate(opt){
    const colors=opt.colors.map(c=>oklab([], ...c.slice(1).match(/../g).map(h=>parseInt(h,16))));
    const weight=opt.lightness/100,vec=[0,0,0],limit=opt.tolerance**2,reach=(opt.tolerance+opt.feather)**2;
    const protect=opt.mode==='protect';
    return (r,g,b)=>{
      oklab(vec,r,g,b);
      let d=reach;
      for(let i=0;i<colors.length;i++){
        const c=colors[i],dl=(vec[0]-c[0])*weight,da=vec[1]-c[1],db=vec[2]-c[2];
        d=Math.min(d,dl*dl+da*da+db*db);
        if(d<=limit)return protect?0:1;
      }
      if(d>=reach)return protect?1:0;
      const omit=smooth((Math.sqrt(d)-opt.tolerance)/opt.feather);
      return protect?omit:1-omit;
    };
  }
  const point=dict({x:num,y:num,radius:num,flow:num,feather:num,featherLeft:num});
  const brushSchema=dict({shape:{...string,enum:['brush']},op:{...string,enum:['paint','erase']},points:array(point)});
  const finishSchema=dict({
    curve:array(integer),luminosity:{type:'boolean'},range:array(integer),
    edgeAware:num,protectHighlights:num,clipGuard:{type:'boolean'},shadowGuard:{type:'boolean'},rangeSource:{...string,enum:['original','underlying']}
  });
  const defaultFinish=()=>({curve:[],luminosity:false,range:[0,0,255,255],edgeAware:0,protectHighlights:0});
  function validFinish(v){
    const vector=(arr,n,a,b,label)=>{
      if(!Array.isArray(arr)||arr.length!==n||!arr.every(Number.isInteger))throw Error(label+' 参数无效');
      return arr.map(x=>bounded(x,a,b,label));
    };
    if(!v||typeof v.luminosity!=='boolean')throw Error('曲线明度选项无效');
    const curve=vector(v.curve,v.curve?.length===0?0:3,-31,31,'曲线');
    const range=vector(v.range,4,0,255,'明度过渡');
    if(range.some((n,i)=>i&&n<range[i-1]))throw Error('明度过渡需要从低到高排列。');
    if(v.shadowGuard!==undefined&&typeof v.shadowGuard!=='boolean')throw Error('暗端通道保护选项无效');
    if(v.clipGuard!==undefined&&typeof v.clipGuard!=='boolean')throw Error('通道保护选项无效');
    if(v.rangeSource!==undefined&&!['original','underlying'].includes(v.rangeSource))throw Error('明度来源无效');
    return {curve,luminosity:curve.length>0&&v.luminosity,range,
      ...(v.shadowGuard?{shadowGuard:true}:{}),
      ...(v.clipGuard?{clipGuard:true}:{}),
      ...(v.rangeSource==='underlying'?{rangeSource:'underlying'}:{}),
      edgeAware:bounded(v.edgeAware,0,100,'沿边强度'),
      protectHighlights:bounded(v.protectHighlights,0,100,'高光保护')};
  }
  // Stamp only newly drawn strokes. Saved strokes without a version replay
  // with the original tip, even when the user adds new strokes to the layer.
  const currentStroke=r=>r?.shape==='brush'?{...r,brushVersion:2}:r;
  function validBrush(r){
    if(!Array.isArray(r.points)||!r.points.length||r.points.length>256||!['paint','erase'].includes(r.op))
      throw Error('精细笔触需要 1 至 256 个控制点。');
    if(r.brushVersion!==undefined&&r.brushVersion!==2)throw Error('不支持的画笔版本。');
    return {shape:'brush',op:r.op,...(r.brushVersion===2?{brushVersion:2}:{}),points:r.points.map(p=>({
      x:coord(p?.x),y:coord(p?.y),radius:bounded(p.radius,0,1500,'半径'),
      flow:bounded(p.flow,0,100,'流量'),feather:bounded(p.feather,0,1500,'右侧羽化'),
      featherLeft:bounded(p.featherLeft,0,1500,'左侧羽化')
    }))};
  }
  function boxAt(box,width,height){
    const [x,y,ex,ey]=box;
    const left=Math.round(width*x/1000),top=Math.round(height*y/1000);
    return {left,top,width:Math.max(1,Math.round(width*ex/1000)-left),
      height:Math.max(1,Math.round(height*ey/1000)-top)};
  }
  function validBox(box){
    if(!Array.isArray(box)||box.length!==4||box.some(c=>!Number.isFinite(c)||c<0||c>1000)||
        box[0]>=box[2]||box[1]>=box[3])throw Error('局部精修窗口无效。');
    return box.slice();
  }
  function validSources(a,main){
    if(!Array.isArray(a)||a.length>8||a.some(i=>!Number.isInteger(i)||i<1||i>8))throw Error('共同光源编号无效。');
    return [...new Set(a)].filter(i=>i!==main);
  }

  // Process a pen stroke once on release, independently of the event rate.
  // Retain both end points, abrupt changes of pressure, and the sharpest turns
  // when the stroke exceeds its serialized point budget.
  const pointFields=['x','y','radius','flow','feather','featherLeft'];
  function simplify(points,limit,width,height){
    if(points.length<=limit)return points.slice();
    if(limit<2)return points.slice(0,Math.max(0,limit));
    const u=width/1000,v=height/1000,s=Math.min(u,v);
    function deviation(i,a,b){
      const p=points[i],l=points[a],r=points[b],dx=(r.x-l.x)*u,dy=(r.y-l.y)*v;
      const nx=(p.x-l.x)*u,ny=(p.y-l.y)*v;
      const t=dx||dy?clamp((nx*dx+ny*dy)/(dx*dx+dy*dy)):(i-a)/(b-a);
      const geom=(nx-dx*t)**2+(ny-dy*t)**2;
      const err=k=>p[k]-mix(l[k],r[k],t);
      return geom+s*s*(err('radius')**2+.2*(err('feather')**2+err('featherLeft')**2))+
        (Math.max(.5,s*p.radius)*err('flow')/100)**2;
    }
    const range=(a,b)=>{
      let m=-1,idx=0;
      for(let i=a+1;i<b;i++){
        const value=deviation(i,a,b);
        if(value>m){idx=i;m=value;}
      }
      return {a,b,m,idx};
    };
    const out=[0,points.length-1],ranges=[range(...out)];
    while(out.length<limit&&ranges.length){
      let at=0;
      for(let i=1;i<ranges.length;i++)if(ranges[i].m>ranges[at].m)at=i;
      const {a,b,m,idx}=ranges.splice(at,1)[0];
      if(m<.0025)break;
      out.push(idx);
      if(idx-a>1)ranges.push(range(a,idx));
      if(b-idx>1)ranges.push(range(idx,b));
    }
    return out.sort((a,b)=>a-b).map(i=>points[i]);
  }
  function smoothStroke(points,width,height,{limit=256,smoothing=.45,taper=false}={}){
    if(!points.length||limit<1)return [];
    const raw=simplify(points,Math.max(limit,Math.min(512,2*limit)),width,height);
    const distance=(a,b)=>Math.hypot((a.x-b.x)*width,(a.y-b.y)*height)/1000;
    const u=Math.min(width,height)/1000;
    const interpolate=(a,b,t)=>Object.fromEntries(pointFields.map(k=>[k,mix(a[k],b[k],t)]));
    const result=[{...raw[0]}];
    for(let i=1;i<raw.length-1;i++){
      const a=raw[i-1],b=raw[i],c=raw[i+1];
      const back=distance(b,a),next=distance(b,c);
      // Round corners in proportion to brush size. Thin hard strokes must
      // not jump off the edge even when individual samples are far apart.
      const radius=Math.min(back*.44,next*.44,Math.max(u*b.radius,1.5)*.65)*clamp(smoothing);
      if(radius<.15){result.push({...b});continue;}
      const start=interpolate(b,a,radius/back),end=interpolate(b,c,radius/next);
      result.push(start);
      const k=Math.min(8,Math.max(2,Math.ceil(Math.sqrt(radius*2))));
      for(let j=1;j<k;j++){
        const t=j/k;
        result.push(interpolate(interpolate(start,b,t),interpolate(b,end,t),t));
      }
      result.push(end);
    }
    if(raw.length>1)result.push({...raw.at(-1)});
    if(taper&&result.length>=2){
      const cumulative=[0];
      for(let i=1;i<result.length;i++)
        cumulative.push(cumulative[i-1]+distance(result[i],result[i-1]));
      const total=cumulative.at(-1),begin=total*.72;
      if(total>.5){
        const at=cumulative.findIndex(t=>t>begin);
        const p=interpolate(result[at-1],result[at],(begin-cumulative[at-1])/(cumulative[at]-cumulative[at-1]));
        result.splice(at,0,p);cumulative.splice(at,0,begin);
        for(let i=at+1;i<result.length;i++){
          const f=1-.92*smooth((cumulative[i]-begin)/(total-begin)),pt=result[i];
          pt.radius*=f;pt.flow*=.3+.7*f;pt.feather*=f;pt.featherLeft*=f;
        }
      }
    }
    return simplify(result,limit,width,height);
  }
  // One path is one controlled pass. Take the maximum at joints so adding more
  // samples cannot make a stationary pen darker. Additional paths build up.
  function brush(mask,w,h,r,frame){
    const {width,height,left=0,top=0,image,edgeAware=0}=frame;
    const unit=Math.min(width,height)/1000;
    const pts=r.points.map(p=>({x:p.x*width/1000-left,y:p.y*height/1000-top,
      r:p.radius*unit,flow:p.flow/100,rt:p.feather*unit,lt:p.featherLeft*unit}));
    let x0=w,x1=0,y0=h,y1=0;
    for(const p of pts){
      const pad=p.r+Math.max(p.lt,p.rt)+2;
      x0=Math.min(x0,p.x-pad);x1=Math.max(x1,p.x+pad);
      y0=Math.min(y0,p.y-pad);y1=Math.max(y1,p.y+pad);
    }
    x0=Math.max(0,Math.floor(x0));y0=Math.max(0,Math.floor(y0));
    x1=Math.min(w,Math.ceil(x1));y1=Math.min(h,Math.ceil(y1));
    if(x1<=x0||y1<=y0)return;
    const sw=x1-x0,ink=new Float32Array(sw*(y1-y0)),v2=r.brushVersion===2;
    const guided=r.op==='paint'&&edgeAware>0&&image?.data,guide=edgeAware/100;
    const ox=frame.tileX||0,oy=frame.tileY||0;
    for(let k=Math.min(1,pts.length-1);k<pts.length;k++){
      const a=pts[k?k-1:0],b=pts[k],dx=b.x-a.x,dy=b.y-a.y;
      if(!a.flow&&!b.flow)continue;
      const len2=dx*dx+dy*dy;
      const softenTip=v2&&len2>0&&(a.lt!==a.rt||b.lt!==b.rt);
      const scale=softenTip?1/Math.sqrt(len2):0;
      const pad=Math.max(a.r,b.r)+Math.max(a.lt,b.lt,a.rt,b.rt)+1;
      const start=Math.max(x0,Math.floor(Math.min(a.x,b.x)-pad));
      const end=Math.min(x1,Math.ceil(Math.max(a.x,b.x)+pad));
      const bottom=Math.min(y1,Math.ceil(Math.max(a.y,b.y)+pad));
      for(let y=Math.max(y0,Math.floor(Math.min(a.y,b.y)-pad));y<bottom;y++){
        const ry=y+.5-a.y,base=(y-y0)*sw-x0;
        for(let x=start;x<end;x++){
          const rx=x+.5-a.x;
          const t=len2?clamp((rx*dx+ry*dy)/len2):0;
          const px=rx-dx*t,py=ry-dy*t;
          const radius=mix(a.r,b.r,t);
          const cross=dx*ry-dy*rx,dist=Math.sqrt(px*px+py*py);
          let falloff=cross<0?mix(a.lt,b.lt,t):mix(a.rt,b.rt,t);
          if(softenTip){
            // Each half of an asymmetric tip used to extend its own softness
            // past the path endpoint. That draws a seam along the extended
            // axis at every joint. Blend by angle on the cap, leaving the
            // two perpendicular edges alone. Also soften the centre when
            // a feather is wider than the brush radius.
            const lt=mix(a.lt,b.lt,t),rt=mix(a.rt,b.rt,t);
            const band=Math.max(.52,Math.max(lt,rt)-radius,
              (t===0||t===1)?dist:0);
            const side=cross*scale/band;
            if(side>-1&&side<1)falloff=mix(lt,rt,smooth(.5+side*.5));
          }
          const soft=Math.max(.52,falloff);
          if(dist>=radius+soft||radius<=0)continue;
          const alpha=mix(a.flow,b.flow,t);
          // Preserve fractional-pixel opacity with an analytic antialiased edge.
          let deposit=alpha*smooth(.5+(radius-dist)/(2*soft))*Math.min(1,2*radius);
          if(guided&&dist>.65){
            // Compare to the nearest point on the stroke axis in the original
            // pixels, including when the axis lies in another tile.
            const sx=Math.floor(a.x+t*dx)+ox,sy=Math.floor(a.y+t*dy)+oy;
            if(sx>=0&&sx<image.width&&sy>=0&&sy<image.height){
              const p=4*((y+oy)*image.width+x+ox),q=4*(sy*image.width+sx),d=image.data;
              const dr=d[p]-d[q],dg=d[p+1]-d[q+1],db=d[p+2]-d[q+2];
              const diff=.27*dr*dr+.56*dg*dg+.17*db*db;
              deposit*=1-guide*smooth((diff-324)/3900);
            }
          }
          if(deposit>ink[base+x])ink[base+x]=deposit;
        }
      }
    }
    for(let y=y0,i=0;y<y1;y++)for(let x=x0;x<x1;x++,i++){
      const k=y*w+x,a=ink[i];
      if(a)mask[k]=r.op==='erase'?mask[k]*(1-a):mask[k]+(1-mask[k])*a;
    }
  }
  function underlyingRange(finish){
    if(finish?.rangeSource!=='underlying')return null;
    const r=finish.range;
    return r[0]||r[1]||r[2]!==255||r[3]!==255?r:null;
  }
  // The bottom-to-top preview reads the stack immediately before this layer.
  // Never bake its moving gate into the original mask or reuse it twice.
  // Approximate Photoshop's gray test with fixed-point channel weights. Keeping
  // fractional precision before rounding matters at hard, unsplit cutoffs.
  const wideGray=Uint16Array.from({length:256},(_,i)=>Math.round(i*32768/255));
  function blendMask(out,mask,finish,depth=8){
    const r=underlyingRange(finish);
    if(!r)return mask;
    // Measurements with a gray ramp and a color grid in Photoshop 26.7.
    // 8-bit split sliders count both end levels. A 16-bit document has a
    // continuous transition to preview precision, even with our 8-bit proxy.
    const step=depth===16?0:1,[a,b,c,d]=step?r:r.map(x=>wideGray[x]),effective=new Float32Array(mask.length);
    for(let i=0;i<mask.length;i++){
      const alpha=mask[i];
      if(!alpha)continue;
      const j=i*4,R=out[j],G=out[j+1],B=out[j+2];
      const gray=step?4915*R+9667*G+1802*B:4915*wideGray[R]+9667*wideGray[G]+1802*wideGray[B];
      const t=(gray+8192)>>14;
      if(t<a||t>d)continue;
      effective[i]=alpha*(t<b?(t-a+step)/(b-a+step):t>c?(d-t+step)/(d-c+step):1);
    }
    return effective;
  }
  function toneWeight(luma,peak,finish,low=255){
    if(!finish)return 1;
    let weight=1;
    if(finish.rangeSource!=='underlying'){
      const [a,b,c,d]=finish.range;
      if(luma<a||luma>d)return 0;
      weight=luma<b?smooth((luma-a)/(b-a)):luma>c?smooth((d-luma)/(d-c)):1;
    }
    if(finish.protectHighlights)weight*=1-finish.protectHighlights*.01*smooth((peak-186)/63);
    // A nearly full single channel can clip in a warm or saturated midtone.
    // Keep this gate independent from both overall luminance and Blend If.
    if(finish.shadowGuard&&low<96)weight*=smooth((low-8)/88);
    if(finish.clipGuard&&peak>242)weight*=1-smooth((peak-242)/11);
    return weight;
  }
  function curvePoints(delta){
    return [[0,0],...[64,128,192].map((x,k)=>[x,x+delta[k]]),[255,255]];
  }
  // Natural cubic spline for the on-screen approximation. PS proof remains authoritative.
  function curveTable(delta){
    const p=curvePoints(delta),d=[0],u=[0];
    for(let i=1;i<4;i++){
      const [x,y]=p[i],dx=x-p[i-1][0],span=p[i+1][0]-p[i-1][0],f=dx/span,m=f*d[i-1]+2;
      d[i]=(f-1)/m;
      const slope=(p[i+1][1]-y)/(p[i+1][0]-x)-(y-p[i-1][1])/dx;
      u[i]=(6*slope/span-f*u[i-1])/m;
    }
    d[4]=0;
    for(let i=3;i>=0;i--)d[i]=d[i]*d[i+1]+u[i];
    const table=new Float32Array(256);
    for(let x=0,i=0;x<=255;x++){
      while(x>p[i+1][0])i++;
      const span=p[i+1][0]-p[i][0],b=(x-p[i][0])/span,a=1-b;
      table[x]=clamp(a*p[i][1]+b*p[i+1][1]+((a*a*a-a)*d[i]+(b*b*b-b)*d[i+1])*span*span/6,0,255);
    }
    return table;
  }
  function applyCurve(out,mask,l){
    const table=curveTable(l.finish.curve);
    const gain=l.opacity/25500;
    for(let i=0;i<mask.length;i++){
      const alpha=mask[i]*gain;
      if(!alpha)continue;
      const j=i*4,r=out[j],g=out[j+1],b=out[j+2];
      if(l.finish.luminosity){
        const base=.3*r+.59*g+.11*b;
        const lum=.3*table[r]+.59*table[g]+.11*table[b];
        let factor=1;
        const lo=Math.min(r,g,b)-base,hi=Math.max(r,g,b)-base;
        if(lum+lo<0)factor=Math.min(factor,-lum/lo);
        if(lum+hi>255)factor=Math.min(factor,(255-lum)/hi);
        out[j]=mix(r,lum+(r-base)*factor,alpha);
        out[j+1]=mix(g,lum+(g-base)*factor,alpha);
        out[j+2]=mix(b,lum+(b-base)*factor,alpha);
      }else for(let c=j;c<j+3;c++)out[c]=mix(out[c],table[out[c]],alpha);
    }
  }
  return {gradient,gradientSchema,validGradient,gradientStyles,colorRangeSchema,validColorRange,colorGate,
    simplify,smoothStroke,currentStroke,brushSchema,finishSchema,defaultFinish,validFinish,validBrush,validBox,boxAt,
    validSources,brush,toneWeight,underlyingRange,blendMask,curvePoints,curveTable,applyCurve};
});
