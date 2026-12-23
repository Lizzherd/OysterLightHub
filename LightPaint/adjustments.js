// Shared adjustment vocabulary. Values are plain data, never PS actions.
// The PSD uses native controls. Fast canvas estimates are deliberately separate
// from proofs rendered by the user's installed version of Photoshop.
(function(root,make){
  const api=make(typeof module==='object'&&module.exports?require('./precision'):root.OysterPrecision);
  if(typeof module==='object'&&module.exports)module.exports=api;else root.OysterAdjustments=api;
})(globalThis,function(F){
  'use strict';
  const clamp=(x,a=0,b=255)=>Math.max(a,Math.min(b,x));
  const mix=(x,y,t)=>x+(y-x)*t;
  const lum=(r,g,b)=>r*.30+g*.59+b*.11;
  const groups={reds:'红色',yellows:'黄色',greens:'绿色',cyans:'青色',blues:'蓝色',magentas:'洋红',whites:'白色',neutrals:'中性色',blacks:'黑色'};
  const solid=(name,value)=>({name,value,type:'color'});
  const scalar=(name,value,min,max,step=1)=>({name,value,min,max,step,type:'number'});
  const triple=(name,v,span)=>({name,value:v,type:'triple',min:-span,max:span});
  const preserve={name:'保留明度',value:true,type:'boolean'};
  const gamma=scalar('伽马',1,.25,3,.01);
  const kinds={
    levels:{name:'色阶',tip:'设置黑白场和中间调。避免剪掉高光与暗部。',fields:{
      black:scalar('输入黑点',0,0,254),white:scalar('输入白点',255,1,255),gamma:{...gamma,value:1.08},
      floor:scalar('输出黑点',0,0,254),ceiling:scalar('输出白点',255,1,255)}},
    exposure:{name:'曝光度',tip:'按 EV 调节受光面，偏移量谨慎用于填充暗部。',fields:{
      stops:scalar('曝光 EV',.18,-3,3,.01),offset:scalar('偏移量',0,-.15,.15,.001),gamma}},
    brightnessContrast:{name:'亮度 / 对比度',tip:'调整局部明暗和反差。使用 Photoshop 的新版算法。',fields:{
      brightness:scalar('亮度',7,-100,100),contrast:scalar('对比度',3,-50,100)}},
    colorBalance:{name:'色彩平衡',tip:'每行从左到右为青–红、洋红–绿、黄–蓝，正数朝右端颜色。',fields:{
      shadows:triple('阴影',[0,0,0],100),midtones:triple('中间调',[4,0,-3],100),highlights:triple('高光',[0,0,0],100),preserveLuminosity:preserve}},
    hueSaturation:{name:'色相 / 饱和度',tip:'小幅控制色偏或过饱和。用蒙版避开嘴唇和妆色。',fields:{
      hue:scalar('色相 °',0,-180,180),saturation:scalar('饱和度',-6,-100,100),lightness:scalar('明度',0,-100,100)}},
    vibrance:{name:'自然饱和度',tip:'区分弱色和已有浓色，留意肤色及鲜艳布料。',fields:{
      vibrance:scalar('自然饱和度',8,-100,100),saturation:scalar('饱和度',0,-100,100)}},
    photoFilter:{name:'照片滤镜',tip:'使用图层颜色作为滤色。可用于暖色主光或冷色环境反射。',fields:{
      density:scalar('浓度 %',12,1,100),preserveLuminosity:preserve}},
    channelCurves:{name:'分通道曲线',tip:'每行依次为输入 64、128、192 的偏移。调整不同明度的颜色。',fields:{
      red:triple('红通道',[0,3,4],31),green:triple('绿通道',[0,1,1],31),blue:triple('蓝通道',[3,-1,-3],31)}},
    selectiveColor:{name:'可选颜色',tip:'相对模式。按颜色组微调，正数增加墨量。',fields:{
      group:{name:'颜色组',type:'choice',value:'neutrals',choices:groups},cyan:scalar('青色',0,-100,100),
      magenta:scalar('洋红',0,-100,100),yellow:scalar('黄色',-4,-100,100),black:scalar('黑色',0,-100,100)}},
    gradientMap:{name:'渐变映射',tip:'从暗部到高光映射三种颜色。建议配合颜色混合和低不透明度。',fields:{
      shadows:solid('暗部','#142947'),midtones:solid('中间调','#9A8584'),highlights:solid('亮部','#FFF2DA')}}
  };
  function create(kind){
    if(!Object.hasOwn(kinds,kind))throw Error('未知调整类型');
    const a={kind};
    for(const [k,f] of Object.entries(kinds[kind].fields))a[k]=Array.isArray(f.value)?f.value.slice():f.value;
    return a;
  }
  function valid(a){
    if(!a||typeof a!=='object'||Array.isArray(a)||typeof a.kind!=='string'||!Object.hasOwn(kinds,a.kind))throw Error('调整图层类型不受支持。');
    const {kind}=a,fields=kinds[kind].fields,result={kind};
    if(Object.keys(a).some(k=>k!=='kind'&&!Object.hasOwn(fields,k)))throw Error('调整图层参数不匹配。');
    for(const [key,f] of Object.entries(fields)){
      const x=a[key],inRange=v=>Number.isFinite(v)&&v>=f.min&&v<=f.max&&(f.step<1||Number.isInteger(v));
      const ok=f.type==='color'?typeof x==='string'&&/^#[\da-f]{6}$/i.test(x):
        f.type==='choice'?typeof x==='string'&&Object.hasOwn(f.choices,x):
        f.type==='boolean'?typeof x==='boolean':
        f.type==='triple'?Array.isArray(x)&&x.length===3&&x.every(inRange):inRange(x);
      if(!ok)throw Error(kinds[kind].name+'的'+f.name+'参数无效。');
      result[key]=Array.isArray(x)?x.slice():x;
    }
    if(kind==='levels'&&(a.black>=a.white||a.floor>=a.ceiling))throw Error('色阶黑点应小于白点。');
    return result;
  }
  const dict=properties=>({type:'object',properties,required:Object.keys(properties),additionalProperties:false});
  const schema={anyOf:[{type:'null'},...Object.entries(kinds).map(([kind,{fields}])=>{
    const props={kind:{type:'string',enum:[kind]}};
    for(const [k,f]of Object.entries(fields)){
      props[k]=f.type==='triple'?{type:'array',items:{type:'integer'}}:
        f.type==='choice'?{type:'string',enum:Object.keys(f.choices)}:
        {type:f.type==='color'?'string':f.type==='number'&&f.step===1?'integer':f.type};
    }
    return dict(props);
  })]};
  const hex=s=>s.slice(1).match(/../g).map(x=>parseInt(x,16));
  function luminosity(out,r,g,b,goal){
    const base=lum(r,g,b),lo=Math.min(r,g,b)-base,hi=Math.max(r,g,b)-base;
    let scale=1;
    if(goal+lo<0)scale=Math.min(scale,-goal/lo);
    if(goal+hi>255)scale=Math.min(scale,(255-goal)/hi);
    out[0]=goal+(r-base)*scale;out[1]=goal+(g-base)*scale;out[2]=goal+(b-base)*scale;
  }
  const table=fn=>Float32Array.from({length:256},(_,v)=>clamp(fn(v)));
  // Sparse neutral-patch measurements from our generated RGB ramp, Photoshop
  // 26.7 (modern brightness). Piecewise interpolation also lets us invert the
  // monotone curve for negative amounts before adding the two contrast lobes.
  const knots=[0,64,80,96,112,128,144,160,176,192,208,224,240,248,255];
  const levels=[0,6,15,25,35,55,70,85,100];
  const shifts=[
    knots.map(()=>0),
    [0,2,3,4,4,5,6,7,8,8,8,7,4,2,0],
    [0,6,8,10,11,13,15,16,17,17,15,12,7,4,0],
    [0,11,14,16,19,22,24,25,25,24,21,16,9,4,0],
    [0,16,20,24,27,30,32,33,32,29,25,19,10,5,0],
    [0,27,33,40,44,47,48,47,44,38,31,22,12,6,0],
    [0,35,44,52,57,59,59,56,51,44,35,25,13,6,0],
    [0,45,56,65,69,70,69,64,58,49,38,26,13,6,0],
    [0,56,69,77,81,81,78,72,64,53,41,28,13,6,0]
  ];
  function brightnessTable(a){
    const v=Math.abs(a.brightness),i=Math.max(1,levels.findIndex(x=>x>=v));
    const t=(v-levels[i-1])/(levels[i]-levels[i-1]);
    const y=knots.map((x,k)=>x+mix(shifts[i-1][k],shifts[i][k],t));
    const from=a.brightness<0?y:knots,to=a.brightness<0?knots:y;
    return table(n=>{
      let k=1;
      while(k<from.length-1&&n>from[k])k++;
      const s=mix(to[k-1],to[k],(n-from[k-1])/(from[k]-from[k-1]))/255;
      return 255*(s+.0075*a.contrast*Math.min(s,1-s)*(2*s-1));
    });
  }
  // Unlike a Luminosity blend, the Preserve Luminosity checkbox shifts
  // the three controls together. A neutral triple has no effect when on.
  function balanceTables(a){
    const s=a.shadows,m=a.midtones,h=a.highlights,p=a.preserveLuminosity;
    const ceiling=p?Math.max(...s):0,floor=p?Math.min(...h):0;
    const centre=p?(Math.max(...m)+Math.min(...m))/2:0;
    return s.map((shadow,i)=>{
      const white=255-Math.max(0,h[i]-floor),black=Math.max(0,ceiling-shadow);
      const stops=m[i]-centre+(p?0:(shadow+h[i])/2),power=2**(-stops/100);
      if(black>=white)return table(v=>v>=white?255:0);
      return table(v=>255*clamp((v-black)/(white-black),0,1)**power);
    });
  }
  function satAdjust(out,r,g,b,hue,sat,light){
    const hi=Math.max(r,g,b),lo=Math.min(r,g,b),d=hi-lo,m=(lo+hi)/2;
    const l=light*.01,v=l>=0?255:0;
    if(!d){out.fill(mix(m,v,Math.abs(l)));return;}
    // Lightness changes the available headroom for a saturation increase.
    const center=mix(m,v,Math.abs(l)),span=d*(1-Math.abs(l));
    const c=sat>0?Math.min(span/Math.max(.001,1-sat/100),255-Math.abs(2*center-255)):span*(1+sat/100);
    const u=hi===r?(g-b)/d:hi===g?(b-r)/d+2:(r-g)/d+4;
    const t=(u+hue/60+12)%6;
    const x=c*(1-Math.abs((t%2)-1)),base=center-c/2;
    const add=(k,z)=>{out[k]=base+z;};
    if(t<1){add(0,c);add(1,x);add(2,0);}
    else if(t<2){add(0,x);add(1,c);add(2,0);}
    else if(t<3){add(0,0);add(1,c);add(2,x);}
    else if(t<4){add(0,0);add(1,x);add(2,c);}
    else if(t<5){add(0,x);add(1,0);add(2,c);}
    else{add(0,c);add(1,0);add(2,x);}
  }
  // Empirical approximation from RGB swatches. Model the filter's
  // transmission in linear D50 XYZ, then preserve luminosity on the
  // encoded result if requested. Only the Photoshop proof is authoritative.
  const linearTables=new Map();
  function workingTables(wide){
    let tables=linearTables.get(wide);
    if(!tables){
      const decode=wide?v=>v**(563/256):v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4;
      const encode=wide?v=>v**(256/563):v=>v<=.0031308?v*12.92:1.055*v**(1/2.4)-.055;
      const linear=Float64Array.from({length:256},(_,v)=>decode(v/255));
      const display=Float32Array.from({length:65537},(_,v)=>255*encode(v/65536));
      const xyz=wide?[[.60978756,.20520974,.1492227],[.31114044,.62564043,.06321912],[.01948217,.06089579,.74483204]]:
        [[.4360747,.3850649,.1430804],[.2225045,.7168786,.0606169],[.0139322,.0971045,.7141733]];
      const rgb=wide?[[1.96227484,-.61040318,-.34132097],[-.97876856,1.91614155,.03345412],[.02869574,-.14069343,1.34877718]]:
        [[3.13385637,-1.61686677,-.49061477],[-.97876856,1.91614155,.03345412],[.07194517,-.22899128,1.40524267]];
      tables={linear,display,xyz,rgb};linearTables.set(wide,tables);
    }
    return tables;
  }
  // Fast estimate fitted to synthetic color ramps, in linear RGB. First
  // change the min/max ratio and value, keeping the intermediate channel
  // between them. Then move away from the measured neutral axis. A smaller
  // response near warm reds avoids the former hard switch at r = g or g = b.
  function vibrance(a,wide){
    const {linear,display}=workingTables(wide);
    const v=a.vibrance/100,s=a.saturation/100;
    const highScale=(v<0?1.81:.4525)*v;
    const encode=x=>display[clamp(Math.round(x*65536),0,65536)];
    return (r,g,b,out)=>{
      if(r===g&&g===b||(!v&&!s)){out[0]=r;out[1]=g;out[2]=b;return;}
      let R=linear[r],G=linear[g],B=linear[b];
      if(v){
        const hi=Math.max(R,G,B),lo=Math.min(R,G,B),q=lo/hi;
        const value=hi*(1+highScale*q*(1-q)*(1-hi));
        let gain;
        if(v<0)gain=.25+q*(1.5-.5*q)*(1+.25*v);
        else{
          const warm=Math.max(0,R-Math.max(G,B))/hi;
          const basic=-.4556+q*(2.4028-1.4829*q);
          const strength=1.2473+q*(-1.9645+.7699*q);
          const light=-.7507+q*(-2.0214+1.3534*q);
          const red=-1.0135-q*(2.4834+3.2858*q);
          const cross=-.2553+q*(2.7821+3.8689*q);
          gain=Math.max(0,q*(.828+q*(basic+v*strength+hi*light+warm*(red+hi*cross))));
        }
        const scale=value/hi*Math.max(0,1+v*gain);
        R=value+(R-hi)*scale;G=value+(G-hi)*scale;B=value+(B-hi)*scale;
      }
      const mid=.288*R+.712*G;
      out[0]=encode(R+s*(R-mid));out[1]=encode(G+s*(G-mid));out[2]=encode(B+s*(B-mid));
    };
  }
  function photoFilter(a,color,wide){
    const {linear,display,xyz,rgb}=workingTables(wide);
    const [R,G,B]=hex(color).map(v=>linear[v]);
    const k=xyz.map(([x,y,z])=>mix(1,(x*R+y*G+z*B)/(x+y+z),a.density/100));
    const [red,green,blue]=rgb.map(c=>[0,1,2].map(j=>c.reduce((s,v,i)=>s+v*k[i]*xyz[i][j],0)));
    const channel=(coeff,x,y,z)=>display[clamp(Math.round((coeff[0]*x+coeff[1]*y+coeff[2]*z)*65536),0,65536)];
    return (r,g,b,out)=>{
      const x=linear[r],y=linear[g],z=linear[b];
      const rr=channel(red,x,y,z),gg=channel(green,x,y,z),bb=channel(blue,x,y,z);
      if(a.preserveLuminosity)luminosity(out,rr,gg,bb,lum(r,g,b));
      else{out[0]=rr;out[1]=gg;out[2]=bb;}
    };
  }
  function transform(a,color,wide=false){
    const kind=a.kind;
    if(kind==='brightnessContrast'){
      const t=brightnessTable(a);
      return (r,g,b,out)=>{out[0]=t[r];out[1]=t[g];out[2]=t[b];};
    }
    if(kind==='levels'||kind==='exposure'){
      const exposure=2**(a.stops||0);
      const t=table(v=>{
        if(kind==='levels')return a.floor+(a.ceiling-a.floor)*clamp((v-a.black)/(a.white-a.black),0,1)**(1/a.gamma);
        // Display approximation calibrated on a neutral ramp in an sRGB document.
        return 255*clamp((v/255)**2.2*exposure+a.offset,0,1)**(1/(2.2*a.gamma));
      });
      return (r,g,b,out)=>{out[0]=t[r];out[1]=t[g];out[2]=t[b];};
    }
    if(kind==='channelCurves'){
      const R=F.curveTable(a.red),G=F.curveTable(a.green),B=F.curveTable(a.blue);
      return (r,g,b,out)=>{out[0]=R[r];out[1]=G[g];out[2]=B[b];};
    }
    if(kind==='colorBalance'){
      const [R,G,B]=balanceTables(a);
      return (r,g,b,out)=>{out[0]=R[r];out[1]=G[g];out[2]=B[b];};
    }
    if(kind==='photoFilter')return photoFilter(a,color,wide);
    if(kind==='hueSaturation')return (r,g,b,out)=>satAdjust(out,r,g,b,a.hue,a.saturation,a.lightness);
    if(kind==='vibrance')return vibrance(a,wide);
    if(kind==='selectiveColor'){
      const ink=[a.cyan,a.magenta,a.yellow].map(x=>x*.01),black=a.black*.01;
      return (r,g,b,out)=>{
        const hi=Math.max(r,g,b),lo=Math.min(r,g,b),mid=r+g+b-hi-lo;
        const k=a.group;
        let span=0;
        if(k==='whites')span=Math.max(0,2*lo-255);
        else if(k==='blacks')span=Math.max(0,255-2*hi);
        else if(k==='neutrals')span=255-(Math.abs(hi-127.5)+Math.abs(lo-127.5));
        else if(k==='reds'&&r===hi||k==='greens'&&g===hi||k==='blues'&&b===hi)span=hi-mid;
        else if(k==='cyans'&&r===lo||k==='magentas'&&g===lo||k==='yellows'&&b===lo)span=mid-lo;
        out[0]=r;out[1]=g;out[2]=b;
        for(let i=0;i<3;i++){
          const c=out[i]/255;
          const diff=-(ink[i]+black+ink[i]*black)*(1-c);
          out[i]=clamp(out[i]+span*clamp(diff,-c,1-c));
        }
      };
    }
    if(kind==='gradientMap'){
      const a0=hex(a.shadows),a1=hex(a.midtones),a2=hex(a.highlights);
      // Three-stop classic ramp with half end-slopes. Preserve fractional
      // luminance so 50% stays exactly halfway even on an 8-bit preview.
      const end=4096,mid=end/2;
      const lookup=a0.map((_,i)=>Float32Array.from({length:end+1},(_,v)=>{
        const dark=v<mid,t=dark?v/mid:(v-mid)/mid;
        const x=dark?a0[i]:a1[i],y=dark?a1[i]:a2[i];
        const edge=(y-x)*.5,cross=(a2[i]-a0[i])*.5;
        const left=dark?edge:cross,right=dark?cross:edge;
        const s=mix(x,y,t*t*(3-2*t))+t*(1-t)*((1-t)*left-t*right);
        return clamp(s,Math.min(x,y),Math.max(x,y));
      }));
      return (r,g,b,out)=>{
        const k=Math.round(lum(r,g,b)*(end/255));
        out[0]=lookup[0][k];out[1]=lookup[1][k];out[2]=lookup[2][k];
      };
    }
    throw Error('不支持该调整图层。');
  }

  function composite(out,m,l,blend,wide=false){
    const step=l.adjustment?transform(l.adjustment,l.color,wide):null,mode=l.blend;
    const rgb=hex(l.color),value=Float32Array.from(rgb),opacity=l.opacity/25500;
    for(let i=0;i<m.length;i++){
      if(!m[i])continue;
      const t=m[i]*opacity,j=i*4,r=out[j],g=out[j+1],b=out[j+2];
      if(step)step(r,g,b,value);
      else{value[0]=rgb[0];value[1]=rgb[1];value[2]=rgb[2];}
      if(mode==='color')luminosity(value,value[0],value[1],value[2],lum(r,g,b));
      else if(mode==='luminosity')luminosity(value,r,g,b,lum(value[0],value[1],value[2]));
      else if(mode!=='normal')for(let k=0;k<3;k++)value[k]=255*blend(out[j+k]/255,value[k]/255,mode);
      for(let k=0;k<3;k++)out[j+k]=mix(out[j+k],clamp(value[k]),t);
    }
  }
  return {kinds,create,valid,schema,transform,composite};
});
