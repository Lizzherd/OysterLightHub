'use strict';
// Odin forecasts the dense statistics from a second grid. Dense readings are
// always shown as measurements, and the v1.2 population prior stays separate.
const {createHash}=require('node:crypto');
const fs=require('node:fs'),path=require('node:path');
const expected='1.3.0';
const labels=['highlightSpan','brightPercent','warmSplit','shadowChroma','sideHighlights','verticalHighlights','localContrast'];
const bounds=[[0,255],[0,100],[-510,510],[0,255],[0,255],[-255,255],[0,255]];
const features=["q05","q25","q50","q75","q95","q99","center","border","topBottom","sideGap","redBlue","chroma","chroma90","colorSpread","shadowP10","brightP85","brightP97","peak","upperSpread","tailSpread","over230","over250","redHigh","redLow","redMid","chromaLow","chromaHigh","signTop","signBottom","sideRange","sideMeanGap","topMeanGap","centerSpread","borderSpread","meanDeviation","stepMedian","stepP75","stepP95","stepMean","tileContrast","tileRange","sparseColorGap","sparseLumaGap"];
const sum=a=>a.reduce((t,v)=>t+v,0);
const q=(values,p)=>values.slice().sort((a,b)=>a-b)[Math.floor((values.length-1)*p/100)];
function sample(image){
  if(!image)return null;
  const {width:w,height:h,data}=image;
  if(!Number.isSafeInteger(w)||!Number.isSafeInteger(h)||Math.min(w,h)<96||
    !data||data.length!==w*h*4)return null;
  const all=[],red=[],sat=[],left=[],right=[],top=[],bottom=[],center=[],edge=[],steps=[];
  const tiles=Array(16).fill(0);
  for(let y=0;y<24;y++)for(let x=0;x<24;x++){
    const j=(Math.floor((2*y+1)*h/48)*w+Math.floor((2*x+1)*w/48))*4;
    if(data[j+3]!==255)return null;
    const r=data[j],g=data[j+1],b=data[j+2];
    const v=Math.floor(.2126*r+.7152*g+.0722*b+.5);
    if(!Number.isFinite(v)||v<0||v>255)return null;
    if(x)steps.push(Math.abs(v-all.at(-1)));
    if(y)steps.push(Math.abs(v-all[all.length-24]));
    all.push(v);red.push(r-b);sat.push(Math.max(r,g,b)-Math.min(r,g,b));
    tiles[Math.floor(y/6)*4+Math.floor(x/6)]+=v;
    if(x>=6&&x<18&&y>=6&&y<18)center.push(v);
    if(x<4||x>=20||y<4||y>=20)edge.push(v);
    if(y<8)top.push(v);
    if(y>=16)bottom.push(v);
    if(x<8)left.push(v);
    if(x>=16)right.push(v);
  }
  const a=[...[5,25,50,75,95,99].map(p=>q(all,p)),q(center,50),q(edge,50),
    q(top,50)-q(bottom,50),Math.abs(q(left,50)-q(right,50)),q(red,50),q(sat,50),
    q(sat,90),q(red,90)-q(red,10)];
  const high=(_,i)=>all[i]>=a[3],low=(_,i)=>all[i]<=a[1];
  const mid=red.filter((_,i)=>all[i]>a[1]&&all[i]<a[3]);
  const rhi=q(red.filter(high),50),rlo=q(red.filter(low),50);
  a.push(q(all,10),q(all,85),q(all,97),Math.max(...all),a[4]-a[3],a[5]-a[4],
    all.filter(x=>x>230).length,all.filter(x=>x>250).length,
    rhi,rlo,mid.length?q(mid,50):a[10],q(sat.filter(low),50),q(sat.filter(high),50),
    q(top,80),q(bottom,80),Math.abs(q(left,80)-q(right,80)),Math.abs(sum(left)-sum(right)),
    sum(top)-sum(bottom),q(center,80)-q(center,20),q(edge,80)-q(edge,20),
    sum(all.map(x=>Math.abs(x-a[2]))),q(steps,50),q(steps,75),q(steps,95),sum(steps),
    q(tiles,75)-q(tiles,25),Math.max(...tiles)-Math.min(...tiles),rhi-rlo,q(top,80)-q(bottom,80));
  const hi=q(all,80),lo=q(all,20);
  const proxy=[q(all,99.5)-q(all,90),Math.round(all.filter(x=>x>=240).length*100000/576)/1000,
    q(red.filter((_,i)=>all[i]>=hi),50)-q(red.filter((_,i)=>all[i]<=lo),50),
    q(sat.filter((_,i)=>all[i]<=lo),50),Math.abs(q(left,90)-q(right,90)),
    q(top,90)-q(bottom,90),q(steps,80)];
  return {features:a,proxy};
}

const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const finite=x=>Number.isFinite(x)&&Math.abs(x)<1e6;
const vec=(a,n)=>Array.isArray(a)&&a.length===n&&Array.from(a).every(finite);
function compile(model){
  if(!model||model.format!=='OysterLightLab/Odin/1'||model.version!==expected||
    !Number.isSafeInteger(model.count)||model.count<1||model.baseline!=='1.2.0'||
    !same(model.features,features)||!same(model.targets,labels)||!same(model.limits,bounds)||
    typeof model.includeSparse!=='boolean'||typeof model.residual!=='boolean'||
    !Array.isArray(model.models)||model.models.length!==labels.length)return null;
  const dims=features.length+(model.includeSparse?labels.length:0);
  for(const group of model.models){
    if(!Array.isArray(group)||group.length!==3)return null;
    for(const m of group){
      if(!finite(m?.base)||!Array.isArray(m.trees)||!m.trees.length||m.trees.length>200)return null;
      for(const tree of m.trees){
        if(!Array.isArray(tree)||!tree.length||tree.length>64)return null;
        for(let i=0;i<tree.length;i++){
          const b=tree[i];
          if(finite(b))continue;
          if(!vec(b,4)||!Number.isInteger(b[0])||b[0]<0||b[0]>=dims||
             b.slice(2).some(k=>!Number.isInteger(k)||k<=i||k>=tree.length))return null;
        }
      }
    }
  }
  return (v,proxy)=>{
    if(!vec(v,features.length)||!vec(proxy,labels.length))return null;
    const x=model.includeSparse?v.concat(proxy):v;
    return model.models.map((models,i)=>{
      const [lo,mid,hi]=models.map(m=>{
        let s=0;
        for(const t of m.trees){
          let n=t[0];
          while(Array.isArray(n))n=t[x[n[0]]<=n[1]?n[2]:n[3]];
          s+=n;
        }
        const z=m.base+s+(model.residual?proxy[i]:0);
        return Math.min(bounds[i][1],Math.max(bounds[i][0],z));
      });
      return [Math.min(mid,lo),mid,Math.max(mid,hi)];
    });
  };
}
function load(){
  try {
    const bytes=fs.readFileSync(path.join(__dirname,'../assets/odin.json'));
    if(createHash('sha256').update(bytes).digest('hex')!=='d3a63fa0aa36d2c0f511f69bb4f8a1e34dc6542c8af01f564e337869c6274bbc')return {};
    const model=JSON.parse(bytes);
    return {predict:compile(model),count:model.count};
  }catch{return {};}
}
const {predict,count}=load();
const summary={available:!!predict,version:predict?expected:'1.2.0',count};
function inspect(img){
  if(!predict)return null;
  const v=sample(img);
  if(!v||v.features[4]-v.features[0]<25)return null;
  const bands=predict(v.features,v.proxy);
  if(!bands)return null;
  return {version:expected,bands:Object.fromEntries(labels.map((k,i)=>[k,bands[i].map(z=>+z.toFixed(i===1?3:1))])),
    quantiles:[.25,.50,.75],
    note:'原片的 24×24 取样网格估算另一组 48×48 网格上的亮度、色差与反差。与实测差异大时复核细碎亮点或纹理。不能据此改变照片曝光或判断真实灯位。'};
}
module.exports={summary,inspect,sample,compile,predict};
