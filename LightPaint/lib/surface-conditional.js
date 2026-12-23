'use strict';
// Image-dependent quantiles for the portrait-background branch only.
// scene is exactly Portrait.observe(image)?.scene. Never read the region's target pixels.
const base=require('../assets/surface-model.json');
const portrait=require('../assets/portrait-model.json');
let model;
try{ model=require('../assets/surface-conditional.json'); }
catch(e){ if(e.code!=='MODULE_NOT_FOUND'&&!(e instanceof SyntaxError))throw e; }

const inputs=['q05','q25','q50','q75','q95','q99','center','border','topBottom','sideGap',
  'redBlue','chroma','chroma90','colorSpread'];
const terms=['q25-q05','q75-q25','q95-q75','q99-q95','center-border','topBottom',
  'sideGap','chroma','chroma90-chroma','colorSpread'];
const targets=['relativeLuma','highlightSpan','shadowSpan','relativeRB','vsPerson'];
const limits=[[-255,255],[0,255],[0,255],[-510,510],[-255,255]];
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const finite=(x,n)=>Array.isArray(x)&&x.length===n&&Array.from(x).every(Number.isFinite);
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const dot=(weights,x)=>x.reduce((s,v,i)=>s+v*weights[i],0);

function supported(m){
  if(m?.format!=='OysterLightLab/SurfaceConditional/1'||m.version!=='1.0.0')return false;
  const v=m.compatible;
  if(v?.surfaceFormat!==base.format||v.surfaceVersion!==base.version||
    v.portraitFormat!==portrait.format||v.portraitVersion!==portrait.version||
    !same(inputs,m.input)||!same(inputs,portrait.features)||!same(terms,m.terms)||
    !same(targets,m.targets)||!same(targets,base.background.features)||
    !same(limits,m.limits)||!same(base.quantiles,[.25,.5,.75]))return false;
  if(!finite(m.center,10)||!finite(m.scale,10)||!m.scale.every(v=>v>0))return false;
  if(m.width!==null&&!(Array.isArray(m.width)&&m.width.length===5&&m.width.every(r=>finite(r,11))))return false;
  return !!m.classes&&Object.keys(base.background.classes).every(label=>{
    const rows=m.classes[label];
    return Array.isArray(rows)&&rows.length===5&&rows.every(r=>finite(r,13)&&r[11]<=0&&r[12]>=0);
  });
}

const ready=supported(model);
const summary=Object.freeze({name:'Yggdrasil',version:ready?model.version:null,available:ready,
  classes:ready?Object.keys(base.background.classes).length:0});

function prepare(scene){
  if(!finite(scene,14))return null;
  const [a,b,c,d,e,f,g,h,i,j,k,l,p,q]=scene;
  if(!(0<=a&&a<=b&&b<=c&&c<=d&&d<=e&&e<=f&&f<=255)||
    [g,h,j,l,p].some(n=>n<0||n>255)||Math.abs(i)>255||Math.abs(k)>255||
    p<l||q<0||q>510||e-a<25)return null;
  const values=[b-a,d-b,e-d,f-e,g-h,i,j,l,p-l,q];
  const z=values.map((v,n)=>(v-model.center[n])/model.scale[n]);
  if(z.filter(t=>Math.abs(t)>=3).length>=3)return null;
  return [1,...z.map(t=>clamp(t,-3,3))];
}

function inspect(scene,label){
  if(typeof label!=='string'||!Object.hasOwn(base.background.classes,label))return null;
  const x=ready?prepare(scene):null;
  if(!x)return {basis:'class',reason:ready?'unsupportedScene':'incompatibleModel',
    bands:structuredClone(base.background.classes[label].bands)};
  const rows=model.classes[label];
  const bands=Object.fromEntries(targets.map((key,j)=>{
    const beta=rows[j],mid=dot(beta,x);
    const width=model.width?clamp(dot(model.width[j],x),.55,1.55):1;
    const [lo,hi]=limits[j];
    return [key,[mid+width*beta[11],mid,mid+width*beta[12]].map(v=>clamp(v,lo,hi))];
  }));
  return {basis:'conditional',version:model.version,bands};
}

function predict(scene,label){
  return inspect(scene,label)?.bands??null;
}

module.exports={summary,inspect,predict};
