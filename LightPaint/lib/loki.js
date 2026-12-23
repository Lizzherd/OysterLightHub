'use strict';
// Loki uses the original scene and region only. The caller must first establish
// credible indoor context. Never use person parts or generated pixels here.
const base=require('../assets/surface-model.json');
let candidate;
try { candidate=require('../assets/loki.json'); }
catch (err) {
  if(err.code!=='MODULE_NOT_FOUND'&&!(err instanceof SyntaxError))throw err;
}

const expected='1.2.0';
const targets=['directionRange','directionRangeTail','highlightSpan','temporaryBrightPercent','medianLuma'];
const labels=Object.keys(base.materials.classes).sort();
const features=['q05','q25','q50','q75','q95','q99','p10','p50','p90',
  'q50-q05','q95-q50','q75-q25','p50-p10','p90-p50','p90-p10',
  'p50-q50','p10-q05','p90-q95','abs(p50-q50)',...labels];
const limits=[510,510,255,100,255];
const same=(x,y)=>JSON.stringify(x)===JSON.stringify(y);
const numeric=x=>Number.isFinite(x)&&Math.abs(x)<=1e6;
const clamp=(x,top)=>Math.max(0,Math.min(x,top));

function validTree(tree){
  if(!Array.isArray(tree)||tree.length<1||tree.length>17)return false;
  return tree.every((node,i)=>numeric(node)||(
    Array.isArray(node)&&node.length===4&&
    Number.isInteger(node[0])&&node[0]>=0&&node[0]<features.length&&numeric(node[1])&&
    node.slice(2).every(k=>Number.isInteger(k)&&k>i&&k<tree.length)));
}
function validQuantile(m){
  return numeric(m?.start)&&Array.isArray(m.trees)&&m.trees.length===64&&m.trees.every(validTree);
}
function compatible(m){
  return m?.format==='OysterLightLab/Loki/1'&&m.version===expected&&
    base.format==='OysterLightLab/SurfaceLight/1'&&m.baseVersion===base.version&&base.version==='1.0.0'&&
    m.protocol==='Loki/MIT-5-20/1'&&m.responseDirections===20&&
    labels.length===19&&same(labels,m.labels)&&same(features,m.features)&&same(limits,m.limits)&&
    same(m.quantiles,[.25,.5,.75])&&same(m.quantiles,base.quantiles)&&
    same(m.targets,targets)&&same(m.targets,base.materials.features)&&
    Array.isArray(m.weights?.models)&&m.weights.models.length===targets.length&&
    m.weights.models.every(t=>Array.isArray(t)&&t.length===3&&t.every(validQuantile));
}
const available=compatible(candidate);
const summary=Object.freeze({name:'Loki',version:available?candidate.version:null,available,
  classes:available?labels.length:0,baseVersion:base.version,responseDirections:available?20:25});

function ordered(a,n){
  return Array.isArray(a)&&a.length===n&&Array.from(a).every((v,i)=>
    Number.isFinite(v)&&v>=0&&v<=255&&(i===0||v>=a[i-1]));
}
function inputs(scene,key,luma){
  if(!Array.isArray(scene)||scene.length!==14||!Array.from(scene).every(Number.isFinite)||
     !ordered(scene.slice(0,6),6)||!ordered(luma,3))return null;
  const [a,b,c,d,e,f,center,border,top,gap,rb,sat,sat90,spread]=scene;
  if(c<15||c>250||e-a<25||[center,border,gap,sat,sat90].some(v=>v<0||v>255)||
      sat>sat90||Math.abs(top)>255||Math.abs(rb)>255||spread<0||spread>510)return null;
  const [x,y,z]=luma;
  return [a,b,c,d,e,f,x,y,z,c-a,e-c,d-b,y-x,z-y,z-x,y-c,x-a,z-e,Math.abs(y-c),
    ...labels.map(label=>Number(key===label))];
}

function forecast(model,x,limit){
  let v=model.start;
  for(const tree of model.trees){
    let node=tree[0];
    while(Array.isArray(node)){
      node=tree[x[node[0]]<=node[1]?node[2]:node[3]];
    }
    v+=node;
  }
  return clamp(v,limit);
}

// scene is the unmodified Portrait.observe(image)?.scene vector, and luma
// is Apollo's [P10,P50,P90] from a single known material on the same image.
function inspect(scene,key,luma){
  if(typeof key!=='string'||!Object.hasOwn(base.materials.classes,key))return null;
  const x=available&&inputs(scene,key,luma);
  if(!x){
    return {basis:'class',version:base.version,reason:available?'unsupportedInput':'incompatibleModel',
      bands:structuredClone(base.materials.classes[key].bands)};
  }
  const bands={};
  for(let j=0;j<targets.length;j++){
    const [lo,mid,hi]=candidate.weights.models[j].map(t=>forecast(t,x,limits[j]));
    const triple=[Math.min(lo,mid),mid,Math.max(mid,hi)];
    if(j===1)for(let k=0;k<3;k++)triple[k]=Math.max(triple[k],bands.directionRange[k]);
    bands[targets[j]]=triple;
  }
  return {basis:'conditional',version:candidate.version,bands};
}

module.exports={inspect,summary};
