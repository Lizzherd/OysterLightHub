'use strict';
// Isolated, synthetic-only Node benchmark. Never imported by the application.
const fs=require('node:fs');
const assert=require('node:assert/strict');
const {performance}=require('node:perf_hooks');
const Loki=require('../lib/loki');
const labels=Object.keys(require('../assets/surface-model.json').materials.classes).sort();
const model=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
assert.equal(model.status,'researchOnly');
assert.equal(model.version,'1.5.0');
assert.equal(Loki.summary.version,'1.2.0');
assert.deepEqual(model.features.slice(-labels.length),labels);
const layers=model.nets.map(net=>net.map(({w,b})=>({
  weights:new Float64Array(w.flat()),bias:new Float64Array(b),
  out:new Float64Array(b.length)
})));
const fixed=model.normal;
const clamp=v=>Math.max(0,Math.min(510,v));

function shift(block,median){
  const diff=(median-block[1])*.5;
  for(let q=0;q<3;q++)block[q]=clamp(block[q]+diff);
}
function hybrid({scene,key,luma},trace){
  const result=Loki.inspect(scene,key,luma);
  if(result?.basis!=='conditional')throw Error('Expected eligible synthetic input');
  const [a,b,c,d,e,f]=scene,[x,y,z]=luma;
  const v=[a,b,c,d,e,f,x,y,z,c-a,e-c,d-b,y-x,z-y,z-x,y-c,x-a,z-e,Math.abs(y-c),
    ...scene.slice(6),...labels.map(k=>Number(k===key))];
  for(let i=0;i<v.length;i++)v[i]=Math.max(-4,Math.min(4,(v[i]-fixed.mu[i])/fixed.sd[i]));
  const m=[0,0];
  for(const net of layers){
    let row=v;
    for(const {weights,bias,out} of net){
      for(let j=0,t=0;j<out.length;j++){
        let sum=bias[j];
        for(let k=0;k<row.length;k++)sum+=row[k]*weights[t++];
        out[j]=out.length===2?sum:sum/(1+Math.exp(-Math.max(-50,Math.min(50,sum))));
      }
      row=out;
    }
    m[0]+=row[0];m[1]+=row[1];
  }
  for(let k=0;k<2;k++)m[k]=clamp(m[k]/layers.length*fixed.scale[k]+fixed.center[k]);
  m[1]=Math.max(m[0],m[1]);
  const {directionRange:range,directionRangeTail:tail}=result.bands;
  shift(range,m[0]);shift(tail,m[1]);
  for(let k=0;k<3;k++)tail[k]=Math.max(tail[k],range[k]);
  if(trace)trace.push(...m);
  return result;
}

let seed=743;
const byte=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)>>>24);
const ordered=n=>Array.from({length:n},byte).sort((a,b)=>a-b);
const rows=[];
for(let i=0;i<20;i++)for(const key of labels){
  const q=ordered(6);
  q[0]=Math.min(q[0],25);
  q[4]=Math.max(q[4],105);q[5]=Math.max(q[5],q[4]);
  q[2]=Math.max(q[1],Math.min(q[3],Math.max(15,Math.min(250,q[2]))));
  const scene=[...q,byte(),byte(),byte()-byte(),byte(),byte()-byte(),...ordered(2),byte()+byte()];
  const luma=ordered(3);
  rows.push({scene,key,luma});
}
const samples=rows.map(row=>{
  const estimates=[];
  const base=Loki.inspect(row.scene,row.key,row.luma);
  const result=hybrid(row,estimates);
  return {...row,estimates,base:Object.values(base.bands),after:Object.values(result.bands)};
});
let last=0;
function run(i,method){
  for(let j=0;j<5;j++){
    const row=rows[(5*i+j)%rows.length];
    const result=method?hybrid(row):Loki.inspect(row.scene,row.key,row.luma);
    last+=result.bands.directionRange[1];
  }
}
const timings=[[],[]];
for(let i=-125;i<600;i++){
  for(const method of [i&1,1-(i&1)]){
    const start=performance.now();
    run(Math.abs(i),method);
    const end=performance.now();
    if(i>=0)timings[method].push(end-start);
  }
}
function stats(v){
  v.sort((a,b)=>a-b);
  return {p50Ms:+v[299].toFixed(6),p95Ms:+v[569].toFixed(6)};
}
if(!Number.isFinite(last))throw Error('Nonfinite result');
process.stdout.write(JSON.stringify({samples,measure:{
  node:process.version,scope:'Synthetic, five material calls per batch, timings include deployed tree inference.',
  addedNetworkWeight:0.5,batches:600,warmupBatches:125,callsPerBatch:5,
  tree:stats(timings[0]),hybrid:stats(timings[1])
}}));
