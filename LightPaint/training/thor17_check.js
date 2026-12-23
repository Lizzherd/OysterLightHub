'use strict';
// Offline numerical verification only. Consume the same local Apollo measurements
// as Python and compare their unrounded bands. No network or application imports.
const assert=require('node:assert/strict');
const {input,training,control}=require('./thor17_plan.json');
const bounds=[[-255,255],[0,255],[0,255],[-510,510],[-255,255]];
const clamp=(x,low,high)=>Math.min(high,Math.max(low,x));

function calibrate(features,coefficients){
  const {previous,reason}=features;
  assert.ok(Array.isArray(previous)&&previous.length===bounds.length);
  for(const [i,row] of previous.entries()){
    assert.ok(Array.isArray(row)&&row.length===3&&row.every(Number.isFinite)&&
      bounds[i][0]<=row[0]&&row[0]<=row[1]&&row[1]<=row[2]&&row[2]<=bounds[i][1]);
  }
  if(reason!=='active')return previous;
  const {interior,counts,actual,hasPeople,eligibleOwner,suggested}=features;
  assert.ok(actual&&hasPeople&&eligibleOwner&&suggested===control.base);
  assert.ok(counts.building>=input.minBuildingSamples&&counts.person>=input.minPersonSamples&&
    counts.interior>=input.minCoreSamples);
  assert.ok(Array.isArray(interior)&&interior.length===5&&interior.every(Number.isFinite));
  assert.ok(Array.isArray(coefficients)&&coefficients.length===2&&coefficients.every(row=>
    Array.isArray(row)&&row.length===5&&row.every(Number.isFinite)));
  return previous.map((bands,i)=>{
    const gain=1/(1+Math.exp(-clamp(coefficients[0][i],-60,60)));
    const offset=input.scales[i]*training.maxBias*Math.tanh(coefficients[1][i]);
    const delta=gain*(interior[i]-bands[1])+offset;
    return bands.map(x=>clamp(x+delta,...bounds[i]));
  });
}

module.exports={calibrate};

if(require.main===module){
  const {readFileSync}=require('node:fs');
  const {entries,theta}=JSON.parse(readFileSync(0,'utf8'));
  assert.equal(entries.length,require('./thor17_plan.json').population.development.images);
  const bands=entries.map(row=>calibrate(row,theta));
  process.stdout.write(JSON.stringify(bands));
}
