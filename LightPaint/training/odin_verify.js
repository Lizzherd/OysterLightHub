'use strict';
const assert=require('node:assert/strict');
const Odin=require('../lib/odin');
const lines=require('node:readline').createInterface({input:process.stdin});
assert.ok(Odin.summary.available);
let count=0,peak=0;
const data=new Uint8ClampedArray(96*96*4).fill(255);
lines.on('line',text=>{
  const [b64,vector,proxy,expected]=JSON.parse(text),pixels=Buffer.from(b64,'base64');
  assert.equal(pixels.length,24*24*3);
  for(let y=0;y<24;y++)for(let x=0;x<24;x++){
    const j=(y*24+x)*3;
    data.set(pixels.subarray(j,j+3),((4*y+2)*96+4*x+2)*4);
  }
  const sampled=Odin.sample({width:96,height:96,data});
  assert.deepEqual(sampled.features,vector);
  assert.deepEqual(sampled.proxy,proxy);
  const actual=Odin.predict(sampled.features,sampled.proxy).flat();
  expected.flat().forEach((e,j)=>{peak=Math.max(peak,Math.abs(e-actual[j]));});
  count++;
});
lines.on('close',()=>{
  assert.ok(count&&peak<1e-7);
  console.log(JSON.stringify({images:count,values:21*count,maxAbsoluteError:peak}));
});
