'use strict';
// Offline only. In-memory transport to the Python evaluator. No report, mask,
// identifier or sample index is written here. Do not log individual records.
const {createInterface}=require('node:readline');
const png=require('../lib/png');
const sif=require('../lib/sif');
const observer=require('../lib/sif-observations');

function inspect(entry){
  const {face,report}=entry;
  if(!face||!report)return {state:'noLocator'};
  const {width,height,signature,nodes}=report;
  const {data}=png.decode(Buffer.from(report.mask,'base64'),{width,height});
  const img={width,height,data:Buffer.from(entry.rgba,'base64'),apollo:{data,signature,nodes,sifFace:face}};
  const axis=sif.geometry(img,face);
  if(!axis||!sif.features(img,face))return {state:'noGeometry'};
  const support={left:{},right:{}};
  const readings=observer.sample(img,face,axis,(side,kind,offsets)=>{
    support[side][kind]=Array.from(offsets,i=>i/4);
  });
  if(!readings)return {state:'abstained'};
  return {state:'measured',readings,support};
}

if(require.main===module){
  const input=createInterface({input:process.stdin,crlfDelay:Infinity});
  input.on('line',line=>process.stdout.write(JSON.stringify(inspect(JSON.parse(line)))+'\n'));
}
module.exports={inspect};
