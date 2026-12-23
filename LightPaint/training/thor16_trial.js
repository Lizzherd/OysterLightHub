'use strict';
// Local research only. Never opens a private study folder on import and does
// not register any application handler. Inject the original 1.4 opt-in model.
const fs=require('node:fs');
const path=require('node:path');
const {createHash}=require('node:crypto');
const {features,ownerVotes,project}=require('./thor16_projection');
const protocol='c56af4f2c028b6a6fdc89b09133db492abb765db881f1a9babc712b6f03ef910';
const base='89b5f94033e7e8d88e14e6b3832963a11a1481f0475e56d69b27d3b09a6fd570';
const format='OysterLightLab/ThorOwnerResearch/1';
const releaseDigest='1e9d5152334a8f958342fd368857b51591007c78b6a79aa59305ffd6c97cd505';
const digest=x=>createHash('sha256').update(x).digest('hex');

function validated(raw,check){
  if(!Buffer.isBuffer(raw)||raw.length>100000||check?.format!==format||check.protocol!==protocol||
     check.enabled!==false||check.digest!==digest(raw))return null;
  let doc;
  try{doc=JSON.parse(raw);}catch{return null;}
  if(doc?.format!==format||doc.protocol!==protocol||doc.reference!==base||
    doc.version!=='Yggdrasil/Thor/1.6.0-Apollo'||doc.enabled!==false||
    !doc.classes||Array.isArray(doc.classes)||typeof doc.classes!=='object'||!/^[a-f0-9]{64}$/.test(doc.source))return null;
  const keys=Object.keys(doc.classes).sort();
  if(keys.length!==1||keys[0]!=='tree'||JSON.stringify(check.classes)!==JSON.stringify(keys))return null;
  for(const k of keys){
    const row=doc.classes[k];
    if(![.65,1].includes(row?.strength)||!Array.isArray(row.heads)||row.heads.length!==2||
       row.heads.some(h=>!h||!['affine','confidence'].includes(h.kind)||row.name!==h.kind+'-'+row.strength.toFixed(2)))return null;
    const sample={basis:'conditional',version:'1.4.0',
      bands:Object.fromEntries(['relativeLuma','highlightSpan','shadowSpan','relativeRB','vsPerson'].map(t=>[t,[0,0,0]]))};
    const cells=Array.from({length:64},()=>[0,0,0,0,0,0,0]);
    if(project(sample,k,cells,Array(64).fill(1),row)===sample)return null;
  }
  try{
    if(digest(fs.readFileSync(path.join(__dirname,'../assets/thor14-spatial.json')))!==base)return null;
  }catch{return null;}
  return doc.classes;
}

function attach(thor,raw,check){
  const heads=thor.summary?.version==='1.4.0'?validated(raw,check):null;
  const active=Object.freeze(Object.keys(heads||{}));
  const views=new WeakMap();
  function prepare(img,report,rgba){
    const prior=thor.prepare(img);
    if(heads&&prior?.vector&&report?.width===img?.width&&report?.height===img?.height){
      const votes=ownerVotes(report,rgba);
      const cells=votes?features(img):null;
      if(cells)views.set(prior,{cells,votes});
    }
    return prior;
  }
  function inspect(prior,label){
    const prediction=thor.inspect(prior,label);
    const view=views.get(prior);
    if(!view||!active.includes(label))return prediction;
    return project(prediction,label,view.cells,view.votes[label],heads[label]);
  }
  return Object.freeze({prepare,inspect,active});
}
module.exports={attach};

if(require.main===module){
  const thor=require('../lib/thor');
  if(!process.argv[2])throw new Error('Supply a private study root');
  const folder=path.join(process.argv[2],'thor15','apollo');
  const check=JSON.parse(fs.readFileSync(path.join(folder,'trial-check.json'),'utf8'));
  const raw=check.classes.length?fs.readFileSync(path.join(folder,'trial.json')):null;
  if(raw&&digest(raw)!==releaseDigest)throw new Error('This local preview differs from the sealed run');
  const trial=attach(thor,raw,check);
  if(JSON.stringify(trial.active)!==JSON.stringify(check.classes))throw new Error('Unavailable candidate or spatial base');
  console.log('Local preview',trial.active,'application unchanged');
}
