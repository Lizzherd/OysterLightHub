'use strict';
// Offline inspection of the unedited application input. Do not register
// any server route or return owner IDs, coordinates, photographs or masks.
const protocol=require('./thor17_plan.json');
const {labels,targetNames,scales,sampleSide,personMin,sceneMin,minConfidence,
  minBuildingSamples,minPersonSamples,minCoreSamples}=protocol.input;
const {createHash}=require('node:crypto');
const assert=require('node:assert/strict');
const names=new Set(labels);
const terms=['buildingArea','interiorFraction','confidence','rimDifference',
  'personArea','fragmentation','saturation','spread'];
const clamp=v=>Math.max(0,Math.min(1,v));
const sum=a=>a.reduce((s,x)=>s+x,0);
const sorted=a=>a.toSorted((a,b)=>a-b);
const center=(n,i)=>Math.floor(n*(2*i+1)/(2*sampleSide));
function q(x,v){
  const i=(x.length-1)*v,k=Math.floor(i);
  return x[k]+(i-k)*(x[Math.min(k+1,x.length-1)]-x[k]);
}
function activeNodes(report,summary){
  const atoms=new Map(summary.regions.map(r=>[r.id,r]));
  const person=new Set(),building=new Set();
  for(const node of report.nodes){
    const r=atoms.get(node.id);
    if(!r||r.parent||r.review||r.corrected||node.needsReview||r.confidence<minConfidence||
      node.parent||r.kind!==node.kind||r.name!==node.name)continue;
    if(node.kind==='person'&&r.coverage>=personMin)person.add(node.id);
    if(node.kind==='scene'&&r.coverage>=sceneMin&&names.has(node.label))building.add(node.id);
  }
  return {person,building};
}
function sample(image,owner,report,active){
  const {width:w,height:h,data}=image;
  assert.ok(Number.isSafeInteger(w)&&Number.isSafeInteger(h)&&Math.min(w,h)>=sampleSide&&Math.max(w,h)<=1800);
  assert.ok(data.length===w*h*4&&owner.length===data.length&&report.width===w&&report.height===h);
  const {building,person}=active;
  const all=[],rb=[],humans=[],raw=[],core=[],color=[],inside=[],counts=new Map();
  let clipped=0,conf=0;
  const radius=Math.max(1,Math.round(Math.min(w,h)/128));
  for(let y=0;y<sampleSide;y++)for(let x=0;x<sampleSide;x++){
    const i=center(w,x),j=center(h,y),k=4*(j*w+i);
    const id=owner[k];
    assert.ok(owner[k+3]===255&&data[k+3]===255&&id<=report.nodes.length);
    // Gray 224 must still count as 224 at the clipping threshold.
    const r=data[k],g=data[k+1],b=data[k+2],l=(2126*r+7152*g+722*b)/10000;
    all.push(l);
    rb.push(r-b);
    if(person.has(id))humans.push(l);
    if(!building.has(id))continue;
    raw.push(l);color.push(r-b);
    counts.set(id,(counts.get(id)||0)+1);
    if(l<=24||l>=224)clipped++;
    conf+=report.nodes[id-1].confidence;
    if(i>=radius&&j>=radius&&i+radius<w&&j+radius<h&&
      owner[k-4*radius]===id&&owner[k+4*radius]===id&&
      owner[k-4*radius*w]===id&&owner[k+4*radius*w]===id){
      core.push(l);inside.push(r-b);
    }
  }
  const countsOnly={building:raw.length,person:humans.length,interior:core.length};
  if(raw.length<minBuildingSamples)return {reason:'smallBuilding',counts:countsOnly};
  if(humans.length<minPersonSamples)return {reason:'smallPerson',counts:countsOnly};
  if(core.length<minCoreSamples)return {reason:'littleInterior',counts:countsOnly};
  const level=q(sorted(all),.5),background=q(sorted(rb),.5),subject=q(sorted(humans),.5);
  const values=(l,colors)=>{
    const mid=q(l,.5);
    return [mid-level,q(l,.95)-mid,mid-q(l,.05),q(sorted(colors),.5)-background,mid-subject];
  };
  const full=sorted(raw),direct=values(full,color),interior=values(sorted(core),inside);
  const blend=direct.map((v,i)=>.25*v+.75*interior[i]);
  const rim=sum(direct.map((v,i)=>Math.abs(v-interior[i])/scales[i]))/5;
  const quality=[
    Math.sqrt(raw.length/all.length),core.length/raw.length,conf/raw.length,clamp(rim),
    Math.sqrt(humans.length/all.length),1-Math.max(...counts.values())/raw.length,
    clipped/raw.length,clamp((q(full,.75)-q(full,.25))/96)
  ];
  assert.ok(quality.every(v=>Number.isFinite(v)&&v>=0&&v<=1));
  return {reason:'active',counts:countsOnly,direct,interior:blend,quality};
}
function runtime(){
  process.env.OYSTER_THOR_SPATIAL='0';
  process.env.OYSTER_THOR_TREE='0';
  const parent=require('../lib/thor');
  delete require.cache[require.resolve('../lib/thor')];
  process.env.OYSTER_THOR_SPATIAL='1';
  const current=require('../lib/thor');
  const {Experience}=require('../lib/experience');
  const png=require('../lib/png');
  const Apollo=require('../../Apollo/bridge');
  assert.equal(parent.summary.version,protocol.control.parent);
  assert.equal(current.summary.version,protocol.control.base);
  assert.equal(current.summary.treeVersion,undefined);
  const values=x=>targetNames.map(k=>x.bands[k]);
  return async function frame({pixels,report}){
    assert.equal(report.format,'OysterLightLab/Apollo/1');
    assert.deepEqual(report.channels,['object','part','material']);
    assert.ok(report.nodes.length<=250&&report.nodes.every((r,i)=>r.id===i+1&&r.parent>=0&&r.parent<r.id));
    const image=png.decode(Buffer.from(pixels,'base64'));
    const owner=png.decode(Buffer.from(report.mask,'base64'),image).data;
    const signature=createHash('sha256').update(pixels+report.signature).digest('hex');
    image.apollo={signature,data:owner,nodes:report.nodes,materials:report.materials};
    const apollo=Apollo.guidance(report);
    const input={message:'核对照片中人物与周围建筑的受光情况。',references:[],apollo};
    const ctx=await new Experience(null).prepare(input,'thor-building',{scope:'portrait'},{image});
    assert.equal(ctx.scope,'portrait');
    const out=ctx.experience.surfaceStudy;
    const row=out?.background.find(r=>names.has(report.nodes[r.id-1].label));
    const first=parent.inspect(parent.prepare(image),'building');
    const second=current.inspect(current.prepare(image),'building');
    const active=activeNodes(report,apollo);
    const status={actual:!!row,hasPeople:active.person.size>0,eligibleOwner:active.building.size>0,
      suggested:row?.conditionalVersion||null,older:values(first),previous:values(second)};
    assert.ok([...status.older,...status.previous].every(x=>Array.isArray(x)&&x.length===3&&x.every(Number.isFinite)));
    const miss=reason=>({...status,reason});
    if(!active.person.size)return miss('noTrustedPerson');
    if(!report.nodes.some(n=>names.has(n.label)&&!n.parent&&n.kind==='scene'))return miss('buildingAbsent');
    if(!active.building.size)return miss('buildingReview');
    if(!row||!active.building.has(row.id))return miss('notInAdvice');
    if(row.conditionalVersion!==protocol.control.base)return miss('baselineFallback');
    assert.equal(first.version,protocol.control.parent);
    assert.equal(second.version,protocol.control.base);
    assert.deepEqual(values(row),values(second).map(x=>x.map(v=>Math.round(10*v)/10)));
    if(Math.min(image.width,image.height)<sampleSide)return miss('smallView');
    return {...status,...sample(image,owner,report,active)};
  };
}

module.exports={activeNodes,sample,terms,center,runtime};

if(require.main===module){
  const lines=require('node:readline').createInterface({input:process.stdin,crlfDelay:Infinity});
  const frame=runtime();
  (async()=>{
    for await(const line of lines){
      const values=await frame(JSON.parse(line));
      process.stdout.write(JSON.stringify(values)+'\n');
    }
  })().catch(e=>{
    process.stderr.write('Invalid Apollo replay row ('+(e.code||e.name)+').\n');
    process.exitCode=1;lines.close();
  });
}
