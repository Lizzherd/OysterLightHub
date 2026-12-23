'use strict';
// All fixtures are procedural and remain inside this test process.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {sample,activeNodes,center,runtime,terms}=require('../training/thor17_frame');
const {encode}=require('../lib/png');
const {guidance}=require('../../Apollo/bridge');

function design(){
  const width=96,height=96;
  const image={width,height,data:Buffer.alloc(4*width*height)};
  const owner=Buffer.alloc(image.data.length);
  const nodes=['人物','房屋','建筑'].map((label,i)=>({
    id:i+1,label,name:label,kind:i?'scene':'person',parent:0,
    anchor:[200+i*240,300],box:[i*320,0,i*320+320,1000],confidence:.875,
    luma:[55,100,160],coverage:32,materials:[],needsReview:false
  }));
  const report={format:'OysterLightLab/Apollo/1',version:'1.0.0',signature:'b'.repeat(64),
    channels:['object','part','material'],width,height,nodes,materials:[]};
  function set(x,y,id,l=100){
    const k=4*(width*y+x);
    // The other two owner channels deliberately look like unrelated object IDs.
    owner.set([id,1,2,255],k);
    image.data.set([l,l,l,255],k);
  }
  for(let x=0;x<width;x++)for(let y=0;y<height;y++)set(x,y,0);
  for(let x=4;x<8;x++)for(let y=4;y<27;y++)set(x,y,1,137);
  for(let x=30;x<38;x++)for(let y=20;y<26;y++){
    set(x,y,2,x===30||x===37||y===20||y===25?224:64);
  }
  const compute=()=>sample(image,owner,report,activeNodes(report,guidance(report)));
  const payload=()=>({pixels:encode(image).toString('base64'),
    report:{...report,mask:encode({width,height,data:owner}).toString('base64')}});
  return {image,owner,report,set,compute,payload};
}

test('Thor 1.7 samples at pixel centers and blends only supported owner interiors',()=>{
  const {compute}=design();
  assert.equal(center(96,95),95);
  assert.equal(center(192,0),1);
  assert.equal(center(192,95),191);
  const r=compute();
  assert.equal(r.reason,'active');
  assert.deepEqual(r.counts,{building:48,interior:24,person:92});
  assert.deepEqual(r.direct.map(Math.round),[44,80,80,0,7]);
  assert.deepEqual(r.interior.map(Math.round),[-16,20,20,0,-53]);
  assert.equal(r.quality.length,terms.length);
  assert.equal(r.quality[1],.5);
  assert.equal(r.quality[2],.875);
  assert.equal(r.quality[6],.5);
});

test('Thor 1.7 exact pixel minima and sparse fallback preserve geometry',()=>{
  const {set,compute}=design();
  set(30,20,0);set(31,20,0);
  assert.equal(compute().reason,'active');
  assert.deepEqual(compute().counts,{building:46,interior:23,person:92});
  set(32,20,0);
  assert.equal(compute().reason,'smallBuilding');
  set(30,20,2);
  assert.equal(compute().reason,'littleInterior');
  set(4,4,0);
  assert.equal(compute().reason,'smallPerson');
  const invalid=design();
  invalid.owner[0]=255;
  assert.throws(invalid.compute);
  invalid.owner[0]=0;invalid.image.data[3]=0;
  assert.throws(invalid.compute);
});

test('Thor 1.7 excludes low confidence, edits, children, untrusted and off-scope regions',()=>{
  const {report}=design();
  const [person,house,other]=report.nodes;
  person.confidence=.56;person.coverage=1.8;
  house.coverage=.09;house.confidence=.56;
  other.parent=2;
  let chosen=activeNodes(report,guidance(report));
  assert.deepEqual([...chosen.person],[1]);
  assert.deepEqual([...chosen.building],[2]);
  const changed=guidance(report,{2:{name:'建筑'}});
  assert.equal(activeNodes(report,changed).building.size,0);
  person.confidence=.559;house.coverage=.089;
  other.parent=0;other.label='墙面';
  chosen=activeNodes(report,guidance(report));
  assert.equal(chosen.building.size,0);
  assert.equal(chosen.person.size,0);
  house.coverage=8;house.needsReview=true;
  assert.equal(activeNodes(report,guidance(report)).building.size,0);
});

test('Thor 1.7 joins building owners without treating seams as interior',()=>{
  const {compute,set}=design();
  for(let y=26;y<32;y++)for(let x=30;x<38;x++)set(x,y,3,60);
  const r=compute();
  assert.deepEqual(r.counts,{building:96,person:92,interior:48});
  assert.equal(r.quality[5],.5);
});

test('Thor 1.7 replays actual portrait advice and exposes no image, labels or mask',async()=>{
  const {set,payload,report}=design();
  for(let x=0;x<96;x++)for(let y=0;y<96;y++){
    set(x,y,Math.floor(x/32)+1,20+(13*x+7*y)%194);
  }
  const run=runtime();
  const r=await run(payload());
  assert.equal(r.actual,true);
  assert.equal(r.reason,'active');
  assert.equal(r.suggested,'1.4.0');
  assert.deepEqual(r.counts,{building:6144,person:3072,interior:5640});
  for(const k of ['owner','nodes','materials','pixels','mask','signature','filename'])assert.ok(!(k in r));
  assert.equal(r.previous.length,5);
  assert.equal(r.older.length,5);
  report.nodes[0].needsReview=true;
  assert.equal((await run(payload())).reason,'noTrustedPerson');
  report.nodes[0].needsReview=false;
  for(const n of report.nodes.slice(1))n.needsReview=true;
  const missing=await run(payload());
  assert.equal(missing.reason,'buildingReview');
  assert.ok(!missing.direct&&!missing.interior);
});


test('Thor 1.7 offline numerical replay preserves inactive bands and clips calibrated estimates',()=>{
  const {calibrate}=require('../training/thor17_check');
  const previous=[[-2,1,7],[3,10,11],[0,0,0],[-40,10,30],[80,84,90]];
  const theta=[Array(5).fill(0),Array(5).fill(0)];
  const row={previous,interior:[1,0,0,-30,90],actual:true,hasPeople:true,eligibleOwner:true,
    suggested:'1.4.0',counts:{building:46,person:92,interior:23},reason:'active'};
  assert.deepEqual(calibrate(row,theta),[[-2,1,7],[0,5,6],[0,0,0],[-60,-10,10],[83,87,93]]);
  assert.strictEqual(calibrate({...row,reason:'missingBuilding'},null),previous);
  assert.throws(()=>calibrate({...row,suggested:'1.3.1'},theta));
  assert.throws(()=>calibrate({...row,counts:{...row.counts,building:45}},theta));
  theta[1][4]=Number.NaN;
  assert.throws(()=>calibrate(row,theta));
});
