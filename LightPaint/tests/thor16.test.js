'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {ownerVotes,features,summary,project}=require('../training/thor16_projection');

function image(){
  const data=new Uint8Array(48*48*4);
  for(let y=0;y<48;y++)for(let x=0;x<48;x++){
    const i=4*(48*y+x),k=x<24?70:190;
    data.set([k,k,k,255],i);
  }
  return {width:48,height:48,data};
}
function fixture(){
  const base={version:'1.4.0',basis:'conditional',bands:{
    relativeLuma:[-10,0,10],highlightSpan:[20,30,40],shadowSpan:[20,30,40],relativeRB:[-2,0,2],vsPerson:[0,10,20]}};
  const terms=['tree','building'];
  const empty=[Array.from({length:5},()=>[0,0]),[0,0,0,0,0]];
  const head={kind:'affine',terms,bias:empty,slope:empty};
  const candidate={heads:[head,head],strength:1};
  const cells=features(image()),counts=cells.map((_,i)=>i%8<4?36:0);
  return {base,candidate,cells,counts};
}

test('Projection reads top-level scene objects only',()=>{
  const report={width:48,height:48,format:'OysterLightLab/Apollo/1',channels:['object','part','material'],
    nodes:[{id:1,parent:0,label:'树木',kind:'scene'},{id:2,parent:0,label:'房屋',kind:'scene'},
      {id:3,parent:1,label:'棕榈树',kind:'scene'},{id:4,parent:0,label:'建筑',kind:'instance'}]};
  const data=new Uint8Array(48*48*4);
  for(let i=0;i<48*48;i++)data.set([1+Math.floor((i%48)/12),1,2,255],4*i);
  const vote=ownerVotes(report,data);
  assert.equal(vote.tree.reduce((a,b)=>a+b,0),576);
  assert.equal(vote.building.reduce((a,b)=>a+b,0),576);
  data[0]=5;
  assert.equal(ownerVotes(report,data),null);
  const full=new Uint8Array(96*96*4).fill(255);
  for(let i=0;i<full.length;i+=4)full[i]=1;
  full[0]=5;
  assert.equal(ownerVotes({...report,width:96,height:96},full),null);
});
test('Neutral affine layer shifts every quantile by half the measured coarse residual',()=>{
  const {base,candidate,cells,counts}=fixture();
  const out=project(base,'tree',cells,counts,candidate);
  assert.equal(out.version,'1.6.0-research');
  assert.deepEqual(out.bands.relativeLuma,[-40,-30,-20]);
  assert.deepEqual(out.bands.vsPerson.map(Math.round),[-30,-20,-10]);
  assert.deepEqual(base.bands.relativeLuma,[-10,0,10]);
  assert.deepEqual(out.bands.highlightSpan,[5,15,25]);
  assert.deepEqual(summary(cells,counts,[0,30,30,0,10],'tree').quality.slice(-2),[1,0]);
});
test('Unsupported class, malformed input or too few votes preserves the exact base reference',()=>{
  const {base,candidate,cells,counts}=fixture();
  assert.strictEqual(project(base,'grass',cells,counts,candidate),base);
  assert.strictEqual(project(base,'tree',cells,counts.map((_,i)=>i?0:22),candidate),base);
  assert.strictEqual(project(base,'tree',cells,[40,...counts.slice(1)],candidate),base);
  assert.strictEqual(project(base,'tree',cells,counts,{...candidate,strength:.2}),base);
  assert.strictEqual(project(base,'tree',cells,counts,{...candidate,heads:[null,null]}),base);
  const prior={...base,version:'1.3.1'};
  assert.strictEqual(project(prior,'tree',cells,counts,candidate),prior);
  const photo=image();
  photo.data[3]=0;
  assert.equal(features(photo),null);
});


test('Local preview uses only the allowed class, aligned owner and matching reference',()=>{
  const {attach}=require('../training/thor16_trial');
  const {base,candidate}=fixture();
  const {createHash}=require('node:crypto');
  const img=image();
  const owner=Buffer.alloc(48*48*4);
  for(let i=0;i<48*48;i++){
    owner[i*4]=i%48<24?1:0;
    owner[i*4+3]=255;
  }
  const input={width:48,height:48,format:'OysterLightLab/Apollo/1',channels:['object','part','material'],
    nodes:[{id:1,parent:0,label:'树木',kind:'scene'}]};
  const thor={summary:{version:'1.4.0'},prepare:()=>({vector:[1]}),inspect:()=>base};
  const meta={format:'OysterLightLab/ThorOwnerResearch/1',enabled:false,protocol:'c56af4f2c028b6a6fdc89b09133db492abb765db881f1a9babc712b6f03ef910'};
  const spec={...meta,reference:'89b5f94033e7e8d88e14e6b3832963a11a1481f0475e56d69b27d3b09a6fd570',
    source:'0'.repeat(64),version:'Yggdrasil/Thor/1.6.0-Apollo',classes:{tree:{...candidate,name:'affine-1.00'}}};
  const raw=Buffer.from(JSON.stringify(spec));
  const check={...meta,classes:['tree'],digest:createHash('sha256').update(raw).digest('hex')};
  const live=attach(thor,raw,check);
  const prep=live.prepare(img,input,owner);
  assert.deepEqual(live.active,['tree']);
  assert.equal(live.inspect(prep,'tree').version,'1.6.0-research');
  assert.strictEqual(live.inspect(prep,'building'),base);
  assert.strictEqual(live.inspect(live.prepare(img,{...input,width:47},owner),'tree'),base);
  assert.deepEqual(attach(thor,Buffer.concat([raw,Buffer.from(' ')]),check).active,[]);
  assert.deepEqual(attach(thor,raw,{...check,classes:['building']}).active,[]);
  const rejected=Buffer.from(JSON.stringify({...spec,classes:{building:spec.classes.tree}}));
  assert.deepEqual(attach(thor,rejected,{...check,classes:['building'],digest:createHash('sha256').update(rejected).digest('hex')}).active,[]);
  assert.deepEqual(attach({...thor,summary:{version:'1.3.1'}},raw,check).active,[]);
});
