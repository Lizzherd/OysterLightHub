'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {createRequire}=require('node:module');
const fs=require('node:fs');
const path=require('node:path');
const Apollo=require('../../Apollo/bridge');
const {ownerVotes,features,project}=require('../training/thor16_projection');
const entry=require.resolve('../lib/thor');
const parent=require.resolve('../lib/surfaces');
const tree=require.resolve('../assets/thor16-tree.json');
const asset=fs.readFileSync(tree,'utf8').replace(/\r\n/g,'\n');

function isolated(spatial,treeFlag,content=asset){
  let reads=0;
  const readFileSync=(file,...params)=>{
    if(!file.endsWith('thor16-tree.json'))return fs.readFileSync(file,...params);
    reads++;
    if(content===null)throw Object.assign(new Error('Missing tree coefficients'),{code:'ENOENT'});
    return content;
  };
  const env={OYSTER_THOR_SPATIAL:spatial,OYSTER_THOR_TREE:treeFlag};
  const load=(file,overrides)=>{
    const module={},original=createRequire(file);
    new Function('require','module','__dirname','process',fs.readFileSync(file,'utf8'))(
      id=>overrides[id]??original(id),module,path.dirname(file),{env});
    return module.exports;
  };
  const thor=load(entry,{'node:fs':{readFileSync}});
  const surface=load(parent,{'./thor':thor});
  return {thor,surface,reads};
}

function example({count=1152,width=48,height=48,label='树木'}={}){
  const data=new Uint8ClampedArray(4*width*height),owner=new Uint8ClampedArray(data.length);
  for(let i=0;i<width*height;i++){
    const x=Math.floor(i%width*48/width),y=Math.floor(i/width*48/height);
    const v=48+Math.floor(x*13/6)+Math.floor(y*7/8)+22*((Math.floor(x/9)+Math.floor(y/11))%2)+(x*43+y*29)%25;
    data.set([v+(x*3+y)%39-19,v-13+(y*2+x%4)%20,v+y%7-x%17,255],4*i);
    owner.set([x*48+y<count?1:x<34?2:3,0,0,255],4*i);
  }
  const nodes=[label,'人物','建筑'].map((name,i)=>({
    id:i+1,parent:0,name,label:name,kind:i===1?'person':'scene',needsReview:false,
    anchor:[i*300+20,420],box:[i*300,100,i*300+300,900],confidence:.92,
    coverage:[100*count/2304,22,28][i],luma:[20,70,130],materials:[]
  }));
  const report={version:'1.0.0',format:'OysterLightLab/Apollo/1',width,height,
    channels:['object','part','material'],nodes,materials:[]};
  const image={width,height,data,apollo:{data:owner,nodes,signature:'a'.repeat(64)}};
  return {image,report,annotations:Apollo.guidance(report)};
}

const baseline=isolated('1','0');
const trial=isolated('1','1');
const estimate=({thor},{image,annotations},key='tree')=>thor.inspect(thor.prepare(image,undefined,annotations),key);
const surface=({surface},{image,annotations})=>surface.guidance(image,annotations,'portrait');

test('A numeric-only projection needs both explicit switches and a verified spatial parent',()=>{
  const f=example(),weights=JSON.parse(asset);
  assert.equal(weights.flat(Infinity).length,180);
  assert.ok(weights.flat(Infinity).every(Number.isFinite));
  for(const [spatial,treeFlag] of [[undefined,'1'],['0','1'],['true','1'],['1',undefined],['1','0'],['1','true'],['1','yes']]){
    const m=isolated(spatial,treeFlag);
    assert.equal(m.reads,0);
    assert.equal(m.thor.summary.treeVersion,undefined);
    assert.equal(estimate(m,f).version,spatial==='1'?'1.4.0':'1.3.1');
    assert.deepEqual(surface(m,f),surface(isolated(spatial,'0'),f));
  }
  assert.equal(trial.reads,1);
  assert.equal(trial.thor.summary.version,'1.4.0');
  assert.equal(trial.thor.summary.treeVersion,'1.6.0');
  assert.equal(estimate(isolated('1','1',asset.replace(/\n/g,'\r\n')),f).version,'1.6.0');
  for(const raw of [null,'[]','{',asset.replace(/\d/,'9'),asset+' ']){
    const missing=isolated('1','1',raw);
    assert.equal(missing.thor.summary.treeVersion,undefined);
    assert.deepEqual(surface(missing,f),surface(baseline,f));
  }
});

test('Only trees change. Live Apollo guidance agrees with the independent projection implementation',()=>{
  const terms='area concentration texture contrast edge bright dark entropy tree building'.split(' ');
  const expand=([matrix,bias])=>[matrix.map(row=>[...row,0,0]),bias];
  const heads=JSON.parse(asset).map(([slope,bias])=>({kind:'confidence',terms,slope:expand(slope),bias:expand(bias)}));
  for(const opts of [{},{count:23},{width:173,height:91,label:'棕榈树'}]){
    const f=example(opts),before=estimate(baseline,f),after=estimate(trial,f);
    const votes=ownerVotes(f.report,f.image.apollo.data);
    const reference=project(before,'tree',features(f.image),votes.tree,{heads,strength:1});
    assert.equal(after.version,'1.6.0');
    assert.equal(after.portraitRegions,284);
    assert.equal(after.regions,476);
    assert.deepEqual(after.bands,reference.bands);
    assert.notDeepEqual(after.bands,before.bands);
    for(const key of ['building','sky','rock','mountain','grass','wall'])assert.deepEqual(estimate(trial,f,key),estimate(baseline,f,key));
    const study=surface(trial,f),prior=surface(baseline,f);
    assert.equal(study.background.find(r=>r.id===1).conditionalVersion,'1.6.0');
    assert.deepEqual(study.background.find(r=>r.id===3),prior.background.find(r=>r.id===3));
    assert.ok(study.notes.some(n=>n.includes('树木试用版')));
    assert.doesNotMatch(JSON.stringify(study),/"(owner|votes|nodes|signature|data|mask|anchor|grid)"|a{64}/);
    assert.deepEqual(Object.keys(trial.thor.prepare(f.image,undefined,f.annotations)).sort(),['scene','vector']);
  }
});

test('Missing, stale, edited, tiled or untrusted owners always keep the previous prediction',()=>{
  const mutations=[
    f=>{delete f.image.apollo;},
    f=>{f.image.apollo.native={};},
    f=>{f.image.apollo.signature='';},
    f=>{f.image.apollo.data=f.image.apollo.data.subarray(4);},
    f=>{f.image.apollo.data[0]=250;},
    f=>{f.image.apollo.data[3]=0;},
    f=>{f.image.apollo.nodes[0].parent=1;},
    f=>{f.image.apollo.nodes[0].id=8;},
    f=>{f.image.apollo.nodes[0].kind='part';},
    f=>{f.image.apollo.nodes[0].label='高楼';},
    f=>{f.image.apollo.nodes[0].needsReview=true;},
    f=>{f.annotations=structuredClone(f.annotations);},
    f=>{f.annotations=example().annotations;},
    f=>{f.annotations=Apollo.guidance(f.report,{1:{name:'树木'}});},
    f=>{f.annotations.detail={};},
    f=>{f.annotations.regions[0].review=true;},
    f=>{f.annotations.regions[0].confidence=.55;},
    f=>{f.annotations=undefined;}
  ];
  for(const apply of mutations){
    const f=example();
    apply(f);
    assert.deepEqual(estimate(trial,f),estimate(baseline,f),String(apply));
    assert.deepEqual(surface(trial,f),surface(baseline,f),String(apply));
  }
  const scarce=example({count:22});
  assert.deepEqual(surface(trial,scarce),surface(baseline,scarce));
  const landscape=example();
  landscape.annotations.regions=landscape.annotations.regions.filter(n=>n.kind!=='person');
  assert.deepEqual(surface(trial,landscape),surface(baseline,landscape));
});
