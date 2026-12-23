'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const crypto=require('node:crypto');
const Loki=require('../lib/loki');
const Portrait=require('../lib/portrait');
const Surfaces=require('../lib/surfaces');
const base=require('../assets/surface-model.json');
const weights=require('../assets/loki.json');
const report=require('../training/loki-validation.json');

test('integration, external stress and GPU candidates use the same sealed release',()=>{
  const actual=require('../training/loki-apollo.json');
  const stress=require('../training/loki-bonn.json');
  const sha=report.artifactDigests[report.selected];
  assert.equal(actual.modelSha256,sha);
  assert.equal(stress.lockedModel,sha);
  assert.equal(actual.counts.frames,report.audit.test.sourceFrames);
  assert.ok(actual.counts.framesConditional>0&&actual.counts.framesConditional<actual.counts.frames);
  assert.ok(actual.conditional.regions<=actual.counts.conditionalRegions);
  assert.equal(actual.all.regions,actual.counts.scoreable);
  assert.ok(actual.all.gainVsOldPct.every(x=>x>0));
  assert.equal(Object.values(stress.swatches).reduce((a,d)=>a+d.inputs.inputs,0),3630);
  assert.ok(stress.swatches.FLOORTILE.meanGainPct<0);
  for(const g of [require('../training/loki-gpu.json'),require('../training/loki-gpu-scene.json')]){
    assert.equal(g.deployedSha256,sha);
    assert.equal(g.training.trainingRows,report.trainingRows.conditionalInputs);
    assert.equal(g.status,'validationOnly');
    assert.deepEqual(Object.keys(g.audit),['train','validation']);
    assert.equal(g.versusDeployed.checksWithDeployedAsOld.noTargetWorseVsOld,false);
  }
  const mixed=require('../training/loki-hybrid.json');
  assert.deepEqual(Object.keys(mixed.audit),['train']);
  assert.equal(mixed.planSha256,digest('../training/loki-hybrid-plan.json'));
  assert.equal(mixed.chosenWeight,0);
  assert.equal(Object.values(mixed.folds).reduce((n,d)=>n+d.heldOutInputs,0),mixed.eligibleInputs);
  assert.ok(mixed.choices.every(c=>c.checks.orderedBounded&&c.checks.otherTargetsUnchanged&&!c.passed));
  assert.ok(mixed.cost.maxAbsoluteError<1e-7);
});

function digest(name){
  return crypto.createHash('sha256').update(fs.readFileSync(require.resolve(name))).digest('hex');
}
const scene=[10,52,105,145,193,213,100,73,5,18,0,29,62,95];
const luma=[54,139,205];

test('Loki selected a model on the three validation buildings before testing on Everett',()=>{
  assert.equal(Loki.summary.available,true);
  assert.equal(Loki.summary.version,report.selected);
  assert.equal(Loki.summary.classes,19);
  assert.equal(report.artifactDigests[report.selected],digest('../assets/loki.json'));
  assert.equal(report.compatibility.surfaceModelSha256,digest('../assets/surface-model.json'));
  assert.deepEqual(weights.targets,report.targets);
  for(const [split,count,groups] of [['train',822,8],['validation',163,3],['test',30,1]]){
    const s=report.audit[split];
    assert.deepEqual([s.scenes,s.buildings,s.sourceFrames,s.targetFrames],[count,groups,5*count,20*count]);
  }
  const v=report.validation[report.selected];
  assert.equal(v.passed,true);
  assert.ok(Object.values(v.checks).every(Boolean));
  assert.ok(v.meanGainVsOldPct>=3&&v.meanGainVsRecomputedPct>=3);
  assert.ok(v.gainVsOldPct.every(g=>g>=0));
  assert.ok(Object.values(v.gainByBuildingVsOldPct).every(g=>g>0));
  assert.ok(v.meanPinballGainVsOldPct>=0&&v.meanPinballGainVsRecomputedPct>=0);
  assert.equal(Object.values(report.javascript.mask).reduce((a,b)=>a+b,0),28300);
  assert.ok(report.javascript.maxAbsoluteError<1e-7);
  assert.doesNotMatch(JSON.stringify([weights,report]),/https?:|\.jpg|\.png|"hashes"|"author"/);
});

test('all three quantiles match the locked Python estimates on synthetic inputs',()=>{
  for(const row of report.syntheticChecks){
    const result=Loki.inspect(row.scene,row.label,row.luma);
    assert.equal(result.basis,'conditional');
    assert.equal(result.version,report.selected);
    assert.equal(Object.keys(result.bands).length,5);
    for(const [i,key]of weights.targets.entries()){
      for(let j=0;j<3;j++)assert.ok(Math.abs(result.bands[key][j]-row.bands[i][j])<1e-7);
    }
  }
});

test('Loki follows the actual Portrait.observe grid and Apollo quantiles, including dark and bright limits',()=>{
  const img={width:124,height:92,data:new Uint8ClampedArray(124*92*4)};
  for(let i=0;i<img.width*img.height;i++){
    const v=20+(i%206);
    img.data.set([v+12,v,v+3,255],4*i);
  }
  const imageScene=Portrait.observe(img).scene;
  for(const key of Object.keys(base.materials.classes)){
    for(const tone of [[0,0,0],[255,255,255],[1,112,231],luma]){
      const r=Loki.inspect(imageScene,key,tone);
      assert.equal(r.basis,'conditional');
      for(const [i,metric]of weights.targets.entries()){
        const a=r.bands[metric];
        assert.equal(a.length,3);
        for(const [j,v]of a.entries()){
          assert.ok(Number.isFinite(v)&&v>=0&&v<=weights.limits[i]);
          if(j)assert.ok(v>=a[j-1]);
          if(metric==='directionRangeTail')assert.ok(v>=r.bands.directionRange[j]);
        }
      }
    }
  }
  assert.notDeepEqual(Loki.inspect(scene,'metal',[12,24,36]),Loki.inspect(scene,'metal',[129,176,249]));
});

test('missing measurements, invalid scenes and incompatible material keys fail safely',()=>{
  const prior=base.materials.classes.fabric.bands;
  for(const key of ['',null,'stone','constructor','toString','__proto__',{},0])
    assert.equal(Loki.inspect(scene,key,luma),null);
  for(const q of [null,[],Array(14).fill(40),[...scene.slice(0,13),Infinity],[30,5,...scene.slice(2)],
    [0,5,8,22,50,66,...scene.slice(6)],Array(14),{length:14}]){
    const result=Loki.inspect(q,'fabric',luma);
    assert.equal(result.basis,'class');
    assert.deepEqual(result.bands,prior);
  }
  for(const bad of [null,[],[1],[0,1,2,3],[80,153,21],[0,8,NaN],[-1,25,47],[30,105,256],Array(3)]){
    const result=Loki.inspect(scene,'fabric',bad);
    assert.equal(result.reason,'unsupportedInput');
    assert.deepEqual(result.bands,prior);
    result.bands.medianLuma[1]=-1;
    assert.ok(prior.medianLuma[1]>=0);
  }
});

test('malformed numeric trees and incompatible versions cannot reach the predictor',()=>{
  const path=require.resolve('../lib/loki');
  const asset=require.resolve('../assets/loki.json');
  const before=require.cache[path];
  const cached=require.cache[asset].exports;
  try{
    for(const damage of [
      m=>{m.version='unknown';},
      m=>{m.labels.pop();},
      m=>{m.weights.models[0][0].trees[0][0]=[0,50,0,0];},
      m=>{m.weights.models[0][0].trees[1][0]=[50,10,1,2];},
      m=>{m.weights.models[1][0].start=NaN;}
    ]){
      const copy=structuredClone(cached);
      damage(copy);
      require.cache[asset].exports=copy;
      delete require.cache[path];
      const isolated=require('../lib/loki');
      assert.equal(isolated.summary.available,false);
      assert.equal(isolated.inspect(scene,'glass',luma).reason,'incompatibleModel');
    }
  }finally{
    require.cache[asset].exports=cached;
    require.cache[path]=before;
  }
});

test('only a trusted indoor background invokes Loki 1.2, excluding parts, exterior views and full-frame samples',()=>{
  const img={width:96,height:96,data:new Uint8ClampedArray(96*96*4)};
  for(let i=0;i<96*96;i++){const c=24+i%194;img.data.set([c,c,c,255],4*i);}
  const node=(id,name,extra={})=>({id,name,parent:0,coverage:15,confidence:.84,kind:'scene',
    material:[],review:false,luma,...extra});
  const wall=node(1,'墙面'),ceiling=node(2,'天花板'),label='metal';
  const patch=node(3,'画框',{material:[label]});
  const get=(n,others=[ceiling,wall])=>Surfaces.guidance(img,{regions:[...others,n]},'general')?.materials[0];
  const yes=get(patch);
  assert.equal(yes.directions,20);
  assert.equal(yes.version,Loki.summary.version);
  assert.equal(get({...patch,parent:1,kind:'surface'}).version,Loki.summary.version);
  for(const row of [get(patch,[]),get(patch,[wall]),get({...patch,kind:'part',parent:1}),
    get({...patch,coverage:80}),get({...patch,confidence:.57}),get({...patch,luma:null}),
    get(patch,[ceiling,wall,node(4,'天空')])]){
    assert.equal(row.directions,25);
    assert.equal(row.version,base.version);
  }
  assert.equal(get({...patch,review:true}),undefined);
});
