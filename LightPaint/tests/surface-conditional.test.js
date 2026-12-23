'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const Portrait=require('../lib/portrait');
const Conditional=require('../lib/surface-conditional');
const Thor=require('../lib/thor');
const base=require('../assets/surface-model.json');
const model=require('../assets/surface-conditional.json');
const report=require('../training/surface-candidate-validation.json');
const fixtures=report.syntheticChecks;

test('conditional background release matches the frozen, validated feature contract',()=>{
  assert.ok(Conditional.summary.available);
  assert.equal(report.stage,'evaluated');
  assert.equal(report.validationPassed,true);
  assert.equal(report.version,model.version);
  assert.equal(Conditional.summary.version,model.version);
  assert.equal(Conditional.summary.classes,Object.keys(base.background.classes).length);
  assert.equal(model.compatible.portraitVersion,Portrait.summary.version);
  assert.equal(model.compatible.surfaceVersion,base.version);
  assert.deepEqual(report.compatible,model.compatible);
  assert.deepEqual(model.targets,report.background.targets);
  assert.deepEqual(model.targets,base.background.features);
  const v=report.background.validation;
  assert.ok(v.meanReductionVsV1Pct>=report.policy.minimumMeanImprovementPct);
  assert.ok(v.reductionVsV1Pct.every(r=>r>=report.policy.minimumPerTargetPct));
  assert.doesNotMatch(JSON.stringify([model,report]),/https?:|\.jpg|\.png|bytesHash|"(?:author|work|file|id)"/);
});

test('browser-readable features give the same quantiles as frozen Python for all synthetic examples',()=>{
  assert.ok(fixtures.length>=4);
  for(const {scene,label,expected} of fixtures){
    const result=Conditional.inspect(scene,label);
    assert.equal(result.basis,'conditional');
    assert.deepEqual(result.bands,Conditional.predict(scene,label));
    model.targets.forEach((name,j)=>{
      result.bands[name].forEach((n,k)=>assert.ok(Math.abs(n-expected[j][k])<1e-6,name));
    });
    // Keep the two whole-frame medians out of the feature transform.
    const alternate=scene.slice();
    alternate[2]=scene[1];
    alternate[10]=200;
    assert.deepEqual(Conditional.predict(alternate,label),result.bands);
  }
});

function sample(){
  const image={width:480,height:318,data:new Uint8ClampedArray(480*318*4)};
  for(let y=0;y<image.height;y++)for(let x=0;x<image.width;x++){
    const tone=15+Math.floor(156*x/image.width+40*y/image.height);
    image.data.set([tone+x%14,tone,tone+y%28,255],4*(y*image.width+x));
  }
  return image;
}

test('actual Portrait.observe output drives ordered, finite intervals in every supported class',()=>{
  const {scene}=Portrait.observe(sample());
  for(const label of Object.keys(base.background.classes)){
    const detail=Conditional.inspect(scene,label);
    assert.equal(detail.basis,'conditional');
    assert.deepEqual(Object.keys(detail.bands),model.targets);
    model.targets.forEach((name,j)=>{
      const [a,b,c]=detail.bands[name],[lo,hi]=model.limits[j];
      assert.ok(lo<=a&&a<=b&&b<=c&&c<=hi);
    });
  }
  assert.notDeepEqual(Conditional.predict(scene,'floor'),Conditional.predict(scene,'wall'));
  assert.notDeepEqual(Conditional.predict(scene,'wall'),Conditional.predict(fixtures[0].scene,'wall'));
});

test('missing, invalid, transparent, flat or outlying inputs use a clean class prior',()=>{
  const raw=structuredClone(base.background.classes.wall.bands);
  const blank={width:48,height:48,data:new Uint8ClampedArray(48*48*4)};
  const sparse=fixtures[0].scene.slice();
  delete sparse[13];
  for(const scene of [null,undefined,[],{},sparse,Array(14).fill(NaN),Array(14).fill(0),
    [0,0,0,0,255,255,255,0,255,255,255,255,255,510],Portrait.observe(blank)?.scene]){
    const out=Conditional.inspect(scene,'wall');
    assert.equal(out.basis,'class');
    assert.deepEqual(out.bands,raw);
    out.bands.relativeLuma[0]=Infinity;
    assert.deepEqual(Conditional.predict(scene,'wall'),raw);
  }
  for(const key of ['constructor','__proto__','missing',null,4,{},'metal','fabric']){
    assert.equal(Conditional.predict(fixtures[0].scene,key),null);
  }
});

test('Apollo scene background and material evidence stay separate through fallback',()=>{
  const S=require('../lib/surfaces');
  const img=sample(),scene=Portrait.observe(img).scene;
  const person={kind:'person',name:'人物 1',id:1,coverage:21,confidence:.93,review:false};
  const obj={kind:'scene',name:'墙面 1',id:2,coverage:17,confidence:.92,review:false,material:['metal']};
  const regions=[person,obj];
  const round=a=>a.map(v=>Math.round(v*10)/10);
  const active=S.guidance(img,{regions},'portrait');
  const names=Object.fromEntries(require('../assets/yggdrasil-branches.json').map(row=>[row.key,row.name]));
  assert.deepEqual(active.modules,[names.background,names.materials]);
  assert.equal(active.background.length,1);
  const result=active.background[0];
  const reference=Thor.inspect(Thor.prepare(img,scene),'wall');
  assert.equal(result.conditionalVersion,reference.version);
  for(const [key,b] of Object.entries(reference.bands)){
    assert.deepEqual(result.bands[key],round(b));
  }
  assert.deepEqual(active.materials[0].bands.directionRange,
    round(base.materials.classes.metal.bands.directionRange));
  const noHuman=S.guidance(img,{regions:[obj]},'portrait');
  assert.equal(noHuman.background[0].conditionalVersion,undefined);
  assert.equal(noHuman.background[0].bands.vsPerson,undefined);
  assert.deepEqual(noHuman.background[0].bands.relativeLuma,round(base.background.classes.wall.bands.relativeLuma));
  assert.deepEqual(noHuman.materials,active.materials);
  for(const weak of [{confidence:.40},{coverage:1.4},{review:true}]){
    const low=S.guidance(img,{regions:[{...person,...weak},obj]},'portrait');
    assert.equal(low.background[0].conditionalVersion,undefined);
    assert.equal(low.background[0].bands.vsPerson,undefined);
  }
  const materialOnly=S.guidance(img,{regions:[obj]},'product');
  assert.deepEqual(materialOnly.modules,[names.materials]);
  assert.equal(materialOnly.background.length,0);
  assert.deepEqual(materialOnly.materials,active.materials);
  const transparent={...img,data:new Uint8ClampedArray(img.data.length)};
  const staticOnly=S.guidance(transparent,{regions},'portrait');
  assert.equal(staticOnly.background[0].conditionalVersion,undefined);
  assert.deepEqual(staticOnly.background[0].bands.vsPerson,round(base.background.classes.wall.bands.vsPerson));
  assert.deepEqual(staticOnly.materials,active.materials);
  assert.equal(S.guidance(img,{regions:[person,{...obj,review:true}]},'portrait'),null);
  assert.equal(S.guidance(img,{regions:[person,{...obj,name:'灯具',material:[]}]},'portrait'),null);
});

test('supported Apollo labels match the background vocabulary and reject unseen types',()=>{
  const S=require('../lib/surfaces');
  const img=sample(),scene=Portrait.observe(img).scene;
  const person={kind:'person',name:'人物 1',id:1,coverage:21,confidence:.93,review:false};
  function label(name){
    const obj={kind:'scene',name:name+' 2',id:2,coverage:9,confidence:.86,material:[]};
    return S.guidance(img,{regions:[person,obj]},'portrait');
  }
  const aliases={wall:'墙面',building:'建筑',sky:'天空',floor:'地面',tree:'树木',ceiling:'天花板',
    path:'土路',window:'窗户',grass:'草地',earth:'泥地',door:'门',table:'茶几 台面',
    mountain:'山体',plant:'植物',curtain:'窗帘',water:'水面',rock:'岩石',flower:'花卉',
    furniture:'抽屉柜',railing:'扶手',stairs:'梯级',vehicle:'自行车 摩托车 厢型车',mirror:'镜子',pillar:'塔'};
  assert.deepEqual(Object.keys(aliases).sort(),Object.keys(base.background.classes).sort());
  for(const [key,labels] of Object.entries(aliases)){
    for(const title of labels.split(' ')){
      const expected=Thor.inspect(Thor.prepare(img,scene),key).bands.relativeLuma.map(v=>Math.round(v*10)/10);
      assert.deepEqual(label(title).background[0].bands.relativeLuma,expected,title);
    }
  }
  for(const unknown of ['雕塑','飞机','船','座位','喷泉','柜台','跑道'])assert.equal(label(unknown),null);
});

test('incompatible or malformed optional weights fail closed to the class model',()=>{
  const path=require.resolve('../assets/surface-conditional.json');
  const handler=require.resolve('../lib/surface-conditional');
  const original=require.cache[handler];
  const wrongVersion={...model,compatible:{...model.compatible,portraitVersion:'incompatible'}};
  const wrongClass={...model,classes:{...model.classes,wall:[]}};
  try{
    for(const invalid of [wrongVersion,wrongClass,{...model,terms:[]},{...model,scale:Array(10).fill(0)}]){
      require.cache[path].exports=invalid;
      delete require.cache[handler];
      const fallback=require(handler);
      assert.equal(fallback.summary.available,false);
      assert.equal(fallback.summary.version,null);
      const result=fallback.inspect(fixtures[0].scene,'wall');
      assert.equal(result.reason,'incompatibleModel');
      assert.deepEqual(result.bands,base.background.classes.wall.bands);
    }
  }finally{
    require.cache[path].exports=model;
    require.cache[handler]=original;
  }
});
