'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {createRequire}=require('node:module');
const fs=require('node:fs');
const path=require('node:path');
const Thor=require('../lib/thor');
const Portrait=require('../lib/portrait');
const Conditional=require('../lib/surface-conditional');
const support=require('../assets/thor-support.json');
const model=require('../assets/thor.json');
const report=require('../training/thor-validation.json');

function example(t=0){
  const width=48,height=48,data=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const v=48+Math.floor(x*13/6)+Math.floor(y*7/8)+22*((Math.floor(x/9)+Math.floor(y/11))%2)+(x*43+y*29+t*17)%25;
    data.set([v+(x*3+y+t)%39-19,v-13+(y*2+x%4)%20,v+y%7-x%17,255],4*(y*width+x));
  }
  return {width,height,data};
}

test('Thor release data agree, validation gates passed, new authors isolated',()=>{
  assert.ok(Thor.summary.available);
  assert.equal(Thor.summary.version,'1.3.1');
  assert.equal(Thor.summary.version,report.version);
  assert.equal(Thor.summary.fallbackVersion,Conditional.summary.version);
  assert.equal(Thor.summary.version,model.version);
  assert.equal(support.used,Thor.summary.regions);
  assert.equal(support.eligibleBeforeClassFilter,report.selectedTrain.regions);
  assert.equal(report.stage,'evaluated');
  assert.equal(report.candidates[model.version].accepted,true);
  assert.ok(Object.values(report.expanded.checks).every(Boolean));
  assert.equal(report.blindAudit.overlappingGroups,0);
  assert.equal(report.blindAudit.overlappingWorks,0);
  assert.equal(report.blindAudit.collisions,0);
  assert.equal(report.folds.reduce((s,f)=>s+f.regions,0),12827);
  assert.equal(report.expanded.folds.reduce((s,f)=>s+f.regions,0),support.used);
  assert.ok(report.blind.metrics.pairedIntervalPct[0]>0);
  assert.doesNotMatch(JSON.stringify([model,report,support]),/https?:|\.jpg|\.png|bytesHash|"(?:author|work|file|id)"/);
});

test('independent Python fixture matches every additional statistic and all 15 quantiles',()=>{
  const img=example(),prepared=Thor.prepare(img);
  assert.deepEqual(Thor.grid(img),[138.5265,41.5168,21.055,34.106,32.9117,9.7395,10.0087,0.0061,
    0.0957,1.4154,-40.7778,4.5195,1.6667,1.0508,1.7807,1.6037,-2.6029,12.2052,16.6435,
    1.6571,-.0359,-.0039,-.0482,.0065]);
  const expected=[[-22.64979,-7.589325,7.479073],[15.06192,30.891077,51.869292],
    [19.588594,33.81357,51.91013],[-2.283862,.998237,4.397905],[-20.862666,-2.134153,16.895193]];
  const result=Thor.inspect(prepared,'wall');
  assert.equal(result.version,model.version);
  for(const [i,q] of Object.values(result.bands).entries()){
    assert.ok(q.every((n,j)=>Math.abs(n-expected[i][j])<.000001));
  }
});

test('all 24 classes yield ordered and finite intervals on supported image grids',()=>{
  assert.equal(Thor.summary.classes,24);
  for(const seed of [0,1,2]){
    const img=example(seed);
    const first=Thor.prepare(img),second=Thor.prepare(img,Portrait.observe(img).scene);
    assert.deepEqual(first,second);
    for(const k of Object.keys(support.regions)){
      const r=Thor.inspect(first,k);
      assert.equal(r.basis,'conditional');
      assert.equal(r.regions,support.regions[k]);
      assert.equal(r.version,model.version);
      assert.deepEqual(Object.keys(r.bands),model.targets);
      Object.values(r.bands).forEach((v,j)=>{
        const [a,b,c]=v,[lo,hi]=model.limits[j];
        assert.ok(v.every(Number.isFinite)&&lo<=a&&a<=b&&b<=c&&c<=hi);
      });
    }
    for(const key of ['unknown','__proto__','constructor','metal',1,null,[]]){
      assert.equal(Thor.inspect(first,key),null);
    }
  }
});

test('flat, undersized and transparent images retain original safe fallbacks',()=>{
  const img=example();
  const scene=Portrait.observe(img).scene;
  assert.deepEqual(Thor.inspect(Thor.prepare(null,scene),'tree'),Conditional.inspect(scene,'tree'));
  const omitted=Thor.prepare(null);
  assert.equal(Thor.inspect(omitted,'wall').basis,'class');
  const tiny={width:1,height:1,data:new Uint8ClampedArray(4)};
  const flat={...img,data:img.data.map(()=>255)};
  img.data[3]=0;
  for(const sample of [tiny,flat,img]){
    const result=Thor.inspect(Thor.prepare(sample),'tree');
    assert.equal(result.basis,'class');
    assert.deepEqual(result,Conditional.inspect(Portrait.observe(sample)?.scene,'tree'));
  }
  const bad={scene,vector:Array(35).fill(NaN)};
  assert.deepEqual(Thor.inspect(bad,'wall'),Conditional.inspect(scene,'wall'));
});

test('optional weight errors revert to 1.0.0 without changing application files',()=>{
  const file=require.resolve('../lib/thor');
  const code=fs.readFileSync(file,'utf8');
  const original=createRequire(file);
  const valid=Thor.prepare(example()).scene;
  function alternate(replacement,rehash){
    const exports={};
    const readFileSync=p=>{
      if(p.endsWith('thor-support.json')){
        const hash=rehash?createHash('sha256').update(replacement).digest('hex'):support.sha256;
        return JSON.stringify({...support,sha256:hash});
      }
      if(replacement===null)throw Object.assign(Error('Unavailable'),{code:'ENOENT'});
      return Buffer.from(replacement);
    };
    new Function('require','module','__dirname',code)(
      id=>id==='node:fs'?{readFileSync}:original(id),exports,path.dirname(file));
    return exports.exports;
  }
  for(const [raw,rehash]of [[null,false],['{}',false],['{',true],
    [JSON.stringify({...model,version:'broken'}),true],
    [JSON.stringify({...model,terms:model.terms.slice(1)}),true],
    [JSON.stringify({...model,classes:{}}),true]]){
    const other=alternate(raw,rehash);
    assert.equal(other.summary.available,false);
    assert.deepEqual(other.inspect(other.prepare(example(),valid),'floor'),Conditional.inspect(valid,'floor'));
  }
});

test('audit measures only the four observable landscape quantities',()=>{
  const {openImages:o,parity}=report;
  assert.equal(report.modelDigest,report.candidates[model.version].digest);
  assert.equal(support.sha256,createHash('sha256')
    .update(fs.readFileSync(require.resolve('../assets/thor.json'))).digest('hex'));
  assert.equal(parity.gridFeaturesExact,true);
  assert.equal(parity.images,report.blindAudit.images);
  assert.ok(parity.maxAbsoluteError<1e-10);
  assert.equal(o.auditOnly,true);
  assert.equal(o.version,model.version);
  assert.deepEqual(o.targets,model.targets.slice(0,4));
  assert.ok(o.downloaded<=o.requested&&o.valid<=o.downloaded);
  const total=t=>Object.values(t).reduce((a,b)=>a+b,0);
  assert.equal(total(o.maskBackend),o.valid);
  assert.equal(total(o.groupsBySearch),o.valid);
  assert.equal(o.valid-total(o.skipped),o.actual.groups);
  assert.equal(o.actual.regions,o.metrics.regions);
  assert.equal(Object.values(o.metrics.classes).reduce((s,row)=>s+row.regions,0),o.metrics.supported);
  for(const row of [o.metrics,o.metrics.watch]){
    assert.equal(row.coverage.length,4);
    assert.equal(row.newMAE.length,4);
    assert.equal(row.conditionalMAE.length,4);
  }
});
