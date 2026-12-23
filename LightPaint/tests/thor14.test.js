'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {createRequire}=require('node:module');
const fs=require('node:fs');
const path=require('node:path');

const report=require('../training/thor14_validation.json');
const spatial=require('../assets/thor14-spatial.json');
const entry=require.resolve('../lib/thor');
const code=fs.readFileSync(entry,'utf8');
const original=createRequire(entry);

function isolated(switchValue,source){
  const exports={};
  const readFileSync=(p,...params)=>{
    if(!p.endsWith('thor14-spatial.json')||source===undefined)return fs.readFileSync(p,...params);
    if(source===null)throw Object.assign(new Error('Missing test file'),{code:'ENOENT'});
    return source;
  };
  new Function('require','module','__dirname','process',code)(
    id=>id==='node:fs'?{readFileSync}:original(id),exports,path.dirname(entry),
    {env:{OYSTER_THOR_SPATIAL:switchValue}});
  return exports.exports;
}

function frame(){
  const data=new Uint8ClampedArray(48*48*4);
  for(let y=0;y<48;y++)for(let x=0;x<48;x++){
    const v=48+Math.floor(x*13/6)+Math.floor(y*7/8)+22*((Math.floor(x/9)+Math.floor(y/11))%2)+(x*43+y*29)%25;
    data.set([v+(x*3+y)%39-19,v-13+(y*2+x%4)%20,v+y%7-x%17,255],4*(y*48+x));
  }
  return {width:48,height:48,data};
}

test('Thor 1.4 is opt-in and keeps 1.3.1 as its verified parent',()=>{
  for(const v of [undefined,'','no','0','true'])assert.equal(isolated(v).summary.version,'1.3.1');
  const t=isolated('1');
  assert.equal(t.summary.version,spatial.version);
  assert.equal(t.summary.fallbackVersion,'1.3.1');
  assert.equal(t.summary.regions,28812);
  assert.equal(report.eligibleForReview,true);
  assert.equal(report.enabled,false);
  assert.equal(report.decision.name,'guided-1.00');
  const bytes=fs.readFileSync(require.resolve('../assets/thor.json'),'utf8').replace(/\r\n/g,'\n');
  assert.equal(createHash('sha256').update(bytes).digest('hex'),spatial.baseDigest);
  assert.equal(report.audit.portrait.regions,526);
  assert.equal(report.audit.public.regions,3176);
  assert.ok(Object.values(report.audit.checks).every(Boolean));
  assert.doesNotMatch(JSON.stringify([spatial,report]),/https?:|\.jpg|\.png|bytesHash|"(?:author|work|file)"/);
});

test('Thor 1.4 produces the 15 Python reference quantiles without exposing its private grid',()=>{
  const t=isolated('1');
  const context=t.prepare(frame());
  assert.deepEqual(Object.keys(context).sort(),['scene','vector']);
  const expected={
    wall:[[-29.313079,-14.252614,.815784],[31.30782,47.136978,68.115193],
      [26.112762,40.337737,58.434297],[-2.772917,.509183,3.908851],[-20.997538,-2.269026,16.76032]],
    tree:[[-70.791888,-50.151377,-31.90931],[18.281829,31.264436,47.048637],
      [13.961317,25.138294,36.658087],[-4.006814,-.805285,3.800716],[-63.910582,-40.97404,-19.53938]],
    sky:[[-7.885909,10.55755,31.612766],[17.872327,25.767823,36.544093],
      [15.869795,23.416136,34.603203],[-10.445547,-2.224814,3.248322],[1.799622,26.496097,48.133653]],
    railing:[[-36.177279,-10.01516,15.820793],[17.003445,33.099797,48.928893],
      [19.336514,34.997694,55.024492],[-3.807646,1.798227,8.080461],[-26.454668,-1.237975,19.022605]]
  };
  for(const name of spatial.classes){
    const first=t.inspect(context,name);
    assert.equal(first.version,'1.4.0');
    assert.equal(first.regions,spatial.support.portrait.support[name]+spatial.support.ade.support[name]);
    assert.equal(first.portraitRegions,spatial.support.portrait.support[name]);
    assert.deepEqual(t.inspect(context,name),first);
    for(const [i,row] of Object.values(first.bands).entries()){
      assert.ok(row.every(Number.isFinite)&&row[0]<=row[1]&&row[1]<=row[2]);
      if(expected[name])assert.ok(row.every((n,j)=>Math.abs(n-expected[name][i][j])<.0001));
    }
  }
  assert.equal(t.inspect({...context},'wall').version,'1.3.1');
  assert.equal(t.inspect(context,'__proto__'),null);
});

test('missing, modified or unsupported inputs preserve all old fallbacks',()=>{
  const baseline=isolated();
  const img=frame();
  const originalResult=baseline.inspect(baseline.prepare(img),'sky');
  for(const source of [null,'{','{}',JSON.stringify({...spatial,blend:.25})]){
    const t=isolated('1',source);
    assert.equal(t.summary.version,'1.3.1');
    assert.deepEqual(t.inspect(t.prepare(img),'sky'),originalResult);
  }
  const t=isolated('1');
  const transparent=frame();
  transparent.data[3]=0;
  for(const image of [null,transparent,{...img,data:img.data.map(()=>255)}]){
    assert.deepEqual(t.inspect(t.prepare(image),'sky'),baseline.inspect(baseline.prepare(image),'sky'));
  }
});
