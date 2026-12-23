'use strict';
const test=require('node:test'),assert=require('node:assert/strict');
const S=require('../lib/sif');
const P=require('../lib/portrait');
const release=require('../assets/sif-model.json');
const branch=require('../assets/portrait-model.json').light;

function photo(side=240,channels=4){
  const data=new Uint8ClampedArray(side*side*channels);
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const i=(y*side+x)*channels;
    data[i]=28+x*.61+y*.23;data[i+1]=20+x*.45+y*.29;data[i+2]=48+x*.51+y*.16;
    if(channels===4)data[i+3]=255;
  }
  return {width:side,height:side,data};
}
const subject={x:78,y:40,w:84,h:106,score:.94,width:240,height:240,
  points:[[100,85],[140,85],[120,105],[107,123],[133,123]]};
const {hypot}=Math;

// Rebuild labels independently in image coordinates following extract.py.
// Poison every raw pixel used by target patches. The production features,
// including the far grid, must remain identical for fixed face geometry.
function labelPixels(img,f){
  const [l,r,,c,d]=f.points,dx=r[0]-l[0],dy=r[1]-l[1];
  const distance=hypot(dx,dy),ux=dx/distance,uy=dy/distance;
  const mx=(l[0]+r[0])/2,my=(l[1]+r[1])/2;
  const span=((c[1]+d[1])/2-my)*ux-((c[0]+d[0])/2-mx)*uy;
  let count=0;
  function patch(x,y,radius){
    const size=Math.max(2,radius);
    for(let j=Math.max(0,Math.floor(y-size));j<Math.min(img.height,y+size);j++)
      for(let i=Math.max(0,Math.floor(x-size));i<Math.min(img.width,x+size);i++){
        if((i+.5-x)**2+(j+.5-y)**2>size*size)continue;
        const k=4*(j*img.width+i);
        img.data[k]^=255;img.data[k+1]^=255;img.data[k+2]^=255;
        count++;
      }
  }
  for(const [point,sgn] of [[l,1],[r,-1]]){
    patch(...point,distance*.15);
    patch(point[0]-uy*span*.52+sgn*ux*distance*.045,
          point[1]+ux*span*.52+sgn*uy*distance*.045,distance*.135);
    for(const a of [-.8,-.3,.2,.7,1.2]){
      patch(mx-sgn*ux*f.w*.58-uy*span*a,my-sgn*uy*f.w*.58+ux*span*a,.12*f.w);
    }
  }
  assert.ok(count>100);
}

test('Sif estimates do not sample the eight labels, including rotated and small faces',()=>{
  for(const size of [.55,1,1.38])for(const angle of [0,-.39,.29]){
    const img=photo(),u=Math.cos(angle),v=Math.sin(angle),w=84*size,h=106*size;
    const f={...subject,x:120-w/2,y:85-45*size,w,h,
      points:subject.points.map(([a,b])=>[120+size*(u*(a-120)-v*(b-85)),85+size*(u*(b-85)+v*(a-120))])};
    const x=S.features(img,f);
    assert.equal(x?.length,S.names.length);
    labelPixels(img,f);
    assert.deepEqual(S.features(img,f),x);
  }
});

test('Sif rejects missing, second-image, profile, partial and untrusted landmarks',()=>{
  const img=photo(),base=P.guidance(img);
  assert.ok(base);
  for(const f of [null,{}, {...subject,width:241},{...subject,h:0},{...subject,x:-30},
    {...subject,score:.74},{...subject,w:33},{...subject,points:[]},
    {...subject,points:[[100,85],[140,85],[145,101],[107,123],[133,123]]},
    {...subject,points:[[100,85],[100,86],[120,105],[107,123],[133,123]]}]){
    assert.equal(S.inspect(img,f,base),null);
  }
  assert.equal(S.inspect(img,subject,null),null);
  assert.equal(S.inspect(img,subject,{...base,version:'unknown'}),null);
  assert.equal(S.features({...img,data:new Uint8Array(12)},subject),null);
  assert.equal(S.features({...img,data:new Uint8Array(img.data.length)},subject),null);
});

test('Sif uses the same feature layout for RGB training images and the RGBA editor',()=>{
  assert.deepEqual(S.features(photo(),subject),S.features(photo(240,3),subject));
  assert.equal(S.names.length,new Set(S.names).size);
  assert.deepEqual(S.targets,branch.targets);
  assert.deepEqual(S.names,release.features);
});

test('A valid Sif reading preserves the base, includes intervals and omits landmark data',()=>{
  const img=photo(),base=P.guidance(img),copy=structuredClone(base);
  const output=S.inspect(img,subject,base);
  assert.ok(output);
  assert.deepEqual(base,copy);
  assert.deepEqual(output.bands,base.bands);
  assert.equal(output.sif.version,release.version);
  assert.deepEqual(output.cheekDifference,output.faceReferences[0].reference);
  assert.deepEqual(output.edgeRange,output.faceReferences[1].reference);
  assert.equal(output.faceReferences.length,5);
  assert.ok(output.faceReferences.some(r=>r.basis==='邻域估计'));
  assert.doesNotMatch(JSON.stringify(output.sif),/points|landmark|width|height|quality|faceX|faceY/);
  for(const [key,t]of Object.entries(output.sif.bands)){
    const [lo,hi]=release.limits[S.targets.indexOf(key)];
    assert.ok(t.every(Number.isFinite));
    assert.ok(t[0]>=lo&&t[0]<=t[1]&&t[1]<=t[2]&&t[2]<=hi);
  }
});

test('Malformed or incompatible model data cannot change the fallback path',()=>{
  const x=S.features(photo(),subject);
  assert.ok(S.compile(release)(x));
  assert.equal(S.compile(release)([]),null);
  assert.equal(S.compile(release)([...x.slice(1),NaN]),null);
  for(const model of [null,{}, {...release,version:'0'}, {...release,protocol:'unknown'},
    {...release,heads:[]},{...release,limits:[]},{...release,targets:[...S.targets].reverse()}]){
    assert.equal(S.compile(model),null);
  }
  const cyclic=structuredClone(release);
  cyclic.heads.find(Boolean)[0].trees[0]=[[0,5,0,0]];
  assert.equal(S.compile(cyclic),null);
});

test('Enabling local face geometry is optional and never mutates portrait guidance',()=>{
  const img=photo(),original=P.guidance(img);
  img.apollo={sifFace:subject};
  const on=P.guidance(img),off=P.guidance(img,'',null,false);
  assert.equal(on.sif.version,release.version);
  assert.equal(off.sif,undefined);
  assert.deepEqual(off.faceReferences,original.faceReferences);
  assert.equal(on.version,branch.version||'1.2.0');
  assert.doesNotMatch(JSON.stringify(on),/sifFace|landmarks|points|faceX|faceY/);
});

test('The checked-in evaluation was performed with the shipped numerical model',()=>{
  const {createHash}=require('node:crypto'),fs=require('node:fs');
  const report=require('../training/sif-validation.json');
  const domain=require('../training/sif-domains.json');
  const digest=createHash('sha256').update(fs.readFileSync(require.resolve('../assets/sif-model.json'))).digest('hex');
  assert.equal(report.modelDigest,digest);
  assert.equal(domain.modelDigest,digest);
  assert.equal(report.version,S.version);
  assert.equal(report.audit.groupOverlap,0);
  assert.equal(report.audit.duplicateImages,0);
  assert.equal(report.validationPassed,true);
  assert.ok(report.nodeParity.maxError<1e-6);
  assert.equal(report.nodeParity.images,report.audit.images);
  assert.ok(report.blind.images>0);
  assert.ok(report.blind.meanReductionVsPreviousPct>0);
  assert.ok(report.test.meanReductionVsPreviousPct>0);
});
