'use strict';
// This test is also driven by the synthetic Map and tile_fusion fixture from Python.
const assert=require('node:assert/strict');
const {test}=require('node:test');
const Apollo=require('../../Apollo/bridge');
const {Experience}=require('../lib/experience');
const Loki=require('../lib/loki');
const Portrait=require('../lib/portrait');
const png=require('../lib/png');

function picture(offset=0){
  const width=180,height=120,data=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const v=Math.min(255,Math.floor(20+.9*x+.45*y)+offset);
    data.set([v,v,v,255],(y*width+x)*4);
  }
  return {width,height,data};
}

function syntheticReport(){
  const node=(id,name,extra={})=>({id,parent:0,kind:'scene',name,coverage:18,confidence:.91,
    needsReview:false,materials:[],luma:[8,9,10],...extra});
  const material={id:1,key:'plastic',label:'塑料'};
  return {version:'fixture',materials:[material],nodes:[
    node(1,'墙面'),node(2,'天花板'),
    node(3,'墙面 · 塑料',{kind:'surface',parent:1,luma:[82,97,123],coverage:6,
      materials:[{...material,share:1,uncertain:false,conflict:false}]})]};
}

function rounded(bands){
  return Object.fromEntries(Object.entries(bands).map(([k,v])=>[k,v.map(x=>Math.round(10*x)/10)]));
}

async function observe(src,report,edits={}){
  const annotations=Apollo.guidance(report,edits);
  const input={message:'沿着自然光补一点',clip:true,apollo:annotations,references:[]};
  const body={scope:'general',apollo:{edits}};
  const memory=new Experience(null);
  await memory.prepare(input,'fixture',body,src);
  return {annotations,materials:input.experience.surfaceStudy?.materials||[]};
}

async function check(src,report,expected){
  const {annotations,materials}=await observe(src,report);
  const part=annotations.regions.find(n=>n.id===3);
  assert.equal(part.parent,1);
  assert.deepEqual(part.material,['plastic']);
  const scene=Portrait.observe(expected).scene;
  const reference=Loki.inspect(scene,'plastic',part.luma);
  assert.equal(reference.basis,'conditional');
  const item=materials.find(m=>m.id===3);
  assert.ok(item,'Missing material child');
  assert.equal(item.version,reference.version);
  assert.equal(item.directions,20);
  assert.deepEqual(item.bands,rounded(reference.bands));
  const wrong=Loki.inspect(scene,'plastic',report.nodes[0].luma);
  assert.notDeepEqual(item.bands,rounded(wrong.bands),'A child cannot borrow owner luminance');
  return item;
}

async function integration({image,quick,detailed}){
  const pixels=Buffer.from(image,'base64'),overview=png.decode(pixels);
  const native={width:overview.width*2,height:overview.height*2,
    data:new Uint8ClampedArray(overview.width*overview.height*16).fill(255)};
  const worker=new Apollo.Worker({detect:async(bytes,raw)=>{
    assert.deepEqual(bytes,pixels);
    return raw?detailed:quick;
  }});
  const src={pixels,document:{width:native.width,height:native.height},native:{image:native},image:overview};
  try{
    const before=await worker.prepare(src);
    src.image.apollo=before.map;
    const a=await check(src,before.report,overview);
    const after=await worker.prepare(src,native);
    src.image.apollo=after.map;
    assert.equal(after.report.refinement.mode,'global+tiles');
    assert.equal(after.map.native.width,native.width);
    assert.notEqual(before.sourceId,after.sourceId);
    const b=await check(src,after.report,overview);
    assert.notDeepEqual(a.bands,b.bands,'A refined mask must refresh its measured luminance');
    const fallback=await check({pixels},after.report,overview);
    assert.deepEqual(fallback,b);
  }finally{worker.close();}
}

if(process.argv.includes('--apollo-framing-fixture')){
  const payload=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
  integration(payload).then(()=>console.log('Global coordinates and local luminance verified')).catch(e=>{
    console.error(e);process.exitCode=1;
  });
}else{
  test('Loki shares the full overview with Apollo, even if selections and reference previews differ',async()=>{
    const img=picture(),other=picture(38),report=syntheticReport();
    const src={image:img,pixels:png.encode(img),selected:png.encode(other),native:{image:other}};
    const reference=await check(src,report,img);
    const fallback=await check({pixels:src.pixels,selected:src.selected},report,img);
    const changed=await check({image:other,pixels:src.pixels},report,other);
    assert.deepEqual(reference,fallback);
    assert.notDeepEqual(reference.bands,changed.bands);
  });

  test('local candidates under review and vanished children cannot give lighting advice',async()=>{
    const report=syntheticReport(),src={image:picture()};
    const child=report.nodes[2];
    child.needsReview=true;
    child.localCandidate=true;
    assert.equal((await observe(src,report)).materials.length,0);
    const confirmed=await observe(src,report,{3:{name:'塑料装饰'}});
    assert.equal(confirmed.materials[0].directions,20);
    child.coverage=0;
    assert.equal((await observe(src,report,{3:{name:'塑料装饰'}})).materials.length,0);
  });

  test('an invalid global scene cannot be rescued by a bright child mask or local view',async()=>{
    const img=picture(),report=syntheticReport();
    img.data.fill(255);
    const {materials}=await observe({image:img,native:{image:picture()}},report);
    assert.equal(materials[0].directions,25);
    assert.notEqual(materials[0].version,Loki.summary.version);
  });
}
