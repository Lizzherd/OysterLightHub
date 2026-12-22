'use strict';
const test=require('node:test'),assert=require('node:assert/strict');
const {readFileSync}=require('node:fs'),path=require('node:path');
const P=require('../paint'),png=require('../lib/png');
const demo=require('../assets/example.json');
function solid(w=100,h=100,v=128){
  const data=new Uint8ClampedArray(w*h*4).fill(v);
  for(let i=3;i<data.length;i+=4)data[i]=255;
  return {width:w,height:h,data};
}
const point=(x,y)=>({x,y});
const area=(points,shape='polygon',op='paint',radius=0,feather=0,flow=100)=>({points,shape,op,radius,feather,flow});
const fill=area([point(-100,-100),point(1100,-100),point(1100,1100),point(-100,1100)]);
const layer={name:'柔光测试',purpose:'平面',opacity:100,source:0,regions:[fill],visible:true,color:'#ff0000',blend:'normal',tones:'all'};
const check=l=>P.validate({summary:'测试',layers:[l]});
test('validated plans are copied, cleaned, normalized and repeatable',()=>{
  const plan=P.validate(demo.plan);
  assert.equal(plan.layers.length,7);assert.deepEqual(P.validate(plan),plan);
  assert.notEqual(plan.layers[0],demo.plan.layers[0]);
  const l=check({...layer,unused:'skip',name:' 光\n层 ',visible:undefined}).layers[0];
  assert.equal(l.name,'光 层');assert.equal(l.color,'#FF0000');
  assert.equal(l.visible,true);assert.ok(!Object.hasOwn(l,'unused'));
  assert.equal(P.schema.additionalProperties,false);
  assert.deepEqual(P.schema.properties.layers.items.required,Object.keys(P.schema.properties.layers.items.properties));
});
test('invalid parameters and drawings beyond the editing limits are refused',()=>{
  for(const change of [{color:['#abcdef']},{color:'bad'},{opacity:101},{opacity:NaN},{source:0.5},{source:9},{blend:'toString'},
    {tones:'none'},{visible:1},{regions:[]},{regions:[area([point(0,0)])]},
    {regions:[area([point(0,0),point(1,Infinity)],'ellipse')]},{regions:[{...fill,flow:101}]},
    {regions:[{...fill,feather:-1}]},{regions:[{...fill,radius:Infinity}]},{regions:[{...fill,op:'unknown'}]}]){
    assert.throws(()=>check({...layer,...change}));
  }
  const many=Array(18).fill(area(Array(256).fill(point(500,500)),'stroke'));
  const limit=check({...layer,regions:many});
  assert.equal(P.remaining(limit).points,0);
  assert.throws(()=>check({...layer,regions:many.concat(fill)}),/复杂/);
  assert.throws(()=>P.validate({layers:Array(13).fill(layer)}),/12/);
});
test('closed polygons, clipped off-frame points and eye protection',()=>{
  const triangle=area([point(100,100),point(900,100),point(100,900)]);
  const cut=area([point(200,200),point(400,400)],'ellipse','erase');
  const img=solid(),mask=P.mask({...layer,regions:[triangle,cut]},img);
  assert.equal(mask[1515],255);assert.equal(mask[3030],0);
  assert.equal(mask[8989],0);assert.equal(mask[7030],0);
  assert.equal(mask[6600+20],255);
  assert.ok(P.mask(layer,img).every(x=>x===255));
  const reverse=P.mask({...layer,regions:[{...triangle,points:triangle.points.slice().reverse()},cut]},img);
  assert.deepEqual(reverse,mask);
});
test('round strokes use the short side, respect flow once at joints and accumulate by region',()=>{
  const img=solid(200,100),p=point(500,500);
  const a=area([p,p,p],'stroke','paint',100,20,50);
  const mask=P.mask({...layer,regions:[a]},img);
  assert.equal(mask[10100],128);assert.equal(mask[10100+7],128);assert.equal(mask[10100+7*200],128);
  assert.equal(mask[10100+15],0);assert.ok(mask[10100+9]>0&&mask[10100+9]<128);
  assert.equal(P.mask({...layer,regions:[a,a]},img)[10100],191);
  assert.equal(P.mask({...layer,regions:[a,{...a,op:'erase',flow:100}]},img)[10100],0);
});
test('tone ranges, source alpha, and selection intersection are independent',()=>{
  const img=solid(50,50);
  const mask=tones=>P.mask({...layer,tones},img);
  img.data.set([0,0,0,255,128,128,128,255,255,255,255,255,80,80,80,0],0);
  assert.deepEqual([...mask('lights').slice(0,4)].map(v=>v>0),[false,true,true,false]);
  assert.equal(mask('mids')[0],0);assert.equal(mask('mids')[1],255);assert.equal(mask('mids')[2],0);
  assert.equal(mask('shadows')[2],0);assert.equal(mask('shadows')[0],255);
  const sel=new Uint8Array(2500);sel[3]=255;
  assert.ok(!P.hasCoverage(mask('all'),sel));sel[2]=100;
  assert.ok(P.hasCoverage(mask('all'),sel));assert.equal(P.mask(layer,img,sel)[2],100);
});
test('composite obeys stack order, visibility, opacity and pass-through group opacity',()=>{
  const img=solid(2,1,100),m=new Uint8Array([255,255]),clip=new Uint8Array([0,255]);
  const blue={...layer,color:'#0000ff'},invisible={...blue,visible:false};
  assert.deepEqual([...P.composite(img,[layer,blue],[m,m],100,clip)],[100,100,100,255,0,0,255,255]);
  assert.deepEqual([...P.composite(img,[layer,invisible],[m,m],50).slice(0,4)],[178,50,50,255]);
  assert.deepEqual(P.composite(img,[blue],[m],0),img.data);
  const value=(blend,color)=>P.composite(img,[{...layer,blend,color}],[m])[0];
  assert.equal(value('multiply','#000000'),0);assert.equal(value('screen','#ffffff'),255);
  assert.equal(value('linearDodge','#808080'),228);assert.equal(value('softlight','#808080'),100);
});
test('PNG transport preserves pixels and uses only alpha for masks',()=>{
  const img=solid(2,1);img.data.set([1,2,3,128,254,253,252,255]);
  const bytes=png.encode(img);
  assert.deepEqual(png.decode(bytes),img);
  assert.deepEqual([...png.decode(png.encode(img,new Uint8Array([0,136]))).data],[255,255,255,0,255,255,255,136]);
  bytes[46]^=1;assert.throws(()=>png.decode(bytes),/PNG/);
  const sample=png.decode(readFileSync(path.join(__dirname,'../assets/studio.png')));
  assert.equal(sample.width,1600);assert.equal(sample.height,1240);
  const stripped=png.encode(sample);
  const chunks=[];
  for(let i=8;i+12<=stripped.length;i+=12+stripped.readUInt32BE(i))chunks.push(stripped.toString('ascii',i+4,i+8));
  assert.deepEqual(chunks,['IHDR','IDAT','IEND']);
});
