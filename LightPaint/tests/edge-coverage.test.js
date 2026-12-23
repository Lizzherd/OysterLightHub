'use strict';
const {test}=require('node:test'),assert=require('node:assert/strict');
const P=require('../paint'),N=require('../lib/native');
const signature='e'.repeat(64);
function scene(w=416,h=384){
  const data=new Uint8ClampedArray(w*h*4);
  const raw=new Uint8ClampedArray(w*h*4);
  for(let i=0;i<w*h;i++){
    const x=i%w,y=i/w|0;
    data.set([128,106+y%5,81,255],4*i);
    let part=2;
    if(x>369||x<37)part=3;
    if(x>=290&&x<310&&y<280)part=4;
    if(x>=196&&x<208&&y>=187&&y<194)part=0;
    raw.set([1,part,17,255],4*i);
  }
  const nodes=[{id:1,kind:'person'},...[2,3,4].map(id=>({id,kind:'part',parent:1}))];
  const img={width:w,height:h,data,apollo:{signature,nodes,data:raw}};
  const layer={name:'肤色',color:'#FFFADB',source:1,opacity:70,blend:'normal',tones:'all',
    regions:[{shape:'polygon',op:'paint',radius:0,flow:100,feather:0,
      points:[[-50,-50],[1050,-50],[1050,1050],[-50,1050]].map(([x,y])=>({x,y}))}],
    areas:{targets:[2],protect:[4],signature,protectFeather:12,targetFeather:17,fillGaps:true}};
  const ix=(x=200,y=191)=>y*w+x;
  return {img,raw,layer,ix};
}
test('Feathering a target keeps the union interior intact and cannot paint its neighbors',()=>{
  const {img,layer,ix}=scene();
  const gate=P.areaGate(layer,img);
  assert.equal(gate[ix(36)],0);
  assert.ok(gate[ix(37)]>0&&gate[ix(37)]<gate[ix(40)]&&gate[ix(40)]<gate[ix(43)]);
  assert.equal(gate[ix(44)],8);
  assert.equal(gate[ix(290)],0);
  const inner=P.areaGate({...layer,areas:{...layer.areas,protectFeather:0}},img);
  assert.equal(gate[ix(288)],inner[ix(288)]);
  layer.areas.targets.push(3);
  const union=P.areaGate(layer,img);
  assert.equal(union[ix(36)],8);
  assert.equal(union[ix(37)],8);
  assert.equal(union[ix(2,0)],8);
  assert.equal(union[ix(309)],0);
});
test('Gap repair is optional, local to the layer, and respects a signed, immutable map',()=>{
  const {img,layer,raw,ix}=scene();
  const copy=raw.slice();
  assert.equal(P.areaGate(layer,img)[ix()],8);
  assert.equal(P.areaGate({...layer,areas:{...layer.areas,fillGaps:false}},img)[ix()],0);
  assert.deepEqual(copy,raw);
  assert.equal(P.areaGate(layer,{...img,data:null})[ix()],0);
  for(const [field,invalid] of [['targetFeather',26],['targetFeather',-3],['targetFeather',.5],['fillGaps',1]]){
    const bad={...layer,areas:{...layer.areas,[field]:invalid}};
    assert.throws(()=>P.validate({summary:'范围',layers:[bad]}));
  }
});
test('Ambiguous, mixed, open, large, transparent or high-contrast gaps remain untouched',()=>{
  const cases=[
    ({raw,ix})=>raw[ix(196,187)*4+2]=88,
    ({raw,ix})=>raw[ix(196,187)*4]=5,
    ({raw,ix})=>raw[ix(195,186)*4+1]=4,
    ({raw,ix})=>raw[ix(195,186)*4+1]=3,
    ({raw,ix})=>raw[ix()*4+1]=4,
    ({img,ix})=>img.data[ix()*4+3]=0,
    ({img,ix})=>img.data[ix(196,187)*4]=244,
    ({raw,ix})=>{for(let y=0;y<190;y++)raw[ix(196,y)*4+1]=0;},
    ({raw,ix})=>{for(let y=185;y<202;y++)for(let x=195;x<210;x++)raw[ix(x,y)*4+1]=0;},
    ({raw,ix})=>{for(let y=170;y<190;y++)raw[ix(196,y)*4+1]=0;}
  ];
  for(const change of cases){
    const s=scene();
    change(s);
    assert.equal(P.areaGate(s.layer,s.img)[s.ix()],0,String(change));
  }
});
test('Native feather and gap repair agree across tiles for 8/16 bit and arbitrary viewport crops',()=>{
  const {img,layer,raw,ix}=scene();
  const preview={apollo:{...img.apollo,native:{width:img.width,height:img.height,data:raw}}};
  const rect={left:72,top:65,width:232,height:244};
  for(const depth of [8,16]){
    const all=P.mask(layer,img,null,{depth});
    const result=Array.from(N.strips(layer,img,N.frameFor(layer,preview,img),rect,depth,{},null,64));
    const data=result.flatMap(r=>[...r]);
    for(let y=0;y<rect.height;y++){
      const i=ix(rect.left,rect.top+y),j=y*rect.width;
      assert.deepEqual(data.slice(j,j+rect.width),[...all.slice(i,i+rect.width)]);
    }
    assert.equal(all[ix()],depth===8?255:65535);
  }
});

test('Repair fails closed if the enclosing part is not linked to that owner',()=>{
  const {img,layer,ix}=scene();
  img.apollo.nodes[1].parent=6;
  assert.equal(P.areaGate(layer,img)[ix()],0);
  delete img.apollo.nodes[1].parent;
  assert.equal(P.areaGate(layer,img)[ix()],0);
});
