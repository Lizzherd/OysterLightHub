'use strict';
const assert=require('node:assert/strict'),test=require('node:test');
const P=require('../paint'),F=P.precision,A=P.adjustments,C=require('../lib/critique');
const xy=(x,y)=>({x,y});
const gradient=(style='linear',a=xy(100,500),b=xy(900,500))=>({
  shape:'gradient',op:'paint',style,points:[a,b],midpoint:50,smoothness:100,flow:100});
const brush=(op='paint',points=[xy(500,500)])=>({shape:'brush',op,points:points.map(p=>({
  radius:120,feather:40,featherLeft:3,flow:90,...p}))});
const colors=(opt={})=>({mode:'include',colors:['#B62C72','#46A0EE'],tolerance:5,feather:10,lightness:40,...opt});
const layer=(opt={})=>({name:'窗边光',purpose:'窗框投影',color:'#FFFFFF',source:1,opacity:70,blend:'normal',tones:'all',
  finish:F.defaultFinish(),regions:[gradient()],...opt});
const plan=l=>P.validate({summary:'保持光线一致',layers:[l]});
const image=(width,height,tone=null)=>{
  const data=new Uint8ClampedArray(width*height*4);
  for(let i=0;i<data.length;i+=4)data.set(tone||[i%234,(i*57)%246,(i*133)%253,255],i);
  return {width,height,data};
};

test('Gradient geometry has a movable midpoint and mirrors in pixel space',()=>{
  const im=image(101,51);
  const ramp=P.mask(layer({regions:[gradient('linear',xy(0,0),xy(1000,0))]}),im);
  assert.equal(ramp[0],255);assert.ok(ramp[50]===127||ramp[50]===128);assert.equal(ramp[100],0);
  assert.equal(ramp[50],ramp[50+101*37]);
  const r={...gradient('linear',xy(0,0),xy(1000,0)),midpoint:70};
  assert.ok(P.mask(layer({regions:[r]}),im)[50]>180);
  for(const kind of ['radial','diamond','reflected']){
    const g=gradient(kind,xy(500,500),xy(750,500)),m=P.mask(layer({regions:[g]}),im);
    const centre=25*101+50;
    assert.equal(m[centre],255);
    assert.equal(m[centre+18],m[centre-18]);
    assert.equal(m[centre+18*101],kind==='reflected'?255:m[centre+18]);
    assert.ok(m[centre+25]<=1);
  }
  const p=plan(layer({regions:[gradient(),{...gradient(),op:'erase'}]}));
  const m=P.mask(p.layers[0],im);
  assert.equal(m[0],0);
  assert.ok(m[50]>58&&m[50]<68);
});

test('Range samples form a soft union and cannot paint outside a region',()=>{
  const include=F.colorGate(colors()),protect=F.colorGate(colors({mode:'protect'}));
  assert.equal(include(0xb6,0x2c,0x72),1);
  assert.equal(include(0x46,0xa0,0xee),1);
  assert.equal(include(0,255,0),0);
  let soft=0;
  for(let x=0;x<255;x++){
    const a=include(x,44,114);
    if(a>0&&a<1)soft++;
    assert.ok(Math.abs(a+protect(x,44,114)-1)<1e-8);
  }
  assert.ok(soft>5);
  const neutral=F.colorGate(colors({colors:['#121212'],lightness:0}));
  assert.equal(neutral(248,248,248),1);
  const im=image(113,47),clip=new Uint8Array(113*47).fill(127);
  const raw=P.mask(layer(),im,clip),a=P.mask(layer({colorRange:colors()}),im,clip);
  const b=P.mask(layer({colorRange:colors({mode:'protect'})}),im,clip);
  for(let i=0;i<a.length;i++){
    assert.ok(a[i]<=raw[i]&&b[i]<=raw[i]);
    assert.ok(Math.abs(a[i]+b[i]-raw[i])<=1);
  }
});

test('Arbitrary tile splits match the whole mask, including gradients, color gates, patches and 16-bit falloff',()=>{
  const im=image(311,173);
  for(const depth of [8,16]){
    const l=plan(layer({colorRange:colors({mode:'protect',tolerance:4,feather:18}),
      finish:{...F.defaultFinish(),edgeAware:74,protectHighlights:55,range:[0,34,201,245]},
      regions:[{...gradient('diamond',xy(211,278),xy(920,879)),midpoint:68,smoothness:66},
        brush('erase',[xy(5,19),xy(545,591),xy(1038,641)])],
      patches:[{box:[64,91,813,647],after:1,regions:[gradient('reflected',xy(290,640),xy(806,261)),brush()]}]})).layers[0];
    const all=P.mask(l,im,null,{depth});
    assert.ok(all.some(v=>v>64));assert.ok(all.some(v=>v===0));
    for(let top=0;top<im.height;top+=47)for(let left=0;left<im.width;left+=73){
      const width=Math.min(73,im.width-left),height=Math.min(47,im.height-top);
      const tile=P.mask(l,im,null,{top,left,width,height,depth});
      for(let y=0;y<height;y++){
        const offset=(top+y)*im.width+left;
        assert.deepEqual(tile.slice(y*width,(y+1)*width),all.slice(offset,offset+width));
      }
    }
  }
});

test('An eraser used after a local patch wins and survives reloading a legacy patch',()=>{
  const im=image(201,201);
  const l=layer({regions:[{...gradient(),flow:0}],patches:[{box:[200,200,800,800],regions:[brush()]}]});
  const index=100*201+100;
  assert.ok(P.mask(l,im)[index]>190);
  P.appendStroke(l,brush('erase',[{x:500,y:500,flow:100}]));
  const saved=plan(l).layers[0];
  assert.equal(saved.patches[0].after,1);
  assert.equal(P.mask(saved,im)[index],0);
  saved.patches[0].after=7;assert.throws(()=>plan(saved));
});

test('Pen smoothing preserves flow, asymmetric soft edges and endpoints and never mutates input',()=>{
  const src=brush('paint',Array.from({length:300},(_,i)=>({x:i*3,y:200+80*Math.sin(i*.12),
    flow:i===173?10:70,featherLeft:i/20}))).points;
  const copy=structuredClone(src);
  const smooth=F.smoothStroke(src,7064,4330,{limit:144});
  assert.equal(smooth.length,144);assert.deepEqual(smooth[0],src[0]);assert.deepEqual(smooth.at(-1),src.at(-1));
  assert.ok(smooth.some(p=>p.flow<50));
  const tapered=F.smoothStroke(src,7064,4330,{limit:144,taper:true});
  assert.deepEqual(src,copy);assert.ok(tapered.at(-1).radius<15);
  assert.equal(F.validBrush({op:'paint',points:tapered}).points.length,144);
  assert.equal(F.smoothStroke([src[0],src[0]],132,133,{taper:true})[0].radius,120);
});

test('Gradient, color and level parameters are validated on both the model and import paths',()=>{
  for(const g of [{style:'other'},{midpoint:0},{flow:102},{smoothness:-1},{points:[xy(5,5),xy(5,5)]},{points:[xy(0,0)]}])
    assert.throws(()=>plan(layer({regions:[{...gradient(),...g}]})));
  for(const f of [{colors:[]},{colors:['red']},{colors:Array(8).fill('#120000')},{lightness:NaN},{feather:0},{mode:'mix'}])
    assert.throws(()=>plan(layer({colorRange:colors(f)})));
  assert.ok(!('colorRange' in plan(layer({colorRange:null})).layers[0]));
  assert.throws(()=>plan(layer({adjustment:A.create('levels'),finish:{...F.defaultFinish(),curve:[5,5,3]}})));
  assert.throws(()=>A.valid({...A.create('levels'),black:40,white:30}));
  assert.throws(()=>A.valid({...A.create('channelCurves'),blue:[0,0,32]}));
  assert.throws(()=>A.valid({...A.create('photoFilter'),preserveLuminosity:1}));
});

test('All adjustment kinds are serializable, finite and honor zero coverage and opacity',()=>{
  const im=image(65,53);
  for(const kind of Object.keys(A.kinds)){
    const l=plan(layer({adjustment:A.create(kind),blend:kind==='gradientMap'?'color':'normal'})).layers[0];
    assert.deepEqual(plan(l).layers[0],l);
    const m=P.mask(l,im);
    const out=P.composite(im,[l],[m]);
    assert.deepEqual(out.slice(-4),im.data.slice(-4));
    assert.deepEqual(P.composite(im,[l],[m],0),im.data);
    assert.deepEqual(P.composite(im,[l],[new Uint8Array(m.length)]),im.data);
    assert.equal(out.length,im.data.length);
  }
});

test('Astra review copies a bounded mask and rejects changed tools, repeated edits or unlit sources',()=>{
  const src=plan(layer({colorRange:colors(),finish:{...F.defaultFinish(),protectHighlights:60}}));
  const settings={blend:'normal',color:'#112233',curve:[],luminosity:false,adjustment:A.create('colorBalance')};
  const add={action:'add',layer:1,name:'窗侧反光',purpose:'染色',opacity:16,settings};
  const answer=(...edits)=>({summary:'光色略暖',edits});
  const result=C.revise(src,answer(add));
  assert.equal(src.layers.length,1);
  assert.equal(result.plan.layers[1].adjustment.kind,'colorBalance');
  for(const key of ['regions','colorRange','finish','source'])assert.deepEqual(result.plan.layers[1][key],src.layers[0][key]);
  assert.equal(C.revise(src,answer()).changed,false);
  assert.throws(()=>C.revise(src,answer({...add,action:'tune'})));
  assert.throws(()=>C.revise(src,answer(add,add)));
  assert.throws(()=>C.revise(src,answer(add),{lights:[{active:false}]}));
  assert.throws(()=>C.revise(src,answer(add),{lights:[{active:true}],lossless:true}));
  assert.throws(()=>C.revise(src,answer({...add,action:'strength'})));
  assert.throws(()=>C.revise(src,answer({...add,layer:7})));
  const r=C.revise(src,answer({...add,action:'strength',settings:null}));
  assert.equal(r.plan.layers[0].opacity,16);
});

test('Trial metadata includes pressure and patch strokes while omitting geometry and sample colors',()=>{
  const report=require('../review');
  const r=plan(layer({regions:[gradient(),brush('paint',[{x:10,y:50,flow:11.123}]),brush('erase')],
    patches:[{box:[5,6,300,600],regions:[brush('paint',[{x:10,y:50,flow:9,featherLeft:2}])]}],
    colorRange:colors(),adjustment:A.create('levels')}));
  const fields=report.parameters(r);
  assert.equal(fields.strokes,3);assert.equal(fields.erasers,1);assert.equal(fields.gradients,1);
  assert.equal(fields.colors,1);assert.equal(fields.local,1);assert.deepEqual(fields.methods,{levels:1});
  assert.deepEqual(fields.flow,[9,100]);assert.deepEqual(fields.feather,[3,40]);assert.deepEqual(fields.localFeather,[2,40]);
  assert.doesNotMatch(JSON.stringify(fields),/#B62C72|points|\bNaN\b/);
});