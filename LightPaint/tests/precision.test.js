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

test('Dynamic Blend If splits the gray range on the current composite, not the stored mask',()=>{
  const opt={...F.defaultFinish(),range:[40,80,180,220],rangeSource:'underlying'};
  const fin=plan(layer({finish:opt})).layers[0].finish;
  assert.deepEqual(fin,opt);
  for(const value of ['unknown',null,[],0])assert.throws(()=>plan(layer({finish:{...opt,rangeSource:value}})));
  const grays=[0,40,60,80,127,180,200,220,255];
  const buffer=Uint8ClampedArray.from(grays.flatMap(x=>[x,x,x,255]));
  const mask=new Uint8Array(grays.length).fill(230);
  const eight=F.blendMask(buffer,mask,fin,8);
  assert.deepEqual([...eight].map(Math.round),[0,6,118,230,230,230,118,6,0]);
  assert.deepEqual(F.blendMask(buffer,mask,fin),eight);
  const result=F.blendMask(buffer,mask,fin,16);
  assert.deepEqual([...result].map(Math.round),[0,0,115,230,230,230,115,0,0]);
  const colors=Uint8Array.from([90,0,250,255,10,72,82,255,32,240,80,255,150,169,139,255]);
  const ramp={...fin,range:[55,55,160,160]},solid=new Uint8Array(4).fill(255);
  assert.deepEqual([...F.blendMask(colors,solid,ramp,8)],[0,255,255,255]);
  assert.deepEqual([...F.blendMask(colors,solid,ramp,16)],[0,0,0,255]);
  assert.ok(mask.every(v=>v===230));
  assert.equal(F.blendMask(buffer,mask,F.defaultFinish()),mask);
  assert.equal(F.blendMask(buffer,mask,{...F.defaultFinish(),rangeSource:'underlying'}),mask);
  const hard=F.blendMask(buffer,mask,{...fin,range:[80,80,180,180]});
  assert.deepEqual([...hard],[0,0,0,230,230,230,0,0,0]);
  const im=image(31,23,[10,10,10,255]);
  assert.deepEqual(P.mask(layer({finish:fin}),im),P.mask(layer(),im));
  assert.ok(P.mask(layer({finish:{...fin,rangeSource:'original'}}),im).every(v=>v===0));
  assert.equal(F.toneWeight(245,255,{...fin,protectHighlights:100}),0);
  const guard=F.validFinish({...fin,clipGuard:true});
  assert.equal(F.toneWeight(95,253,guard),0);
  assert.equal(F.toneWeight(95,255,fin),1);
  assert.equal(F.toneWeight(212,242,guard),1);
  assert.ok(F.toneWeight(184,247,guard)>.5&&F.toneWeight(184,247,guard)<.6);
  for(const clipGuard of [1,null,'yes'])assert.throws(()=>F.validFinish({...fin,clipGuard}));
});

test('Earlier fills can open a dynamic gate for a later adjustment, fill or curve',()=>{
  const im=image(1,1,[20,20,20,255]),mask=Uint8Array.of(255);
  const lower=layer({color:'#808080',opacity:100});
  for(const spec of [{},{curve:[8,19,8]},{adjustment:{...A.create('levels'),gamma:1.4}}]){
    const finish={...F.defaultFinish(),rangeSource:'underlying',range:[70,110,180,215],curve:spec.curve||[]};
    const top=plan(layer({opacity:100,finish,...(spec.adjustment?{adjustment:spec.adjustment}:{})})).layers[0];
    assert.deepEqual(P.composite(im,[top],[mask]),im.data);
    const after=P.composite(im,[lower,top],[mask,mask]);
    assert.ok(after[0]>128&&after[3]===255);
    assert.deepEqual(P.composite(im,[{...lower,visible:false},top],[mask,mask]),im.data);
    assert.deepEqual(P.composite(im,[lower,top],[mask,mask],100,Uint8Array.of(0)),im.data);
  }
});

test('Native production jobs keep gray splits separate for 8- and 16-bit masks',async t=>{
  const fs=require('node:fs/promises'),path=require('node:path'),N=require('../lib/native');
  const dir=await fs.mkdtemp(path.join(require('node:os').tmpdir(),'oyster-tone-'));
  t.after(()=>fs.rm(dir,{recursive:true,force:true}));
  const im=image(63,37,[24,24,24,255]);
  const range=[100,128,188,232];
  const d=layer({finish:{...F.defaultFinish(),rangeSource:'underlying',range}});
  const source={summary:'开启下方混合',layers:[d,layer(),layer({finish:{...F.defaultFinish(),range}})]};
  for(const depth of [8,16]){
    const sub=path.join(dir,String(depth));await fs.mkdir(sub);
    const rendered=await N.renderFiles({image:im,document:{depth}},{image:im},P.validate(source),sub,false);
    assert.equal(rendered.length,2);
    assert.deepEqual(rendered[0].blendIf,range);
    assert.equal(Object.hasOwn(rendered[1],'blendIf'),false);
    assert.deepEqual(await fs.readFile(rendered[0].file),await fs.readFile(rendered[1].file));
  }
});

test('Local attribution follows layer order and omits a covered or ineffective layer',()=>{
  const Impact=require('../lib/layer-impact'),im=image(110,130,[64,64,64,255]);
  const probes=[{role:'lit',x:500,y:500,radius:50}];
  const fill=color=>layer({opacity:100,color,regions:[brush('paint',[{x:500,y:500,radius:110,flow:100}])]});
  const stack=P.validate({summary:'上层遮盖',layers:[fill('#777777'),fill('#ACACAC'),{...fill('#010101'),visible:false}],probes});
  const masks=stack.layers.map(l=>P.mask(l,im));
  const proof={...im,data:P.composite(im,stack.layers,masks,80)};
  const [row]=Impact.estimate({image:im},proof,stack,80,false);
  assert.equal(row.previewMAE,0);
  assert.equal(row.role,'lit');
  assert.ok(row.samples<=256&&row.samples>=4);
  assert.equal(row.contributions.length,1);
  assert.equal(row.contributions[0].layer,2);
  assert.equal(row.contributions[0].redMinusBlue,0);
  assert.ok(row.contributions[0].delta>=41&&row.contributions[0].delta<=44);
  // A real proof inconsistent with the approximation cannot identify the layer.
  assert.deepEqual(Impact.estimate({image:im},im,stack,80,false),[]);
  assert.deepEqual(Impact.estimate({image:im},proof,stack,80,true),[]);
  assert.throws(()=>Impact.estimate({image:im},{...im,width:1},stack,80,false));
});

test('Selection, source alpha, weak evidence and sampling bounds gate the model hint',()=>{
  const Impact=require('../lib/layer-impact'),png=require('../lib/png'),im=image(64,48,[60,86,110,255]);
  const stack=plan(layer({color:'#DA7038',regions:[brush()]}));
  const shape=P.mask(stack.layers[0],im);
  const selected=png.encode(image(64,48,[110,110,110,255]));
  const data=P.composite(im,stack.layers,[shape],100,shape.map(()=>110));
  const src={image:im,selected},proof={...im,data};
  assert.deepEqual(Impact.estimate(src,proof,stack,100,true),[]);
  stack.probes=[{role:'lit',x:500,y:500,radius:45},{role:'bad',x:0,y:0,radius:40}];
  const rows=Impact.estimate(src,proof,stack,100,true);
  assert.equal(rows.length,1);
  assert.equal(rows[0].previewMAE,0);
  assert.ok(rows[0].contributions[0].redMinusBlue>35);
  assert.deepEqual(Impact.estimate({...src,selected:png.encode(image(64,48,[0,0,0,255]))},im,stack,100,true),[]);
  im.data[(24*64+32)*4+3]=100;
  assert.deepEqual(Impact.estimate(src,proof,stack,100,true),[]);
});

test('Probe inspection separates tone, color, channel protection, opacity and selection',()=>{
  const im=image(180,90,[230,208,206,255]);
  const l=plan(layer({opacity:72,finish:{...F.defaultFinish(),range:[35,85,193,227],protectHighlights:88},
    colorRange:colors({mode:'include',colors:['#E6D0CE']}),
    regions:[brush('paint',[{x:500,y:500,radius:200,flow:52}])]})).layers[0];
  const m=P.mask(l,im),point={x:500,y:500,radius:50};
  const read=P.traceMask(im,[l],[m],0,point,70,m.map(()=>118));
  assert.deepEqual(read.steps.map(s=>s.key),['stroke','tone','highlight','color','selection','opacity','gain']);
  assert.ok(Math.abs(read.steps[0].value-52)<.3&&read.steps[2].value<read.steps[1].value);
  assert.ok(Math.abs(read.total-m[0+45*180+90]/255*72*.7*118/255)<=.1);
  assert.throws(()=>P.traceMask(im,[l],[m],0,{...point,x:-1}));
  assert.equal(P.traceMask(im,[{...l,visible:false}],[m],0,point).total,0);
  assert.equal(P.traceMask(image(180,90,[0,0,0,0]),[l],[m],0,point),null);
});

test('Explanation distinguishes a blocked region from a Photoshop underlying range',()=>{
  const im=image(100,100,[30,30,30,255]),point={x:500,y:500,radius:30};
  const sig='8'.repeat(64),data=new Uint8Array(40000);
  for(let i=0;i<data.length;i+=4)data[i]=7;
  im.apollo={nodes:[{id:7},{id:8}],data,signature:sig};
  const f=plan(layer({areas:{targets:[8],protect:[],signature:sig},
      finish:{...F.defaultFinish(),rangeSource:'underlying',range:[95,119,225,250]},regions:[brush()]})).layers[0];
  const probe=l=>P.traceMask(im,[l],[P.mask(l,im)],0,point);
  assert.equal(probe(f).steps.find(r=>r.key==='area').value,0);
  f.areas.targets=[7];
  assert.ok(probe(f).steps.find(r=>r.key==='area').value>80);
  assert.equal(probe(f).steps.find(r=>r.key==='dynamic').value,0);
  const base={...f,color:'#999999',opacity:100,finish:F.defaultFinish()};
  const list=[base,f];
  assert.ok(P.traceMask(im,list,list.map(l=>P.mask(l,im)),1,point).total>50);
});

test('Screen direction checks distinguish a forward source, a rim, overhead and inactive lamps',()=>{
  const {checkLight}=require('../lib/light-response');
  const lamp=(x,y,z,active=true)=>({active,paintIntent:{towardLight:{right:x,down:y,towardCamera:z}}});
  const left=checkLight(lamp(-.6,-.48,.64));
  assert.match(left.cheekCheck,/画面左/);
  assert.ok(left.shadowCheck.right>0&&left.shadowCheck.down>0);
  const back=checkLight(lamp(.6,0,-.8));
  assert.ok(back.backlight&&!back.cheekCheck&&!back.shadowCheck);
  assert.ok(checkLight(lamp(0,-1,0)).vertical);
  assert.ok(checkLight(lamp(0,0,1)).frontal);
  assert.equal(checkLight(lamp(0,0,1,false)),null);
  assert.equal(checkLight(lamp(0,3,4)),null);
  assert.equal(checkLight({}),null);
});

test('Window tuning uses verified attenuation and separate consent, preserving all segmentation and stroke constraints',()=>{
  const Impact=require('../lib/layer-impact');
  const im=image(140,100,[230,208,206,255]);
  const before=plan(layer({opacity:72.4,finish:{...F.defaultFinish(),curve:[5,16,6],range:[35,85,193,227],
    protectHighlights:88},regions:[brush('paint',[{x:500,y:500,radius:200,flow:52}])]}));
  before.probes=[{role:'lit',x:500,y:500,radius:48}];
  const attenuation=Impact.limits({image:im},before,100,false);
  assert.equal(attenuation.length,1);
  assert.ok(attenuation[0].steps.opacity<9);
  const settings={range:[35,85,200,238],protectHighlights:70};
  const edit={action:'window',name:'颧骨',layer:1,opacity:72,purpose:'不改变眼睛，稍微打开颧骨高光',settings};
  const answer={summary:'白发附近的脸颊偏平',edits:[edit]};
  const options={allowWindow:true,attenuation};
  const ok=C.revise(before,answer,null,options),fresh=ok.plan.layers[0];
  assert.deepEqual(fresh.finish,{...before.layers[0].finish,...settings});
  assert.equal(fresh.opacity,before.layers[0].opacity);
  assert.deepEqual(fresh.regions,before.layers[0].regions);
  assert.equal(ok.log[0].window.length,2);assert.equal(ok.changed,true);
  assert.throws(()=>C.revise(before,answer,null));
  assert.throws(()=>C.revise(before,answer,null,{...options,attenuation:[]}));
  assert.throws(()=>C.revise(before,answer,{lights:[{active:true}],lossless:true},options));
  for(const s of [{range:[35,95,170,222]},{range:[35,85,246,243]},{range:[35,85,195,226.5]},
    {protectHighlights:0},{colorRange:null},{protectHighlights:102},{edgeAware:0}]){
    assert.throws(()=>C.revise(before,{...answer,edits:[{...edit,settings:{...settings,...s}}]},null,options));
  }
  assert.throws(()=>C.revise(before,{...answer,edits:[{...edit,opacity:99}]},null,options));
  assert.equal(before.layers[0].finish.protectHighlights,88);
});

test('The shadow guard is soft per channel, independent of the highlights and optional on old plans',()=>{
  const finish={...F.defaultFinish(),shadowGuard:true};
  const l=plan(layer({finish})).layers[0];
  assert.equal(l.finish.shadowGuard,true);
  assert.equal(plan(layer()).layers[0].finish.shadowGuard,undefined);
  assert.throws(()=>plan(layer({finish:{...finish,shadowGuard:1}})),/暗端/);
  const values=Array.from({length:256},(_,i)=>F.toneWeight(126,252,l.finish,i));
  assert.equal(values[8],0);
  assert.equal(values[52],.5);
  assert.equal(values[96],1);
  assert.ok(values.every((v,i)=>v>=0&&v<=1&&(!i||v>=values[i-1])));
  const f={...finish,clipGuard:true};
  assert.equal(F.toneWeight(126,253,f,96),0);
  assert.equal(F.toneWeight(126,242,f,52),.5);
  for(const rgb of [[2,173,205,255],[173,2,205,255],[173,205,2,255]]){
    const im=image(90,80,rgb);
    assert.ok(P.mask(l,im).every(m=>!m));
    assert.ok(P.mask(layer(),im).some(m=>m>0));
  }
});
test('Proof counts any newly saturated channel once per pixel and direction, omitting transparent areas',()=>{
  const R=require('../review');
  const img=image(5,1);img.data.set([
    1,2,0,255,255,212,65,255,18,128,231,255,0,255,0,255,2,4,128,0]);
  const out=Uint8ClampedArray.from([
    0,0,0,255,255,255,255,255,0,255,255,255,0,255,0,255,0,255,255,0]);
  const r=R.evaluate(img,out,[]);
  assert.equal(r.newClips,2);assert.equal(r.newChannelFloors,2);assert.equal(r.newNearWhites,1);
  assert.equal(r.tests.channelFloor,50);assert.equal(r.tests.clip,50);
  assert.ok(r.flags.includes('channelFloor'));
  assert.equal(R.evaluate(img,img.data,[]).newChannelFloors,0);
});
test('Wide-gamut preview anchors unchanged pixels, preserves alpha and evaluates underlying values in working space',()=>{
  const im={...image(256,2),profile:'a98',depth:8};
  for(let i=0;i<256;i++){
    im.data.set([i,i,i,255-i],i*4);
    im.data.set([i,255-i,(i*3)%255,128],(256+i)*4);
  }
  const original=im.data.slice(),solid=layer({color:'#BB5A29',opacity:69});
  const full=new Uint8Array(512).fill(255),zero=new Uint8Array(512);
  for(const out of [P.composite(im,[],[]),P.composite(im,[solid],[zero]),P.composite(im,[solid],[full],0),
    P.composite(im,[solid],[full],100,zero)])assert.deepEqual(out,original);
  const work=P.composite(im,[],[],100,null,true);
  for(let i=0;i<256;i++){
    assert.equal(work[4*i],work[4*i+1]);assert.equal(work[4*i],work[4*i+2]);
    if(i)assert.ok(work[4*i]>=work[4*i-4]);
  }
  assert.notDeepEqual(work,original);
  const a=P.composite(im,[solid],[full]);
  const unknown=P.composite({...im,profile:'unknown'},[solid],[full]);
  assert.notDeepEqual(a,unknown);
  assert.deepEqual(unknown,P.composite({...im,profile:'srgb'},[solid],[full]));
  for(let i=3;i<original.length;i+=4)assert.equal(a[i],original[i]);
  assert.deepEqual(im.data,original);
  const gray={...solid,finish:{...F.defaultFinish(),range:[50,90,160,190],rangeSource:'underlying'}};
  const computed=P.composite(im,[gray],[full],100,null,true);
  assert.deepEqual(computed,P.composite({...im,profile:'srgb',data:work},[gray],[full]));
});
test('Texture attribution detects contrast loss with unchanged mean, but declines weak or contradictory evidence',()=>{
  const Impact=require('../lib/layer-impact'),im=image(160,160);
  for(let i=0;i<im.data.length;i+=4){
    const lum=(i&4)?96:160;
    im.data.set([lum,lum,lum,255],i);
  }
  const fill=layer({color:'#808080',opacity:50,regions:[brush('paint',[{x:500,y:500,radius:130,flow:100}])]});
  const probes=[{role:'texture',x:500,y:500,radius:50}];
  const stack=P.validate({summary:'局部反差',layers:[fill],probes});
  const masks=stack.layers.map(l=>P.mask(l,im));
  const proof={...im,data:P.composite(im,stack.layers,masks,100)};
  const [rec]=Impact.estimate({image:im},proof,stack,100,false);
  assert.ok(rec.samples>24);
  const [part]=rec.contributions;
  assert.ok(Math.abs(part.delta)<.1);
  assert.equal(part.contrastPoints,-50);
  assert.deepEqual(Impact.estimate({image:im},im,stack,100,false),[]);
  stack.probes[0].radius=9;
  assert.deepEqual(Impact.estimate({image:im},proof,stack,100,false),[]);
  stack.probes[0].radius=50;stack.probes[0].role='cheek';
  assert.deepEqual(Impact.estimate({image:im},proof,stack,100,false),[]);
});

test('New asymmetric tips keep side contrast but join continuously across the ends',()=>{
  const im=image(500,500,[152,152,152,255]);
  const old=brush('paint',[{x:200,y:500,feather:100,featherLeft:2},{x:600,y:500,feather:100,featherLeft:2}]);
  const fresh=F.currentStroke(old);
  const render=r=>P.mask(plan(layer({regions:[r]})).layers[0],im);
  const a=render(old),b=render(fresh),get=(d,x,y)=>d[500*y+x];
  assert.ok(!('brushVersion' in old));assert.equal(fresh.brushVersion,2);
  assert.ok(get(a,372,250)-get(a,372,249)>50);
  assert.ok(Math.abs(get(b,372,250)-get(b,372,249))<5);
  assert.ok(get(b,225,322)-get(b,225,177)>50);
  assert.equal(get(a,225,322),get(b,225,322));assert.equal(get(a,225,177),get(b,225,177));
  assert.equal(get(b,225,250),get(a,225,250));
  const reverse={...fresh,points:[...old.points].reverse().map(p=>({...p,feather:p.featherLeft,featherLeft:p.feather}))};
  assert.deepEqual(render(reverse),b);
  const sym={...old,points:old.points.map(p=>({...p,feather:p.featherLeft}))};
  assert.deepEqual(render(sym),render(F.currentStroke(sym)));
  for(const version of [0,'2',3,null,{},true])assert.throws(()=>F.validBrush({...old,brushVersion:version}),/画笔版本/);
  assert.deepEqual(render(F.validBrush(old)),a);assert.deepEqual(render(F.validBrush(fresh)),b);
  const wide=render({...fresh,points:fresh.points.map(p=>({...p,radius:16}))});
  assert.ok(Math.abs(get(wide,225,250)-get(wide,225,249))<8);
});
test('New brush versions survive 16-bit tiling and patches without reinterpreting earlier marks',()=>{
  const im=image(323,207),original=brush('paint',[xy(69,671),xy(709,614)]);
  const draft=plan(layer({regions:[original]}));
  const result=require('../lib/proof').patch({plan:draft,index:0},{box:[28,81,930,903]},
    {summary:'压住溢光',regions:[brush('erase',[xy(112,211),xy(670,824),xy(918,512)])]});
  const raw=JSON.parse(JSON.stringify(result.plan)),l=P.validate(raw).layers[0];
  assert.ok(!l.regions[0].brushVersion);assert.equal(l.patches[0].regions[0].brushVersion,2);
  const part=F.currentStroke(brush('paint',[xy(74,81),xy(411,455),xy(752,931)]));
  P.appendStroke(l,part);l.finish.edgeAware=88;
  const all=P.mask(l,im,null,{depth:16});
  for(let top=0;top<im.height;top+=67)for(let left=0;left<im.width;left+=83){
    const width=Math.min(im.width-left,83),height=Math.min(im.height-top,67);
    const tile=P.mask(l,im,null,{depth:16,top,left,width,height});
    for(let y=0;y<height;y++){
      const s=(top+y)*im.width+left;
      assert.deepEqual(tile.subarray(y*width,(y+1)*width),all.subarray(s,s+width));
    }
  }
});
