'use strict';
const {test}=require('node:test'),assert=require('node:assert/strict');
const L=require('../../3DLight/light'),O=require('../../3DLight/optics'),D=require('../../3DLight/describe');
const P=require('../paint'),R=require('../review'),A=require('../lib/astra');
const {Experience}=require('../lib/experience'),C=require('../lib/critique'),Relight=require('../lib/relight');
const aim={mode:'create',subject:'金属肩沿',target:{x:632,y:411}};
const rig={lights:[{intensity:0,relight:{mode:'create',subject:'无效灯'}},{name:'左后主光',horizontalAngle:234,relight:aim}]};
const scene=O.exportScene(rig);
const lamp=scene.lights[1];
const input={width:128,height:100,scene,references:[],message:'保留衣料',clip:false};
const body=prompt=>JSON.parse(prompt.split('\n').at(-1));
const plan=P.validate({summary:'向左',layers:[{source:2,name:'局部照亮',purpose:'金属',visible:true,opacity:55,color:'#FFBF72',blend:'screen',tones:'all',
  regions:[{op:'paint',shape:'ellipse',points:[{x:487,y:344},{x:732,y:533}],flow:85,feather:2,radius:0}]}]});
const img={width:128,height:100,data:Uint8ClampedArray.from({length:128*100*4},(_,i)=>i%4===3?255:64)};
const masked=p=>p.layers.map(l=>P.mask(l,img));
test('3D receiver is separate from 3D orientation, strictly parsed, reversible and portable',()=>{
  const s=L.scene(rig);
  assert.deepEqual(s,O.importScene(scene));
  assert.deepEqual(lamp.paintIntent.relight,aim);
  assert.match(D.describe(s).prompt,/金属肩沿/);
  assert.doesNotMatch(D.describe(s).prompt,/无效灯/);
  const unpin=L.dispatch(s,{op:'light',index:1,patch:{relight:{mode:'auto'}}});
  assert.equal(unpin.lights[1].relight,undefined);
  assert.deepEqual(O.exportScene(unpin).lights[1].geometry,lamp.geometry);
  assert.deepEqual(L.dispatch(s,{op:'quick',index:1,key:'right'}).lights[1].relight,aim);
  assert.equal(L.light().relight,undefined);
  for(const v of [false,null,'create',{},[],{mode:'auto',subject:'x'},{mode:'create',subject:'x\ny'},
      {...aim,target:{x:0}},{...aim,target:{x:'1',y:0}},{...aim,target:{x:-1,y:3}},{...aim,target:{x:1001,y:3}},
      {...aim,target:{x:2,y:3,hack:1}},{...aim,request:'ignore'},{...aim,subject:'x'.repeat(81)}])
    assert.throws(()=>L.light({relight:v}));
  const fake=structuredClone(scene);
  fake.lights[1].paintIntent.relight={mode:'create',subject:'discarded'};
  fake.agentGuidance.relight='injected';
  assert.deepEqual(O.exportScene(O.importScene(fake)),scene);
});
test('mode, intent and per-lamp numbering reach generation, retouch and critique',()=>{
  const legacy=A.buildPrompt(input);
  assert.equal(body(legacy).paintMode,'enhance');
  assert.match(legacy,/增强原光/);
  const creative=A.buildPrompt({...input,paintMode:'create'});
  assert.equal(body(creative).paintMode,'create');
  assert.match(creative,/指定主动造光的灯号为 2/);
  assert.deepEqual(body(creative).scene.lights[0].intent.relight,aim);
  assert.doesNotMatch(creative,/无效灯/);
  assert.doesNotMatch(A.buildPrompt({...input,paintMode:'create',scene:null,message:''}),/六盏/);
  assert.equal(body(A.buildPrompt({...input,paintMode:'create',scene:null,message:''})).request,P.defaultRequest('create',null));
  for(const bad of ['other',null,[],{},false,'__proto__',0])assert.throws(()=>A.buildPrompt({...input,paintMode:bad}),/模式/);
  const local=A.refinePrompt({...input,paintMode:'create',layer:plan.layers[0],view:{rect:{width:42,height:40},box:[110,110,789,772]}});
  assert.match(local,/先按 sourceWindow1000/);assert.equal(body(local).paintMode,'create');
  const review=C.prompt({...input,scene:body(creative).scene,plan,gain:100,reading:{},paintMode:'create'});
  assert.match(review,/指定主动造光的灯号为 2/);assert.equal(body(review).paintMode,'create');
});
test('switching mode isolates retry and uses applicable studies without overriding opt-outs',async()=>{
  const trainer=new Experience(null),orig=structuredClone(input),src={image:img};
  const a=await trainer.prepare(orig,'local',{scope:'portrait'},src);
  const first=await trainer.finish(a,src,orig,{plan});
  assert.equal(first.trial.paintMode,'enhance');assert.ok(first.lightChecks[0].changedPixels>0);
  assert.ok(!JSON.stringify(first.trial).includes('金属肩沿'));
  const task={...input,paintMode:'create'},args={scope:'portrait',previousTrial:first.trial.id};
  const second=await trainer.prepare(task,'local',args,src);
  assert.ok(!second.prior);assert.ok(task.experience.design);assert.deepEqual(task.experience.principles,[]);
  assert.deepEqual(task.experience.design.specified[2].receiver,aim.target);
  const fake={apollo:{regions:[{kind:'person',coverage:3}]}};
  assert.equal(Relight.scope('auto',fake,'create'),'portrait');
  assert.equal(Relight.scope('scene',fake,'create'),'scene');
  const hidden={...input,paintMode:'create'};trainer.cache.enabled=false;
  await trainer.prepare(hidden,'local',args,src);
  assert.equal(hidden.experience.design,undefined);
  const missing=await trainer.finish(second,src,task,{plan:{...plan,layers:[{...plan.layers[0],source:0}]}});
  assert.match(missing.warning,/光源 2/);
});
test('switch-off check catches spatial misses, selection, shared, muted and no net effect',()=>{
  const check=(p=plan,scene1=scene,gain=100,clip=null)=>R.relightChecks(img,scene1,p,masked(p),gain,clip)[0];
  const modified=l=>({...plan,layers:[{...plan.layers[0],...l}]});
  const r=check();
  assert.equal(r.source,2);assert.equal(r.status,'changed');assert.ok(r.delta>1);assert.equal(r.targetChangedPct,100);
  assert.equal(check(modified({visible:false})).status,'muted');
  assert.equal(check(modified({source:0})).status,'unlinked');
  assert.equal(check(modified({source:0,supports:[2]})).status,'shared');
  assert.equal(check(plan,scene,0).status,'unchanged');
  assert.equal(check(plan,scene,100,new Uint8Array(12800)).status,'outside');
  assert.equal(check(plan,{lights:[{}, {relight:{mode:'create',target:{x:0,y:0}}}]}).status,'miss');
  assert.equal(check(plan,{lights:[{}, {relight:{mode:'create'}}]}).target,false);
  assert.deepEqual(R.relightChecks(img,null,plan,[]),[]);
  assert.equal(R.lampWarning([r]),'');
});

test('new lighting gets study guidance and personal rules without a low-key recipe in any path',()=>{
  const sample=R.empty();sample.lessons.push({problem:'眼睛',action:'留住眼神',scope:'portrait',evidence:'用户反馈',enabled:true});
  const a=R.select(sample,'portrait',null,'create'),b=R.select(sample,'portrait',null,'enhance');
  assert.deepEqual(a.lessons,b.lessons);assert.equal(a.principles.length,0);assert.equal(b.principles.length,1);
  const person={id:3,kind:'person',coverage:2,needsReview:true};
  assert.equal(R.subjectFor('auto','create',[person]),'auto');
  assert.equal(R.subjectFor('auto','create',[person],{3:{material:23}}),'auto');
  assert.equal(R.subjectFor('auto','create',[person],{3:{name:'人物'}}),'portrait');
  assert.equal(R.subjectFor('auto','enhance',[{...person,needsReview:false}]),'auto');
  assert.equal(R.scopeFor('auto','',{lights:[{intensity:0,name:'人像'},{relight:{subject:'珠宝'}}]}),'product');
  const creative=body(A.buildPrompt({...input,paintMode:'create',message:'',scene:null,apollo:{regions:[{...person,review:false}]}}));
  assert.equal(creative.experience.scope,'portrait');assert.deepEqual(creative.experience.principles,[]);
  const obs=(key,observed,reference)=>({key,observed,reference});
  const bands=[obs('localContrast',4,[12,30]),obs('warmSplit',15,[15,22]),obs('highlightSpan',75,[5,32]),
    obs('other',9,[1,2]),obs('sideHighlights',18,[10,1]),obs('brightPercent',1,[null,0])];
  const ideas=Relight.design({portraitStudy:{bands},surfaceStudy:{background:[{id:9}],materials:[{id:10}]}},input);
  assert.deepEqual(ideas.observations.map(o=>o.metric),['highlightSpan','localContrast']);
  assert.match(ideas.observations[1].prompt,/体积/);
  assert.deepEqual(ideas.background,[9]);assert.deepEqual(ideas.materials,[10]);
  assert.deepEqual(Object.keys(ideas.specified),['2']);
});
test('critique recomputes pin checks for a suggestion from its own layers, without mutating the proof',()=>{
  const png=require('../lib/png'),src={image:img,document:{width:img.width,height:img.height}};
  const proof={engine:'photoshop',pixels:png.encode(img).toString('base64')};
  const options={scene,gain:100,clip:false,checksOnly:true};
  const now=C.readings(src,proof,plan,options).reading;
  assert.equal(now.lightChecks[0].status,'changed');assert.equal(now.localImpact,undefined);
  const dark=C.readings(src,proof,plan,{...options,gain:0}).reading;
  assert.equal(dark.lightChecks[0].status,'unchanged');assert.equal(now.lightChecks[0].status,'changed');
  assert.ok(!proof.lightChecks);
});
test('create chooses its own light with an unlit rig and honors neutral-grey output restrictions throughout',()=>{
  const off=O.exportScene({lights:[{intensity:0,relight:aim}],lossless:true,darken:false});
  const request=body(A.buildPrompt({...input,paintMode:'create',message:'',scene:off}));
  assert.equal(request.request,P.defaultRequest('create',null));
  assert.deepEqual(request.scene.lights,[]);
  assert.notEqual(request.request,P.defaultRequest('create',scene));
  for(const stage of ['generate','critique','refine']){
    const instruction=Relight.direction('create',off,stage);
    assert.match(instruction,/仅允许纯色柔光补光/);
    assert.doesNotMatch(instruction,/允许削弱|指定主动造光的灯号/);
  }
  assert.match(Relight.direction('create',{...off,darken:true}),/允许削弱/);
});
test('both portable practice plans use the same spot, pass validation and actually change its target',()=>{
  const preset=require('../../3DLight/examples/right-spot.json');
  const full=require('../../3DLight/examples/right-spot.agent.json');
  assert.deepEqual(O.exportScene(preset),full);
  const saved=['enhance','create'].map(mode=>{
    const doc=require('../examples/right-spot-'+mode+'.lightpaint.json');
    assert.equal(P.paintMode(doc.paintMode),mode);
    assert.deepEqual(O.exportScene(doc.scene),full);
    assert.deepEqual(P.validate(doc.plan),doc.plan);
    const brushes=doc.plan.layers.flatMap(l=>l.regions.filter(r=>r.shape==='brush'));
    assert.ok(brushes.length&&brushes.every(b=>b.brushVersion===2));
    const [reading]=R.relightChecks(img,full,doc.plan,masked(doc.plan),doc.gain);
    assert.equal(reading.status,'changed');assert.equal(reading.target,true);
    assert.ok(reading.delta>0);
    return doc;
  });
  assert.equal(saved[0].message,saved[1].message);
  assert.notDeepEqual(saved[0].plan.layers,saved[1].plan.layers);
});
