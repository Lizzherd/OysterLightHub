'use strict';
// Synthetic images and a private temporary directory. No accounts or Adobe services.
const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs/promises'),path=require('node:path'),os=require('node:os');
const P=require('../paint'),R=require('../review'),model=require('../lib/portrait');
const png=require('../lib/png'),{Experience}=require('../lib/experience'),service=require('../server');
test('the portable lighting studies round-trip through 3DLight and the LightPaint importer',async()=>{
  const entries=require('../training/studies').build();
  assert.equal(entries.length,8);
  for(const {id,scene} of entries){
    const file=path.join(__dirname,'../examples/studies',id+'.3dlight.json');
    const saved=JSON.parse(await fs.readFile(file,'utf8'));
    assert.deepEqual(saved,scene);
    assert.deepEqual(service.normalize(saved),scene);
    assert.ok(saved.lights.length>=2&&saved.lights.every(l=>l.active&&l.lightingEffectDescription));
    assert.ok(saved.lights.every(l=>l.group==='自然光'?l.subjectDistanceM===null:l.subjectDistanceM>0));
    assert.equal(R.scopeFor('auto','',saved),'portrait');
  }
});
function fixture(){
  const width=120,height=120,data=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const gray=47+Math.floor((x+y)*.62);
    data.set([gray+6,gray,gray+12,255],(y*width+x)*4);
  }
  return {width,height,data};
}
const region=(flow)=>({shape:'ellipse',op:'paint',points:[{x:60,y:50},{x:440,y:650}],flow,radius:0,feather:18});
const probes=[{role:'cheek',x:230,y:350,radius:10},{role:'neck',x:800,y:660,radius:10}];
const plan=(flow,points=probes)=>({summary:'fixture',probes:points,layers:[{
  source:0,name:'soft',purpose:'fixture',color:'#FFFFFF',blend:'screen',opacity:100,tones:'all',regions:[region(flow)]
}]});
test('legacy plans, invalid sample positions, gray levels and selection-only preview',()=>{
  const img=fixture(),old=plan(95);
  delete old.probes;
  assert.deepEqual(P.validProbes(P.validate(old).probes),[]);
  assert.deepEqual(P.validProbes([null,...probes,probes[1],{role:'nose'}, {...probes[0],role:'lip',x:1200}]),probes);
  assert.ok(P.schema.required.includes('probes'));
  const report=R.inspect(img,plan(70));
  assert.deepEqual(report.flags.sort(),['face','skin']);
  assert.equal(report.tests.face,report.tests.skin);
  assert.deepEqual(R.inspect(img,plan(90),100,new Uint8Array(img.width*img.height)).flags,['still']);
  const mild=R.inspect(img,plan(5));assert.equal(mild.flags.length,0);
  assert.deepEqual(R.compare(report,mild).resolved.sort(),['face','skin']);
});
test('near-white risk is independent of clipping and existing whites, transparency excluded',()=>{
  const img=fixture(),out=img.data.slice();
  img.data.set([252,252,252,255],0);out.set([253,253,253,255],0);
  for(let i=1;i<10;i++)out.set([250,251,254,255],i*4);
  img.data[7]=0;
  const report=R.evaluate(img,out,[]);
  assert.equal(report.newClips,0);assert.equal(report.newNearWhites,8);
  assert.deepEqual(report.flags,['nearwhite']);
  out.set([255,128,128,255],100);
  assert.equal(R.evaluate(img,out,[]).newClips,1);
});
test('an erase-only layer cannot protect a lower layer, and is flagged and omitted',async()=>{
  const memory=new Experience(null),img=fixture(),src={image:img};
  const input={message:'人像',references:[],clip:false};
  const ctx=await memory.prepare(input,'img',{},src),draft=plan(4);
  const erase={...draft.layers[0],regions:[{...region(90),op:'erase'}]};
  draft.layers.push(erase);
  const result=await memory.finish(ctx,src,input,{plan:draft});
  assert.equal(result.plan.layers.length,1);
  assert.equal(result.trial.parameters.layers,1);
  assert.equal(result.trial.reading.tests.emptyMask,1);
  assert.equal(draft.layers.length,2);
  assert.deepEqual(result.trial.reading.flags,['emptyMask']);
  const next=await memory.prepare(input,'img',{previousTrial:result.trial.id},src);
  assert.equal(next.experience.retry[0].code,'emptyMask');
  const fresh=await memory.finish(next,src,input,{plan:plan(4)});
  assert.deepEqual(fresh.trial.comparison.resolved,['emptyMask']);
  const selected=png.encode({...img,data:img.data.map((v,i)=>i%4===3?v:0)});
  const limited=await memory.finish(ctx,{...src,selected},{...input,clip:true},{plan:plan(4)});
  assert.equal(limited.plan.layers.length,1);
  assert.deepEqual(limited.trial.reading.flags,['still']);
  await assert.rejects(memory.finish(ctx,src,input,{plan:{...draft,layers:[erase]}}),/蒙版全部为空/);
});
test('risk learning requires comparable readings, honors disabled rules, and can be reversed',()=>{
  const p=R.empty(),now={flags:[],tests:{skin:15}};
  const missed=R.compare({flags:['skin','face']},now);
  assert.deepEqual(missed.unverified,['face']);
  R.update(p,'portrait',missed,['skin','face']);assert.equal(p.patterns.length,0);
  const retry={flags:['skin'],tests:{skin:52}};
  const pass=R.compare(retry,now);
  R.update(p,'portrait',{...pass,added:['clip']},['skin']);assert.equal(p.patterns.length,0);
  R.update(p,'portrait',pass,['skin','skin']);
  assert.equal(p.patterns[0].passed,1);assert.equal(R.select(p,'portrait').patterns.length,1);
  assert.equal(R.select(p,'portrait',retry).patterns.length,0);
  assert.equal(R.select(p,'portrait',retry).retry[0].observed,52);
  assert.equal(R.select(p,'scene').patterns.length,0);
  R.update(p,'portrait',R.compare(retry,retry),['skin']);
  assert.equal(R.select(p,'portrait').patterns.length,0);
  p.patterns[0].enabled=false;
  assert.equal(R.select(p,'portrait',retry).retry.length,0);
  p.enabled=false;
  assert.equal(R.select(p,'portrait').principles.length,0);
});
test('experience imports are data only and old files retain their controls',()=>{
  const p=R.empty();delete p.study;
  assert.equal(R.validate(p).study,true);
  p.lessons.push({scope:'product',enabled:true,problem:'reflection',action:'narrow',evidence:'note only',extra:'discard'});
  assert.ok(!JSON.stringify(R.validate(p)).includes('discard'));
  assert.ok(!JSON.stringify(R.select(p,'product')).includes('note only'));
  for(const bad of [null,{...p,format:'2'},{...p,record:0},{...p,study:'1'},{...p,lessons:[...p.lessons,...p.lessons]},
    {...p,patterns:[{code:'constructor',scope:'portrait',enabled:true,passed:1,failed:0}]}]){
    assert.throws(()=>R.validate(bad),/经验文件/);
  }
});
test('numeric trees return ordered ranges, avoid transparency and do not expose source records',()=>{
  const m=require('../assets/portrait-model.json'),img=fixture();
  const stats=model.observe(img);
  assert.equal(stats.scene.length,14);assert.equal(stats.field.length,7);
  for(const head of [m.field,m.light]){
    if(head.kind==='histogram'){
      assert.equal(head.models.length,head.targets.length);
      for(const triple of head.models){
        assert.equal(triple.length,3);assert.ok(triple.every(m=>m.trees.length===72));
      }
    }else assert.equal(head.trees.length,20);
    const output=model.predict(head,stats.scene);
    for(const [lo,mid,hi] of Object.values(output))assert.ok(lo<=mid&&mid<=hi);
  }
  assert.ok(model.guidance(img)?.notes.length>0);
  assert.equal(model.guidance(img).bands.length,7);
  assert.ok(model.guidance(img).faceReferences.every(x=>x.basis&&!('observed' in x)));
  assert.doesNotMatch(JSON.stringify(m),/https?:|\.jpg|\.png|bytesHash|author|pathName/);
  img.data.fill(0);assert.equal(model.guidance(img),null);
  assert.equal(R.scopeFor('auto','product surface'), 'product');
  assert.equal(R.scopeFor('auto','人像写真'), 'portrait');
  assert.equal(R.scopeFor('scene','人像写真'), 'scene');
});
test('portable model agrees with Python on synthetic scenes and uses the proper fallback',()=>{
  const m=require('../assets/portrait-model.json'),vectors=require('../training/portrait-vectors.json');
  assert.equal(m.version,vectors.version);assert.ok(vectors.samples.length>=16);
  for(const {scene,...expected} of vectors.samples){
    for(const key of ['field','light']){
      const head=m[key],result=model.predict(head,scene);
      head.targets.forEach((target,i)=>{
        const v=result[target];
        if(!head.conditional.includes(target))assert.deepEqual(v,head.baseline[i]);
        assert.ok(v[0]<=v[1]&&v[1]<=v[2]);
        v.forEach((n,k)=>assert.ok(Math.abs(n-expected[key][i][k])<1e-6,target));
      });
    }
  }
  assert.throws(()=>model.predict(m.field,Array(14).fill(NaN)));
});
test('practical lighting checks respond to active lights, keeping the original request separate',()=>{
  const img=fixture(),rig={lights:[{name:'户外逆光',horizontalAngle:180,active:false}]};
  assert.deepEqual(model.guidance(img,'',rig).practice,[]);
  rig.lights[0].active=true;
  const selection=model.guidance(img,'夜景 some-unrelated-private-text',rig);
  assert.equal(selection.practice.length,3);
  assert.match(selection.practice.join(' '),/侧后光.*夜景.*户外/);
  assert.doesNotMatch(JSON.stringify(selection),/unrelated-private/);
  assert.match(model.guidance(img,'白棚').practice[0],/下颌/);
});
async function temporary(t){
  const dir=await fs.mkdtemp(path.join(os.tmpdir(),'oyster-test-review-'));
  t.after(()=>fs.rm(dir,{recursive:true,force:true}));return dir;
}
test('disk state survives server restarts and transfers to a clean second installation',async t=>{
  const dir=await temporary(t),second=await temporary(t);
  const image=fixture(),pixels=png.encode(image);
  let client,flow=85,sent,seed=0,previous;
  const initial={message:'人像 only-local-message',scope:'auto',token:'only-local-revision',feedback:'only-local-feedback',id:'test'};
  async function launch(home){
    const studio={client:{connect:async()=>({})},snapshot:()=>({image,pixels,document:{width:120,height:120}}),close(){}};
    const server=await service.start(0,{studio,memory:new Experience(home),generate:async data=>{
      sent=data;return {plan:plan(flow,seed++?[]:probes)};
    }});
    const {key}=await fetch(server.address+'/api/init').then(r=>r.json());
    client=async(name,body={},status=200)=>{
      const res=await fetch(server.address+'/api/'+name,{method:'POST',
        headers:{'content-type':'application/json','X-Oyster-Paint':key},body:JSON.stringify(body)});
      const response=await res.json();assert.equal(res.status,status,JSON.stringify(response).slice(0,120));return response;
    };
    return server;
  }
  let server=await launch(dir);
  try{
    let current=await client('experience');
    const first=await client('generate',initial);
    assert.ok(first.recorded);assert.ok(first.portraitStudy?.notes.length);
    assert.equal(sent.feedback,'only-local-feedback');
    assert.equal(first.trial.reading.flags.length,2);flow=5;
    const again=await client('generate',{...initial,feedback:'',previousTrial:first.trial.id});
    assert.equal(sent.feedback,undefined);
    assert.deepEqual(again.plan.probes,probes);
    assert.equal(again.trial.comparison.resolved.length,2);
    assert.equal(again.trial.previous,first.trial.id);
    await client('experience/save',current,400);
    current=await client('experience');assert.equal(current.profile.patterns.length,2);
    current.profile.lessons.push({scope:'portrait',enabled:true,problem:'问题',action:'方案',evidence:'do not send this'});
    previous=await client('experience/save',current);
    assert.equal(previous.trials.length,2);
    await client('generate',{...initial,message:'拍产品',previousTrial:again.trial.id});
    assert.ok(!sent.experience.portraitStudy);assert.equal(sent.experience.retry.length,0);
    assert.equal(sent.experience.lessons.length,0);
  }finally{await server.close();}
  const log=await fs.readFile(path.join(dir,'trials.ndjson'),'utf8');
  assert.doesNotMatch(log,/only-local|pixels|preview\.png|"x":|"y":|"points":|"radius":|"probes":/);
  server=await launch(dir);
  try{
    const saved=await client('experience');
    assert.deepEqual(saved.profile,previous.profile);
    const next=await client('generate',initial);
    assert.equal(next.trial.previous,null);
    assert.equal(sent.experience.lessons[0].action,'方案');
    assert.equal(sent.experience.patterns.length,2);
    assert.doesNotMatch(JSON.stringify(sent.experience),/do not send this/);
  }finally{await server.close();}
  server=await launch(second);
  try{
    const fresh=await client('experience');
    assert.equal(fresh.trials.length,0);
    const imported=await client('experience/save',{revision:fresh.revision,profile:previous.profile});
    assert.deepEqual(imported.profile,previous.profile);
    imported.profile.record=false;imported.profile.study=false;
    await client('experience/save',imported);
    const result=await client('generate',initial);
    assert.equal(result.recorded,false);
    assert.equal(result.portraitStudy,null);
    assert.equal((await client('experience')).trials.length,0);
  }finally{await server.close();}
});
test('an unreadable profile is preserved and trial history keeps only the last 24 in the panel',async t=>{
  const mem=new Experience(await temporary(t));
  for(let i=0;i<26;i++)await mem.append({i});
  assert.deepEqual((await mem.tail()).map(x=>x.i),Array.from({length:24},(_,i)=>i+2));
  await fs.writeFile(mem.file,'invalid file');
  await assert.rejects(mem.snapshot(),/保留/);
  const ctx=await mem.prepare({references:[]},'v',{});
  assert.ok(ctx.warning);assert.equal(ctx.profile.record,false);
  assert.equal(await fs.readFile(mem.file,'utf8'),'invalid file');
});
test('warn if contact shadow covers a surface or a matched distant reflector gains more light',()=>{
  const img=fixture(),out=Uint8ClampedArray.from(img.data);
  const locations=['contact','nearBounce','farBounce'].map((role,i)=>({role,x:200+i*300,y:500,radius:9}));
  for(let i=0;i<out.length;i+=4){
    const x=(i/4)%img.width,delta=x<38?-19:x<75?3:25;
    for(let k=0;k<3;k++)out[i+k]+=delta;
  }
  assert.deepEqual(R.evaluate(img,out,locations).flags.sort(),['bounce','contact']);
  assert.deepEqual(R.evaluate(img,out,locations.slice(1,2)).flags,[]);
  assert.equal(R.evaluate(img,out,locations).tests.bounce,22);
});
test('grid sample positions and percentage rounding match extract.py',()=>{
  for(const width of [480,864,960,1920]){
    const height=96,data=new Uint8ClampedArray(width*height*4);
    for(let i=3;i<data.length;i+=4)data[i]=255;
    for(let j=0;j<48;j++)for(let k=0;k<48;k++){
      const off=4*((2*j+1)*width+(2*k+1)*(width/96)),v=j===0&&k<36?255:106;
      data.set([v,v,v],off);
    }
    const obs=model.observe({width,height,data});
    assert.equal(obs.scene[2],106);assert.equal(obs.field[1],1.563);
  }
});
