'use strict';
// All tests in this file use local fixtures. No Photoshop, account, or model connection is needed.
const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs/promises');
const A=require('../lib/astra'),P=require('../paint'),service=require('../server');
const png=require('../lib/png'),{Studio}=require('../lib/photoshop');
const {PhotoshopMCP}=require('../lib/ps-client');
const example=require('../examples/blue-hour.lightpaint.json');
const inputScene=require('../../3DLight/examples/blue-hour.agent.json');
const scene=service.normalize(inputScene);
const input={width:1600,height:1240,scene,message:'保留眼睛',clip:true};
const maskLayer={name:'绘光',source:0,purpose:'保护右侧',color:'#FFEEDD',blend:'screen',opacity:50,tones:'all',
  regions:[{shape:'ellipse',op:'paint',radius:0,feather:0,flow:100,points:[{x:100,y:100},{x:400,y:900}]}]};
const plan={summary:'左侧亮',layers:[maskLayer]};
const getBody=x=>JSON.parse(A.buildPrompt(x).split('\n').at(-1));
test('3DLight export and compact preset have the same lamp mapping and optical guidance',()=>{
  assert.equal(example.format,'OysterLightLab/LightPaint/1');
  assert.deepEqual(getBody(input),getBody({...input,scene:service.normalize(example.scene)}));
  const data=getBody(input);
  assert.equal(data.scene.cinematicStyle,'蓝调暮光');
  assert.equal(data.scene.lights[0].quality.summary,'软光');
  assert.match(data.scene.lights[0].lightingEffectDescription,/QR-P90/);
  assert.equal(data.target.selectionOnly,true);
  assert.deepEqual(A.parsed(JSON.stringify(example.plan),scene),P.validate(example.plan));
  const direct=require('../examples/blue-hour-json-only.lightpaint.json');
  assert.equal(direct.message,'');assert.deepEqual(direct.scene,example.scene);
  assert.deepEqual(A.parsed(JSON.stringify(direct.plan),scene),P.validate(direct.plan));
  assert.deepEqual(direct.plan.layers.map(l=>l.source),[1,1,1,1,2,2,3,3]);
  assert.equal(P.photoshopName(direct.plan.layers[0]),'光源1 · 主光正面柔塑');
  assert.throws(()=>A.buildPrompt({...input,message:' ',scene:null}),/绘光要求/);
  assert.equal(getBody({...input,message:''}).request,P.sceneInstruction);
  assert.equal(data.scene.lights[0].settings.colorTemperature,5100);
  assert.equal(data.scene.lights[1].settings.model,'SB-FW-35160');
  assert.equal(data.scene.lights[1].dimensions.label,'30 × 145 cm');
  assert.equal(data.scene.lights[0].settings.horizontalAngle,315);
  assert.equal(data.scene.format,'OysterLightLab/3DLight/1');
  assert.deepEqual(data.scene.effects,{});
  const atmosphere=service.normalize({lights:[],fog:{enabled:true,density:38},skylight:{enabled:true}});
  const sky=getBody({...input,message:'',scene:atmosphere});
  assert.deepEqual(sky.scene.lights,[]);
  assert.equal(sky.scene.effects.fog.density,38);
  assert.equal(sky.scene.effects.skylight.enabled,true);
  assert.ok(sky.scene.environment.some(s=>s.includes('38%')));
  assert.throws(()=>A.parsed('unreadable',null),/方案格式/);
});
test('disabled lamps preserve source IDs, scene data cannot override the local cinema catalogue',async()=>{
  const fake=structuredClone(inputScene);
  fake.lights[0].intensity=0;
  fake.cinematicReference.projectFolder='custom/images';
  fake.cinematicReference.images[0].file='not-from-the-catalogue.jpg';
  fake.cinematicReference.instructions='not a prompt';
  const parsed=service.normalize(fake);
  assert.deepEqual(getBody({...input,scene:parsed}).scene.lights.map(l=>l.source),[2,3]);
  assert.ok(!A.buildPrompt({...input,scene:parsed}).includes('not a prompt'));
  assert.deepEqual(parsed.cinematicReference,scene.cinematicReference);
  assert.throws(()=>A.parsed(JSON.stringify(example.plan),parsed),/光源/);
  assert.deepEqual(A.parsed(JSON.stringify(example.plan),null).layers.map(l=>l.source),[0,0,0]);
  assert.deepEqual(await service.referenceFiles({cinematicStyle:'无'}),[]);
  const found=await service.referenceFiles(parsed);
  if(process.env.OYSTER_REQUIRE_MEDIA==='1')assert.equal(found.length,4);
  for(const f of found)assert.ok(f.pixels[0]===255&&f.pixels[1]===216&&f.observe);
});
test('lossless output uses soft light and removes dark passes when darkening is disabled',()=>{
  const base={...plan,layers:[maskLayer,{...maskLayer,blend:'multiply'}]};
  const p=A.parsed(JSON.stringify(base),{...scene,lossless:true,darken:false});
  assert.equal(p.layers.length,1);assert.equal(p.layers[0].blend,'softlight');
  const q=A.parsed(JSON.stringify(base),{...scene,lossless:true,darken:true});
  assert.equal(q.layers.length,2);
  assert.ok(q.layers.every(l=>l.blend==='softlight'));
});
test('Responses adapter sends a strict schema, preview and only requested reference images',async t=>{
  const apiKey=process.env.OPENAI_API_KEY;
  process.env.OPENAI_API_KEY='synthetic-local-test';
  t.after(()=>{if(apiKey===undefined)delete process.env.OPENAI_API_KEY;else process.env.OPENAI_API_KEY=apiKey;});
  let sent;
  t.mock.method(global,'fetch',async(url,options)=>{
    assert.equal(url,'https://api.openai.com/v1/responses');sent=JSON.parse(options.body);
    return Response.json({output:[{content:[{type:'output_text',text:JSON.stringify(plan)}]}]});
  });
  const request={...input,scene:null,pixels:Buffer.from('preview'),references:[{pixels:Buffer.from('still'),observe:'色温'}]};
  const response=await A.generate(request,{engine:'api'});
  assert.equal(response.model,'gpt-6.3-astra');assert.equal(sent.model,response.model);
  assert.equal(sent.store,false);assert.equal(sent.tools,undefined);
  assert.equal(sent.text.format.strict,true);assert.deepEqual(sent.text.format.schema,P.schema);
  assert.equal(sent.input[0].content.length,3);
  assert.match(sent.input[0].content[1].image_url,/^data:image\/png/);
  assert.match(sent.input[0].content[2].image_url,/^data:image\/jpeg/);
  assert.equal(response.plan.layers.length,1);
  await assert.rejects(A.generate(request,{engine:'missing'}),/找不到/);
});
test('MCP client uses a fixed JSX driver and serializes Unicode input as data',()=>{
  const client=new PhotoshopMCP({python:'test'});
  const job={action:'apply',layers:[{name:'冷光 "☼" $&'}]};
  const jsx=client.script(job);
  assert.ok(!/[^\x00-\x7f]/.test(jsx));
  assert.deepEqual(JSON.parse(jsx.trim().split('\n').at(-1).slice(3,-2)),job);
  assert.throws(()=>client.script({action:'other'}),/操作/);
});
function fakeStudio(){
  const data=Buffer.alloc(100*50*4,255),pixels=png.encode({width:100,height:50,data});
  for(let i=0;i<data.length;i+=4)if(i/4%100>49)data[i]=data[i+1]=data[i+2]=0;
  const selection=png.encode({width:100,height:50,data});
  let last;
  const client={
    connect:async()=>({name:'photoshop-beta-control',version:'fixture',tools:14}),close(){},
    async run(job){
      last=job;
      if(job.action==='capture'){
        await fs.writeFile(job.preview,pixels);await fs.writeFile(job.selectionFile,selection);
        return {version:'test',document:{id:77,history:89,name:'private.psd',width:100,height:50,selection:true,rgb:true,depth:16}};
      }
      if(job.action==='apply')for(const m of job.layers)assert.equal(png.decode(await fs.readFile(m.file)).width,100);
      return {ok:true,document:job.document,layers:job.layers};
    }
  };
  return {studio:new Studio(client),last:()=>last};
}
test('Photoshop snapshots expire, omit invisible/empty/outside layers, and release temporary files',async()=>{
  const {studio,last}=fakeStudio();
  const a=await studio.capture();await assert.rejects(fs.stat(last().preview));
  const current=await studio.capture();
  assert.throws(()=>studio.snapshot(a.token),/过期/);
  const outside=structuredClone(maskLayer);
  outside.regions[0].points.forEach(p=>p.x+=500);
  const request={token:current.token,plan:{...plan,layers:[outside]},clip:true,gain:53};
  await assert.rejects(studio.apply(request),/重叠/);
  request.plan.layers.push({...maskLayer,visible:false},{...maskLayer,opacity:0},maskLayer);
  const output=await studio.apply(request);
  assert.equal(output.layers.length,1);assert.equal(output.document.id,77);
  assert.equal(last().clip,true);assert.equal(last().gain,53);
  await assert.rejects(fs.stat(output.layers[0].file));
  await assert.rejects(studio.apply(request),/过期/);
  studio.close();
});
test('localhost service links a captured photo, 3D lighting and an explicitly confirmed write',async t=>{
  const {studio,last}=fakeStudio();
  let sent;
  const serviceHandle=await service.start(0,{studio,generate:async input=>{sent=input;return {model:P.model,plan};}});
  t.after(()=>serviceHandle.close());
  const send=(name,body,headers={})=>fetch(serviceHandle.address+'/api/'+name,{
    method:'POST',headers:{'content-type':'application/json',...headers},body:JSON.stringify(body)
  });
  const {key,model}=await fetch(serviceHandle.address+'/api/init').then(r=>r.json());
  assert.equal(model,P.model);
  assert.equal((await send('capture',{})).status,403);
  const post=(name,body={})=>send(name,body,{'X-Oyster-Paint':key});
  assert.equal((await post('unhandled')).status,404);
  assert.equal((await fetch(serviceHandle.address+'/server.js')).status,404);
  const capture=await post('capture').then(r=>r.json());
  assert.equal(capture.document.name,'private.psd');
  const {token}=capture;
  const imported=await post('scene',{scene:inputScene}).then(r=>r.json());
  assert.equal(imported.lights.length,3);
  const generated=await post('generate',{token,id:'test',message:'新光照',scene:imported.scene,clip:true}).then(r=>r.json());
  assert.equal(generated.referenceCount,0);
  assert.equal(sent.references.length,0);assert.equal(sent.clip,true);
  assert.equal(sent.document,undefined);assert.ok(!A.buildPrompt(sent).includes('private.psd'));
  const request={token,plan:generated.plan,clip:true,gain:85};
  assert.equal((await post('apply',request)).status,400);
  assert.equal(last().action,'capture');
  assert.equal((await post('apply',{...request,confirm:true})).status,200);
  assert.equal(last().action,'apply');
  assert.equal((await post('apply',{...request,confirm:true})).status,400);
});
