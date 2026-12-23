'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path');
const fs=require('node:fs/promises');
const {createInterface}=require('node:readline');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const api=require('../server');
const M=require('../light'), O=require('../optics');
const {tools}=require('../mcp');
const hasPhoto=(style,file)=>require('node:fs').existsSync(path.join(__dirname,'../cinema',style,file));

async function local(t) {
  const service=await api.start(0);
  t.after(()=>service.close());
  const request=async (url,method='GET',body,headers={})=>{
    const response=await fetch(service.address+url,{method,headers:{'Content-Type':'application/json',...headers},
      body:body===undefined?undefined:JSON.stringify(body),signal:AbortSignal.timeout(5000)});
    return {status:response.status,data:await response.json()};
  };
  return {...service,request};
}

test('local service, static files, catalogue and product search',async t=>{
  const s=await local(t);
  const {data:health}=await s.request('/api/health');
  assert.deepEqual(health,{app:api.app,version:api.version,revision:0});
  for(const file of ['/','/icon.svg','/galaxy.webp','/vendor/three.min.js','/products/QR-P.webp']){
    const r=await fetch(s.address+file,{method:'HEAD'});
    if(file.startsWith('/products/')&&!require('node:fs').existsSync(path.join(__dirname,'..',file))){
      assert.equal(r.status,404);
    }else{
      assert.equal(r.status,200);assert.ok(Number(r.headers.get('content-length'))>0);
    }
  }
  const {data:c}=await s.request('/api/catalog');
  assert.deepEqual(c.products,M.equipment.products);
  const {data:g}=await s.request('/api/products?lightType=softbox&shape=strip&size=30x120&limit=1');
  assert.equal(g.categories.length,11);assert.equal(g.items.length,1);assert.ok(g.total>1);
  const next=await s.request('/api/products?lightType=softbox&shape=strip&size=30x120&limit=1&offset=1');
  assert.notEqual(g.items[0].id,next.data.items[0].id);
  const {data:detail}=await s.request('/api/products?model=QR-P90');
  assert.ok(detail.lightTypes.includes('softbox'));
  assert.equal(detail.product.sizeCm,90);
  assert.equal((await s.request('/api/products?limit=0')).status,400);
  assert.equal((await s.request('/api/products?model=missing')).status,400);
  const catalogue=(await s.request('/api/cinema')).data;
  assert.deepEqual(catalogue,{default:'无',groups:M.cinema.summary()});
  assert.deepEqual(c.cinema,catalogue.groups);
  const ref=M.cinema.reference('蓝调暮光');
  assert.deepEqual((await s.request('/api/cinema?style=蓝调暮光')).data.reference,ref);
  assert.equal((await s.request('/api/cinema?style=无')).data.reference,null);
  assert.equal((await s.request('/api/cinema?style=missing')).status,400);
  const jpg=await fetch(s.address+'/cinema/蓝调暮光/01.jpg');
  if(hasPhoto('蓝调暮光','01.jpg')){
    assert.equal(jpg.status,200);assert.match(jpg.headers.get('content-type'),/^image\/jpeg/);
    assert.deepEqual(Buffer.from(await jpg.arrayBuffer()),await fs.readFile(path.join(__dirname,'../cinema/蓝调暮光/01.jpg')));
  }else assert.equal(jpg.status,404);
  const reused=await api.connect(s.server.address().port);
  assert.equal(reused.address,s.address);await reused.close();
  assert.ok((await s.request('/api/health')).data.app);
});

test('scene revisions, SSE, non-mutating exports, and scene import',{timeout:10000},async t=>{
  const s=await local(t);
  const stream=await fetch(s.address+'/api/events');
  const reader=stream.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer='';
  const event=async()=>{
    for(;;){
      while(!buffer.includes('\n\n')){
        const chunk=await reader.read();
        assert.equal(chunk.done,false);buffer+=chunk.value;
      }
      const i=buffer.indexOf('\n\n'),message=buffer.slice(0,i);
      buffer=buffer.slice(i+2);
      const line=message.split('\n').find(line=>line.startsWith('data: '));
      if(line)return JSON.parse(line.slice(6));
    }
  };
  try{
    assert.deepEqual(await event(),s.snapshot());
    const {data:first}=await s.request('/api/command','POST',
      {op:'light',patch:{lightType:'softbox',model:'QR-P90',sizeCm:88}},
      {'If-Match':'"0"','X-Oyster-Client':'test-panel'});
    assert.equal(first.revision,1);assert.equal(first.client,'test-panel');
    assert.deepEqual(await event(),first);
    const stale=await s.request('/api/scene','PUT',{lights:[]},{'If-Match':'0'});
    assert.equal(stale.status,409);assert.deepEqual(stale.data,first);
    const invalid=await s.request('/api/command','POST',{op:'light',patch:{model:'missing'}});
    assert.equal(invalid.status,400);assert.deepEqual(s.snapshot(),first);
    const exported=(await s.request('/api/export')).data;
    assert.equal(exported.lights[0].equipment.customSize,true);
    const raw={lights:[{lightType:'moonlight',name:'夜景月光'}]};
    const dry=(await s.request('/api/export','POST',raw)).data;
    assert.deepEqual(dry,O.exportScene(raw));
    const text=(await s.request('/api/describe','POST',dry)).data;
    assert.match(text.prompt,/夜景月光/);
    assert.deepEqual(s.snapshot(),first);
    const restored=(await s.request('/api/scene','PUT',dry,{'If-Match':'1'})).data;
    assert.equal(restored.revision,2);assert.deepEqual(restored.scene,M.scene(raw));
    assert.deepEqual(await event(),restored);
    assert.deepEqual((await s.request('/api/scene')).data,restored);
    assert.deepEqual((await s.request('/api/describe')).data,text);
  }finally{
    await reader.cancel();
  }
});

test('stdio MCP uses one shared scene, six tools and optimistic writes',{timeout:15000},async t=>{
  const s=await local(t);
  const child=spawn(process.execPath,[path.join(__dirname,'../mcp.js')],{
    env:{...process.env,OYSTER_LIGHT_PORT:String(s.server.address().port)},
    stdio:['pipe','pipe','inherit'],windowsHide:true});
  const output=createInterface({input:child.stdout})[Symbol.asyncIterator]();
  t.after(()=>{if(child.exitCode===null)child.kill();});
  let id=0;
  async function request(method,params={}){
    child.stdin.write(JSON.stringify({jsonrpc:'2.0',method,id:++id,params})+'\n');
    const response=JSON.parse((await output.next()).value);
    assert.equal(response.jsonrpc,'2.0');assert.equal(response.id,id);
    assert.ok(!response.error,JSON.stringify(response.error));return response.result;
  }
  const call=(name,args={})=>request('tools/call',{name,arguments:args});
  const init=await request('initialize',{protocolVersion:'2025-11-25',capabilities:{},clientInfo:{name:'tests',version:'1'}});
  assert.equal(init.protocolVersion,'2025-11-25');
  child.stdin.write(JSON.stringify({jsonrpc:'2.0',method:'notifications/initialized'})+'\n');
  assert.deepEqual(await request('ping'),{});
  const names=['oyster_catalog','oyster_products','oyster_scene','oyster_references','oyster_command','oyster_export'];
  assert.deepEqual((await request('tools/list')).tools.map(row=>row.name),names);
  assert.equal(tools.filter(x=>!x.annotations.readOnlyHint).length,1);
  assert.equal(Object.keys((await call('oyster_catalog')).structuredContent.types).length,15);
  const product=(await call('oyster_products',{model:'SB-FW-35160'})).structuredContent.product;
  const old=(await call('oyster_scene')).structuredContent;
  assert.equal(old.panel,s.address);assert.equal(old.revision,0);
  const edit={op:'light',patch:{lightType:'softbox',model:product.id,heightCm:145,rotationDeg:90},expectedRevision:0};
  assert.equal((await call('oyster_command',edit)).structuredContent.revision,1);
  assert.equal((await call('oyster_command',edit)).isError,true);
  const light=(await call('oyster_export')).structuredContent.lights[0];
  assert.equal(light.rotationDeg,90);assert.equal(light.equipment.activeDimensions.heightCm,145);
  assert.equal((await call('oyster_command',{op:'light',patch:{model:'unknown'}})).isError,true);
  for(const format of ['prompt','chat']){
    const msg=await call('oyster_export',{format,scene:{lights:[{name:'独立试算'}]}});
    assert.match(msg.content[0].text,/独立试算/);
  }
  assert.equal(s.snapshot().revision,1);assert.equal(s.snapshot().scene.lights[0].model,product.id);
  assert.deepEqual((await call('oyster_references')).structuredContent.images,[]);
  assert.deepEqual((await call('oyster_catalog')).structuredContent.cinema,M.cinema.summary());
  const chosen=await call('oyster_command',{op:'patch',patch:{cinematicStyle:'蓝调暮光'},expectedRevision:1});
  assert.equal(chosen.structuredContent.revision,2);
  const exported=(await call('oyster_export')).structuredContent;
  assert.deepEqual(exported.lights[0],light);
  assert.deepEqual(exported.cinematicReference,M.cinema.reference('蓝调暮光'));
  const refs=await call('oyster_references');
  const available=exported.cinematicReference.images.filter(f=>hasPhoto('蓝调暮光',f.file));
  const {missingFiles=[],message,...details}=refs.structuredContent;
  assert.deepEqual(details,{style:'蓝调暮光',...exported.cinematicReference});
  assert.deepEqual(missingFiles,exported.cinematicReference.images.filter(f=>!hasPhoto('蓝调暮光',f.file)).map(f=>f.file));
  const photos=refs.content.filter(item=>item.type==='image');
  assert.equal(photos.length,available.length);
  for(const [i,photo] of photos.entries()){
    assert.equal(photo.mimeType,'image/jpeg');
    const file=available[i].file;
    assert.deepEqual(Buffer.from(photo.data,'base64'),await fs.readFile(path.join(__dirname,'../cinema/蓝调暮光',file)));
  }
  const single=await call('oyster_references',{style:'发丝逆光',index:3});
  assert.equal(single.content.filter(item=>item.type==='image').length,hasPhoto('发丝逆光','04.jpg')?1:0);
  assert.deepEqual(single.structuredContent.images,[M.cinema.reference('发丝逆光').images[3]]);
  assert.equal((await call('oyster_references',{style:'missing'})).isError,true);
  assert.equal((await call('oyster_scene')).structuredContent.scene.cinematicStyle,'蓝调暮光');
  const relight={mode:'create',subject:'窗边的金属饰面',target:{x:630,y:428}};
  const pinned=await call('oyster_command',{op:'light',index:0,patch:{relight},expectedRevision:2});
  assert.equal(pinned.structuredContent.revision,3);
  assert.deepEqual((await call('oyster_export')).structuredContent.lights[0].paintIntent.relight,relight);
  assert.match((await call('oyster_export',{format:'prompt'})).content[0].text,/窗边的金属饰面/);
  assert.ok((await call('oyster_command',{op:'light',patch:{relight:{...relight,target:{x:8000,y:0}}}})).isError);
  const clear=await call('oyster_command',{op:'light',patch:{relight:{mode:'auto'}},expectedRevision:3});
  assert.equal(clear.structuredContent.revision,4);
  assert.equal((await call('oyster_export')).structuredContent.lights[0].relight,undefined);
  const discover=await request('server/discover');
  assert.ok(discover.supportedVersions.includes('2026-07-28'));
  assert.deepEqual((await request('tools/list',{_meta:{'io.modelcontextprotocol/protocolVersion':'2026-07-28'}})).tools.map(row=>row.name),names);
  const exited=once(child,'exit');child.stdin.end();assert.equal((await exited)[0],0);
  assert.equal((await s.request('/api/health')).data.revision,4);
});
