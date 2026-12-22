'use strict';
// One localhost UI for the document snapshot, a stateless model call and explicit MCP writes.
const http=require('node:http'),path=require('node:path'),fs=require('node:fs/promises');
const {randomUUID}=require('node:crypto'),{spawn}=require('node:child_process');
const ps=require('./lib/photoshop'),A=require('./lib/astra');
const {Experience}=require('./lib/experience');
const optics=require('../3DLight/optics'),light=require('../3DLight/light'),stage=require('../3DLight/server');
const app='OysterLightLab/LightPaint',version='1.2.0-rc.1';
const portNumber=()=>stage.portNumber(process.env.OYSTER_PAINT_PORT||18464);
const root=path.join(__dirname,'..');
const assets=new Map(['index.html','style.css','paint.js','review.js','review-panel.js','app.js','assets/studio.png','assets/example.json','assets/yggdrasil.svg','assets/agpicasso.svg'].map(f=>['/'+f,path.join(__dirname,f)]));
assets.set('/logo.svg',path.join(root,'3DLight/icon.svg'));
const mime={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8',
  '.svg':'image/svg+xml','.png':'image/png','.json':'application/json; charset=utf-8'};
const problem=(msg,status=400)=>Object.assign(Error(msg),{status});
function send(res,value,status=200){
  if(res.destroyed)return;
  res.writeHead(status,{'Content-Type':mime['.json']});res.end(JSON.stringify(value));
}
async function json(req){
  if(!/^application\/json(\s*;|$)/i.test(req.headers['content-type']||''))throw problem('需要 JSON',415);
  const chunks=[];let bytes=0;
  for await(const part of req){
    bytes+=part.length;
    if(bytes>2_000_000)throw problem('请使用小于 2 MB 的 JSON 文件。',413);
    chunks.push(part);
  }
  try{const j=JSON.parse(Buffer.concat(chunks).toString('utf8'));if(j&&typeof j==='object'&&!Array.isArray(j))return j;}catch{}
  throw problem('无效的 JSON 文件。');
}
// Resolve references from the known local catalogue only. Ignore file paths and model instructions in imported JSON.
async function referenceFiles(scene){
  const item=light.cinema.find(scene?.cinematicStyle);
  if(!item)return [];
  const images=[];
  for(const img of item.references){
    const file=path.join(root,'3DLight',item.folder,img.file);
    try{const pixels=await fs.readFile(file);if(pixels[0]===255&&pixels[1]===216)images.push({pixels,observe:img.observe});}catch{}
  }
  return images;
}
function normalize(scene){
  if(!scene||!Array.isArray(scene.lights))throw problem('请选择 LuminPlanet 导出的场景 JSON。');
  return optics.exportScene(optics.importScene(scene));
}
async function start(port=portNumber(),options={}){
  const studio=options.studio||new ps.Studio(),key=randomUUID();
  const memory=options.memory||new Experience(options.generate?null:undefined);
  let stageLink=options.stage||null,address,pending,modelJob;
  async function connect3d(){
    if(!stageLink){
      if(!pending)pending=stage.connect().finally(()=>{pending=null;});
      stageLink=await pending;
    }
    return stageLink;
  }
  const preview=async(s)=>({
    version:s.version,document:s.document,token:s.token,
    image:s.pixels.toString('base64'),selection:s.selected?.toString('base64')||null
  });
  async function action(route,body,res){
    if(route==='status')return studio.status();
    if(route==='experience')return memory.snapshot();
    if(route==='experience/save'){
      if(modelJob)throw problem('请先完成本轮绘光。',409);
      return memory.save(body.profile,body.revision);
    }
    if(route==='capture'){
      const src=await studio.capture();memory.clear();return preview(src);
    }
    if(route==='clear'){
      if(body.token&&body.token===studio.current?.token&&!studio.busy){studio.current=null;memory.clear();}
      return {ok:true};
    }
    if(route==='stage')return {url:(await connect3d()).address};
    if(route==='scene'){
      let source=body.scene,revision=null;
      if(!source){
        const link=await connect3d();
        const response=await fetch(link.address+'/api/scene',{redirect:'error',signal:AbortSignal.timeout(4500)}).catch(()=>{
          stageLink=null;throw problem('请先打开联动版 3D 打光，或导入本机 JSON。');
        });
        if(!response.ok)throw problem('读取 3D 打光失败。');
        const snapshot=await response.json();
        revision=snapshot.revision;
        if(Number.isInteger(body.since)&&body.since===revision)return {unchanged:true,revision};
        source=snapshot.scene;
      }
      const exported=normalize(source);
      return {revision,scene:optics.importScene(exported),lights:exported.lights.flatMap((l,i)=>l.active?[{
        source:i+1,name:l.name,type:l.typeName,direction:l.geometry.directionZh,color:l.lightColor,
        intensity:l.intensity,quality:l.lightQuality.summary,dimensions:l.equipment?.activeDimensions?.label,
        description:l.lightingEffectDescription,subjectDistanceM:l.subjectDistanceM
      }]:[]),environment:exported.agentGuidance.environment,style:exported.cinematicStyle,refs:(await referenceFiles(exported)).length};
    }
    if(route==='cancel'){
      if(modelJob&&modelJob.id===body.id)modelJob.controller.abort();
      return {ok:true};
    }
    if(route==='generate'){
      if(modelJob)throw problem('Astra 正在处理另一个请求。',409);
      const controller=new AbortController();
      modelJob={controller,id:body.id};
      res.once('close',()=>controller.abort());
      try{
        const src=body.token==='sample'?{pixels:await fs.readFile(assets.get('/assets/studio.png')),document:{width:1600,height:1240}}:studio.snapshot(body.token);
        const scene=body.scene?normalize(body.scene):null;
        const refs=scene&&body.useReferences===true?await referenceFiles(scene):[];
        const input={width:src.document.width,height:src.document.height,clip:!!(body.clip&&src.document.selection),
          message:body.message,pixels:src.pixels,scene,references:refs};
        const context=await memory.prepare(input,body.token,body,src);
        let result;
        try{result=await (options.generate||A.generate)(input,{signal:controller.signal});}
        catch(e){if(!controller.signal.aborted)await memory.failed(context).catch(()=>{});throw e;}
        if(body.token!=='sample')studio.snapshot(body.token);
        const review=await memory.finish(context,src,input,result);
        return {...result,...review,referenceCount:refs.length};
      }finally{modelJob=null;}
    }
    if(route==='apply'){
      if(modelJob)throw problem('请先完成或取消绘光预览。',409);
      if(body.confirm!==true)throw problem('请确认写入 Photoshop。');
      const plan=require('./paint').validate(body.plan);
      if(!plan.layers.some(l=>l.visible&&l.opacity>0)||!(body.gain>0&&body.gain<=100))throw problem('请先打开一个可见的光照层。');
      const token=body.token==='sample'?(await studio.capture(true)).token:body.token;
      return studio.apply({token,plan,gain:body.gain,clip:body.clip});
    }
    throw problem('找不到操作。',404);
  }
  async function route(req,res){
    res.setHeader('Cache-Control','no-store');res.setHeader('X-Content-Type-Options','nosniff');
    res.setHeader('Referrer-Policy','no-referrer');res.setHeader('Cross-Origin-Resource-Policy','same-origin');
    res.setHeader('Content-Security-Policy',"default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; object-src 'none'");
    const origin='http://'+req.headers.host;
    if(![address,'http://localhost:'+server.address().port].includes(origin)||(req.headers.origin&&req.headers.origin!==origin))throw problem('仅支持本机同源访问。',403);
    const url=new URL(req.url,origin);
    if(url.origin!==origin)throw problem('地址无效。',403);
    const route=url.pathname;
    if(route.startsWith('/api/')){
      if(req.headers['sec-fetch-site']==='cross-site')throw problem('仅支持本机访问。',403);
      if(req.method==='GET'&&route==='/api/health')return send(res,{app,version});
      if(req.method==='GET'&&route==='/api/init'){
        const mcp=await studio.client.connect().catch(e=>({error:e.message}));
        return send(res,{app,version,key,engine:options.generate?'fixture':A.engine(),model:A.model,mcp});
      }
      if(req.method!=='POST'||req.headers['x-oyster-paint']!==key)throw problem('连接已过期，请刷新页面。',403);
      return send(res,await action(route.slice(5),await json(req),res));
    }
    if(!['GET','HEAD'].includes(req.method))throw problem('请求方法无效。',405);
    const file=assets.get(route==='/'?'/index.html':route);
    if(!file)throw problem('找不到页面。',404);
    const bytes=await fs.readFile(file);
    res.writeHead(200,{'Content-Type':mime[path.extname(file)],'Content-Length':bytes.length});
    res.end(req.method==='HEAD'?undefined:bytes);
  }
  const server=http.createServer({requestTimeout:30000,headersTimeout:15000},(req,res)=>{
    route(req,res).catch(err=>{
      if(!res.headersSent&&!res.destroyed)send(res,{error:err.code==='ENOENT'?'缺少本机资源，请检查安装文件。':err.message},err.status||400);
    });
  });
  await new Promise((resolve,reject)=>{
    server.once('error',reject);server.listen(port,'127.0.0.1',()=>{
      address='http://127.0.0.1:'+server.address().port;
      server.removeListener('error',reject);resolve();
    });
  });
  async function close(){
    modelJob?.controller.abort();studio.close();
    if(stageLink?.server)await stageLink.close();
    return new Promise(resolve=>{server.close(resolve);server.closeAllConnections();});
  }
  return {server,address,close};
}
async function connect(port=portNumber()){
  try{return await start(port);}
  catch(err){
    if(err.code!=='EADDRINUSE')throw err;
    const address='http://127.0.0.1:'+port;
    const ping=await fetch(address+'/api/health',{signal:AbortSignal.timeout(3000),redirect:'error'}).then(r=>r.json()).catch(()=>null);
    if(ping?.app===app&&ping?.version===version)return {address};
    throw Error('本机端口被占用，请设置 OYSTER_PAINT_PORT 后重试。');
  }
}
if(require.main===module)connect().then(s=>{
  console.log('OysterLightLab · AgPicasso    '+s.address);
  if(process.argv.includes('--open')){
    const launcher=process.platform==='win32'?'explorer.exe':process.platform==='darwin'?'open':'xdg-open';
    const child=spawn(launcher,[s.address],{detached:true,stdio:'ignore',windowsHide:true});
    child.on('error',()=>console.log('请打开 '+s.address));child.unref();
  }
  if(s.server){
    console.log('Keep this window open. Press Ctrl+C to stop.');
    for(const key of ['SIGINT','SIGTERM'])process.once(key,()=>s.close());
  }
}).catch(e=>{console.error(e.message);process.exitCode=1;});
module.exports={app,version,start,connect,referenceFiles,normalize};
