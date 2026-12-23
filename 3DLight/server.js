'use strict';
// Shared by the local control panel and the stdio MCP adapter. No external packages.
const http=require('node:http');
const fs=require('node:fs');
const path=require('node:path');
const {spawn}=require('node:child_process');
const M=require('./light'), O=require('./optics'), D=require('./describe'), C=require('./catalog-search');
const app='OysterLightLab/3DLight',version='1.1.0';
const host='127.0.0.1';
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8',
  '.css':'text/css; charset=utf-8','.svg':'image/svg+xml','.json':'application/json; charset=utf-8',
  '.txt':'text/plain; charset=utf-8','.webp':'image/webp','.jpg':'image/jpeg'};
const files=new Set(['index.html','panel.css','galaxy.webp','icon.svg','luminplanet.svg','gear.css','lighting.json','lighting-data.js',
  'vendor/three.min.js','vendor/three.LICENSE.txt','catalogue.js','light.js','optics.js','describe.js','stage.js',
  'atmosphere.js','textures.js','catalog-search.js','gear.js','controls.js','panel.js','oyster.js',
  'media.js','cinema-data.js','cinema.json','cinema.js','drawers.js','drawers.css']);
for(const mark of ['gear','cinema','effects'])files.add('planets/'+mark+'.svg');
for(const item of M.cinema.styles){
  for(const ref of item.references)files.add(item.folder+ref.file);
}
for(const product of Object.values(M.equipment.products)){
  for(const img of [product.image,product.seriesImage])if(img)files.add(img);
}
const err=(message,status=400)=>Object.assign(new Error(message),{status});
function portNumber(v=process.env.OYSTER_LIGHT_PORT||18463){
  const port=Number(v);
  if(!Number.isInteger(port)||port<1||port>65535)throw err('端口必须为 1 至 65535 的整数');
  return port;
}
function send(res,status,value) {
  res.writeHead(status,{'Content-Type':types['.json']});
  res.end(JSON.stringify(value));
}
async function json(req) {
  if(!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type']||''))throw err('请求体必须为 application/json',415);
  const max=2_000_000;
  if(Number(req.headers['content-length'])>max)throw err('请求体过大',413);
  let bytes=0; const chunks=[];
  for await(const chunk of req){
    if((bytes+=chunk.length)>max)throw err('请求体过大',413);
    chunks.push(chunk);
  }
  let body;
  try{body=JSON.parse(Buffer.concat(chunks).toString('utf8'));}catch{throw err('JSON 格式不正确');}
  if(!body||Array.isArray(body)||typeof body!=='object')throw err('需要 JSON 对象');
  return body;
}
function catalog() {return {...M.catalogue,...M.equipment,cinema:M.cinema.summary()};}
function search({lightType,shape,query,size,model,offset=0,limit=30}={}) {
  if(model) {
    if(!Object.hasOwn(M.equipment.products,model))throw err('没有该设备');
    const lightTypes=Object.keys(M.equipment.profiles).filter(k=>M.equipment.profiles[k].models.includes(model));
    return {lightTypes,product:M.equipment.products[model]};
  }
  if(!Number.isInteger(limit)||limit<1||limit>100||!Number.isInteger(offset)||offset<0)throw err('分页参数无效');
  const ids=C.find({lightType,shape,query,size});
  return {total:ids.length,offset,limit,items:C.summary(ids.slice(offset,offset+limit)),
    ...(lightType?{categories:C.categories(lightType)}:{})};
}
async function start(port=portNumber()){
  let scene=M.scene(), revision=0, client=null, address;
  const clients=new Set();
  const snapshot=()=>({revision,client,scene});
  const publish=()=>{
    const event='data: '+JSON.stringify(snapshot())+'\n\n';
    for(const res of clients)res.write(event);
  };
  async function route(req,res) {
    const method=req.method;
    res.setHeader('Cache-Control','no-store');
    res.setHeader('X-Content-Type-Options','nosniff');
    res.setHeader('Referrer-Policy','no-referrer');
    res.setHeader('Cross-Origin-Resource-Policy','same-origin');
    res.setHeader('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'; base-uri 'none'; object-src 'none'; frame-ancestors 'none'; form-action 'none'");
    const origin='http://'+req.headers.host;
    if(![address,'http://localhost:'+server.address().port].includes(origin)||
      (req.headers.origin&&req.headers.origin!==origin)||req.headers['sec-fetch-site']==='cross-site')throw err('仅接受本机同源请求',403);
    const url=new URL(req.url,address);
    if(url.origin!==address)throw err('地址无效',403);
    const route=url.pathname;
    if(route.startsWith('/api/')){
      if(method==='GET'){
        if(route==='/api/events'){
          res.writeHead(200,{'Content-Type':'text/event-stream; charset=utf-8','Connection':'keep-alive'});
          res.write('retry: 1500\ndata: '+JSON.stringify(snapshot())+'\n\n');
          clients.add(res);res.once('close',()=>clients.delete(res));return;
        }
        if(route==='/api/health')return send(res,200,{app,version,revision});
        if(route==='/api/scene')return send(res,200,snapshot());
        if(route==='/api/export')return send(res,200,O.exportScene(scene));
        if(route==='/api/describe')return send(res,200,D.describe(scene));
        if(route==='/api/cinema'){
          const style=url.searchParams.get('style');
          if(!style)return send(res,200,{default:M.cinema.none,groups:M.cinema.summary()});
          return send(res,200,{style,reference:M.cinema.reference(style)});
        }
        if(route==='/api/catalog')return send(res,200,catalog());
        if(route==='/api/products'){
          const args=Object.fromEntries(url.searchParams);
          for(const name of ['offset','limit'])if(name in args)args[name]=Number(args[name]);
          return send(res,200,search(args));
        }
      }
      if(method==='POST'&&['/api/describe','/api/export'].includes(route)){
        const s=O.importScene(await json(req));
        return send(res,200,route==='/api/describe'?D.describe(s):O.exportScene(s));
      }
      if((method==='PUT'&&route==='/api/scene')||(method==='POST'&&route==='/api/command')){
        const input=await json(req);
        const expected=req.headers['if-match'];
        if(expected!==undefined&&expected!==String(revision)&&expected!=='"'+revision+'"')return send(res,409,snapshot());
        const next=method==='PUT'?O.importScene(input):M.dispatch(scene,input);
        const id=req.headers['x-oyster-client'];
        client=typeof id==='string'&&/^[a-zA-Z0-9-]{1,80}$/.test(id)?id:null;
        scene=next;revision++;publish();return send(res,200,snapshot());
      }
      throw err('找不到接口或请求方法错误',404);
    }
    const file=route==='/'?'index.html':decodeURIComponent(route.slice(1));
    if(!files.has(file))throw err('找不到文件',404);
    if(!['GET','HEAD'].includes(method))throw err('请求方法错误',405);
    const content=await fs.promises.readFile(path.join(__dirname,file));
    res.writeHead(200,{'Content-Type':types[path.extname(file)],'Content-Length':content.length});
    res.end(method==='HEAD'?undefined:content);
  }
  const server=http.createServer({requestTimeout:15000,headersTimeout:10000},(req,res)=>{
    route(req,res).catch(e=>{
      if(!res.headersSent&&!res.destroyed)send(res,e.code==='ENOENT'?404:e.status||400,{error:e.code==='ENOENT'?'资源不可用':e.message});
    });
  });
  await new Promise((resolve,reject)=>{
    server.once('error',reject);
    server.listen(port,host,()=>{address='http://'+host+':'+server.address().port;server.removeListener('error',reject);resolve();});
  });
  const tick=setInterval(()=>{for(const res of clients)res.write(': keepalive\n\n');},15000);
  tick.unref();
  function close(){
    clearInterval(tick);for(const res of clients)res.end();
    return new Promise(resolve=>{server.close(resolve);server.closeAllConnections();});
  }
  return {server,address,close,snapshot};
}
async function connect(port=portNumber()) {
  try {return await start(port);}
  catch(error) {
    if(error.code!=='EADDRINUSE')throw error;
    const address='http://'+host+':'+port;
    try{
      const r=await fetch(address+'/api/health',{signal:AbortSignal.timeout(2500),redirect:'error'});
      const info=await r.json();
      if(info.app===app&&info.version===version)return {address,close:async()=>{}};
    }catch{}
    throw err('端口 '+port+' 已被其他服务使用，可通过 OYSTER_LIGHT_PORT 另选端口');
  }
}
if(require.main===module){
  connect().then(r=>{
    console.log(app+'   '+r.address);
    if(process.argv.includes('--open')){
      const program=process.platform==='win32'?'explorer.exe':process.platform==='darwin'?'open':'xdg-open';
      const child=spawn(program,[r.address],{windowsHide:true,detached:true,stdio:'ignore'});
      child.on('error',()=>console.error('请在浏览器打开 '+r.address));child.unref();
    }
    if(r.server){
      console.log('Press Ctrl+C to stop.');
      for(const name of ['SIGTERM','SIGINT'])process.once(name,()=>r.close());
    }
  }).catch(e=>{console.error(e.message);process.exitCode=1;});
}
module.exports={version,app,start,connect,portNumber,search,catalog};
