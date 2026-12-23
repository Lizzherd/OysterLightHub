'use strict';
// One localhost UI for the document snapshot, a stateless model call and explicit MCP writes.
const http=require('node:http'),path=require('node:path'),fs=require('node:fs/promises');
const {randomUUID}=require('node:crypto'),{spawn}=require('node:child_process');
const ps=require('./lib/photoshop'),A=require('./lib/astra');
const {Experience}=require('./lib/experience'),Proof=require('./lib/proof');
const Apollo=require('../Apollo/bridge'),Paint=require('./paint'),png=require('./lib/png');
const optics=require('../3DLight/optics'),light=require('../3DLight/light'),stage=require('../3DLight/server');
const Critique=require('./lib/critique');
const Native=require('./lib/native'),Atlas=require('../Apollo/atlas');
const app='OysterLightLab/LightPaint',version='1.5.0';
const portNumber=()=>stage.portNumber(process.env.OYSTER_PAINT_PORT||18464);
const root=path.join(__dirname,'..');
const assets=new Map(['index.html','style.css','precision.js','adjustments.js','proof-panel.js','paint.js','review.js','review-panel.js','app.js','assets/studio.png','assets/example.json','assets/yggdrasil.svg','assets/agpicasso.svg'].map(f=>['/'+f,path.join(__dirname,f)]));
for(const {icon} of require('./assets/yggdrasil-branches.json')){
  assets.set('/assets/yggdrasil/'+icon,path.join(__dirname,'assets','yggdrasil',icon));
}
for(const file of Apollo.assets)assets.set('/apollo/'+file,path.join(root,'Apollo',file));
assets.set('/logo.svg',path.join(root,'3DLight/icon.svg'));
const mime={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8',
  '.svg':'image/svg+xml','.png':'image/png','.json':'application/json; charset=utf-8'};
const problem=(msg,status=400)=>Object.assign(Error(msg),{status});
function send(res,value,status=200){
  if(res.destroyed)return;
  res.writeHead(status,{'Content-Type':mime['.json']});res.end(JSON.stringify(value));
}
// The local page sends a stripped preview and RGBA pixels from the same
// oriented bitmap in one request. Reject the complete import on truncation.
async function rawImport(req){
  if(req.headers['content-type']!=='application/octet-stream')throw problem('无效的本机原图格式。',415);
  const total=Number(req.headers['content-length']);
  if(!Number.isSafeInteger(total)||total<44||total>494000012)throw problem('本机图片过大或不完整。',413);
  const prefix=Buffer.alloc(12);
  let image,bytes,document,n=0;
  for await(const part of req){
    let i=0;
    if(n<12){
      i=Math.min(part.length,12-n);
      part.copy(prefix,n,0,i);n+=i;
      if(n<12)continue;
      const width=prefix.readUInt32BE(0),height=prefix.readUInt32BE(4),size=prefix.readUInt32BE(8);
      document={width,height};
      Native.checkSize(document);
      if(Math.min(width,height)<32||size>14000000||size<32||size+12+width*height*4!==total)
        throw problem('请检查本机原图的尺寸。');
      image={...document,data:new Uint8ClampedArray(width*height*4)};
      bytes=Buffer.allocUnsafe(size);
    }
    if(n+part.length-i>total)throw problem('本机原图数据溢出。');
    if(n<12+bytes.length){
      const k=Math.min(part.length-i,12+bytes.length-n);
      part.copy(bytes,n-12,i,i+k);i+=k;n+=k;
    }
    if(i<part.length){
      image.data.set(part.subarray(i),n-12-bytes.length);
      n+=part.length-i;
    }
  }
  if(n!==total)throw problem('本机原图数据不完整。');
  let name='本机图片';
  try{name=decodeURIComponent(req.headers['x-oyster-name']||name);}catch{}
  return {bytes,name,original:{image,clip:null}};
}

async function json(req,photo=false,restore=false){
  if(!/^application\/json(\s*;|$)/i.test(req.headers['content-type']||''))throw problem('需要 JSON',415);
  const chunks=[];let bytes=0;
  for await(const part of req){
    bytes+=part.length;
    if(bytes>(restore?32_000_000:photo?18_500_000:2_000_000))throw problem(restore?'含分割快照的请求请控制在 32 MB 内。':photo?'预览图过大。':'请使用小于 2 MB 的 JSON 文件。',413);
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
  const apollo=options.apollo||new Apollo.Worker({disabled:!!options.generate||process.env.OYSTER_APOLLO==='0'});
  let local=null,practice=null;
  async function snapshot(token){
    if(token==='sample'){
      if(!practice){
        const pixels=await fs.readFile(assets.get('/assets/studio.png'));
        practice={token:'sample',pixels,image:png.decode(pixels),document:{width:1600,height:1240}};
      }
      return practice;
    }
    if(local&&local.token===token)return local;
    return studio.snapshot(token);
  }
  async function sameSource(src,token){
    const current=await snapshot(token);
    // Some hosts return a fresh wrapper around the same immutable snapshot.
    return current===src||(current.pixels===src.pixels&&current.image===src.image&&current.token===src.token);
  }
  async function originalFor(src){
    const doc=src.document;
    if(!src.image)src.image=png.decode(src.pixels);
    if(doc.width===src.image.width&&doc.height===src.image.height)return src.image;
    if(src.native)return src.native.image;
    if(doc.local||!studio.original)throw problem('请重新导入完整的原图后使用全图精细模式。');
    return (await studio.original(src.token)).image;
  }
  function setAtlas(src,result,mode){
    src.image.apollo=result.map;
    src.regions=result;
    src.apolloMode=mode;
    return result.report;
  }
  async function analyze(src,token,value,options={}){
    const mode=value??src.apolloMode??'auto';
    if(!['auto','full','quick'].includes(mode))throw problem('请选择有效的分割精度。');
    if(src.regions&&mode===src.apolloMode&&!options.force)return src.regions.report;
    if(!src.image)src.image=png.decode(src.pixels);
    const doc=src.document,large=doc.width>src.image.width||doc.height>src.image.height;
    const detailed=mode==='full'||(mode==='auto'&&large);
    const original=detailed?await originalFor(src):null;
    const analysis=await apollo.prepare(src,original);
    if(!await sameSource(src,token))throw problem('照片已切换，已放弃上一张标注。',409);
    if(detailed&&!analysis.map.native)throw problem('未能取得原图标注，请重试或手动选择快速预览。',422);
    const report={...analysis.report,mode,refinement:analysis.report.refinement||
      {mode:large?'overview':'native',width:src.image.width,height:src.image.height,tiles:0}};
    return setAtlas(src,{...analysis,report},mode);
  }
  function clearPhoto(){
    apollo.clear();memory.clear();local=null;practice=null;
  }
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
    if(route==='import'||route==='import-native'){
      if(modelJob||studio.busy)throw problem('请先完成本轮操作。',409);
      const original=route==='import-native'?body.original:null;
      if(!original&&(typeof body.image!=='string'||body.image.length>18000000))throw problem('请选择长边不超过 1800 像素的预览图。');
      const bytes=original?body.bytes:Buffer.from(body.image,'base64');
      if(bytes.length<32||bytes.readUInt32BE(16)>1800||bytes.readUInt32BE(20)>1800)throw problem('照片尺寸不受支持。');
      const image=png.decode(bytes);
      if(Math.min(image.width,image.height)<32)throw problem('照片短边至少需要 32 像素。');
      const size=original?original.image:image;
      if(Math.abs(image.width*size.height-image.height*size.width)>Math.max(size.width,size.height)||
        image.width>size.width||image.height>size.height)throw problem('原图与预览图尺寸不匹配。');
      const name=typeof body.name==='string'?path.basename(body.name).slice(0,120):'本机图片';
      clearPhoto();
      studio.current=null;
      local={token:randomUUID(),version:'local',native:original,document:{name,width:size.width,height:size.height,
        local:true,selection:false},pixels:png.encode(image),image};
      return preview(local);
    }
    if(route==='archive'){
      if(modelJob||studio.busy)throw problem('请等待当前操作完成。',409);
      const src=await snapshot(body.token);
      if(!src.regions||body.signature!==src.regions.report.signature)throw problem('标注已变化，请重新读取。');
      const archive=Atlas.exportMap(src.regions);
      if(JSON.stringify(archive).length>28000000)throw problem('原图标注过大，请改用普通方案并保留分层 PSD。');
      return archive;
    }
    if(route==='restore'){
      if(modelJob||studio.busy)throw problem('请等待当前操作完成。',409);
      const src=await snapshot(body.token);
      const original=body.archive?.native?await originalFor(src):null;
      const restored=Atlas.replay(src,original,body.archive);
      if(body.signature!==restored.report.signature)throw problem('标注与绘光方案不一致。');
      Paint.bindAreas(Paint.validate(body.plan),restored.map);
      if(!await sameSource(src,body.token))throw problem('照片已切换，已放弃上一张标注。',409);
      const nextMode=original?'full':'quick';
      restored.report.mode=nextMode;
      return setAtlas(src,restored,nextMode);
    }
    if(route==='segment'){
      if(modelJob||studio.busy)throw problem('请等待当前计算完成。',409);
      const src=await snapshot(body.token);
      return analyze(src,body.token,body.mode);
    }
    if(route==='capture'){
      if(modelJob)throw problem('请先完成本轮绘光。',409);
      const src=await studio.capture();clearPhoto();return preview(src);
    }
    if(route==='clear'){
      if(body.token&&(body.token===studio.current?.token||body.token===local?.token)&&!studio.busy){studio.current=null;clearPhoto();}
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
        description:l.lightingEffectDescription,subjectDistanceM:l.subjectDistanceM,intent:l.paintIntent,setup:l.setupDescription
      }]:[]),environment:exported.agentGuidance.environment,style:exported.cinematicStyle,refs:(await referenceFiles(exported)).length};
    }
    if(route==='cancel'){
      if(modelJob&&modelJob.id===body.id)modelJob.controller.abort();
      return {ok:true};
    }
    if(route==='critique'){
      if(modelJob||studio.busy)throw problem('请先完成当前操作。',409);
      if(body.confirm!==true)throw problem('请确认将原片预览和 Photoshop 校样交给 Astra。');
      if(body.token==='sample'||body.token===local?.token)throw problem('全图复核需要从 Photoshop 读取的照片。');
      const controller=new AbortController(),signal=controller.signal;
      modelJob={controller,id:body.id};
      res.once('close',()=>controller.abort());
      try{
        const src=await snapshot(body.token),plan=Paint.validate(body.plan);
        const {gain,clip}=body,scene=body.scene?normalize(body.scene):null,paintMode=Paint.paintMode(body.paintMode);
        if(!Number.isFinite(gain)||gain<=0||gain>100||typeof clip!=='boolean'||(clip&&!src.document.selection))
          throw problem('请检查整体强度与选区。');
        if(!src.image)src.image=png.decode(src.pixels);
        Paint.bindAreas(plan,src.image.apollo);
        Critique.check(plan,scene);
        const confirmCurrent=async()=>{
          signal.throwIfAborted();
          if(!await sameSource(src,body.token))throw problem('照片已切换，请重新复核。',409);
        };
        const before=await studio.overview({token:src.token,plan,gain,clip});
        await confirmCurrent();
        const prior=Critique.readings(src,before,plan,{gain,clip,scene});
        await confirmCurrent();
        const answer=await (options.critique||A.critique)({pixels:src.pixels,after:prior.bytes,
          reading:prior.reading,plan,scene,clip,gain,paintMode,allowWindow:body.allowWindow===true,message:body.message,detail:body.detail},{signal});
        await confirmCurrent();
        const result=Critique.revise(plan,answer,scene,{allowWindow:body.allowWindow===true,attenuation:prior.reading.attenuation});
        Paint.bindAreas(result.plan,src.image.apollo);
        const proof=result.changed?await studio.overview({token:src.token,plan:result.plan,gain,clip}):before;
        if(!result.changed&&studio.verify)await studio.verify(src.token);
        await confirmCurrent();
        const reading=result.changed?Critique.readings(src,proof,result.plan,{gain,clip,scene,checksOnly:true}).reading:prior.reading;
        return {...result,previous:prior.reading,reading,before:before.pixels,after:result.changed?proof.pixels:null};
      }finally{modelJob=null;}
    }
    if(route==='overview'){
      if(modelJob||studio.busy)throw problem('请先完成当前操作。',409);
      if(body.token==='sample'||body.token===local?.token)throw problem('请先从 Photoshop 读取原片。');
      const src=await snapshot(body.token);
      const plan=Paint.validate(body.plan);
      Paint.bindAreas(plan,src.image?.apollo);
      const result=await studio.overview({token:src.token,plan,gain:body.gain,clip:body.clip});
      if(!await sameSource(src,body.token))throw problem('照片已切换，本次校样已丢弃。',409);
      return result;
    }
    if(route==='proof'||route==='refine'){
      if(modelJob||studio.busy)throw problem('请先完成本轮试画。',409);
      if(route==='refine'&&body.confirm!==true)throw problem('请先确认将当前局部交给 Astra。');
      const controller=new AbortController(),signal=controller.signal;
      modelJob={controller,id:body.id};
      res.once('close',()=>controller.abort());
      try{
        const src=await snapshot(body.token);
        if(!src.image)src.image=png.decode(src.pixels);
        const paintMode=Paint.paintMode(body.paintMode);
        const args=Proof.request(src,body);
        const view=await Proof.proof(studio,src,args);
        if(!await sameSource(src,body.token))throw problem('照片已切换，请重新试画。',409);
        signal.throwIfAborted();
        if(route==='proof')return Proof.clientView(view);
        const scene=body.scene?normalize(body.scene):null;
        const layer=args.plan.layers[args.index];
        if(scene&&[layer.source,...(layer.supports||[])].some(k=>k&&!scene.lights[k-1]?.active))
          throw problem('所选图层的灯光已关闭，请更新绘光方案。');
        const edit=await (options.refine||A.refine)({pixels:src.pixels,scene,view,layer,
          detail:body.detail,message:body.message,paintMode},{signal});
        signal.throwIfAborted();
        if(!await sameSource(src,body.token))throw problem('照片已切换，已放弃精修。',409);
        const result=Proof.patch(args,view,edit);
        const revised=result.changed?await Proof.proof(studio,src,{...args,plan:result.plan}):view;
        signal.throwIfAborted();
        if(!await sameSource(src,body.token))throw problem('照片已切换，已放弃精修。',409);
        return {...result,previous:view.metrics,proof:Proof.clientView(revised)};
      }finally{modelJob=null;}
    }
    if(route==='generate'){
      if(modelJob)throw problem('Astra 正在处理另一个请求。',409);
      const controller=new AbortController();
      modelJob={controller,id:body.id};
      res.once('close',()=>controller.abort());
      try{
        const src=await snapshot(body.token);
        const scene=body.scene?normalize(body.scene):null;
        const paintMode=Paint.paintMode(body.paintMode);
        const refs=scene&&body.useReferences===true?await referenceFiles(scene):[];
        const input={width:src.document.width,height:src.document.height,clip:!!(body.clip&&src.document.selection),
          message:body.message==null||typeof body.message==='string'&&!body.message.trim()?Paint.defaultRequest(paintMode,scene):body.message,paintMode,pixels:src.pixels,scene,references:refs};
        const useApollo=body.apollo?.enabled!==false&&(body.apollo?.enabled===true||body.token!=='sample'&&apollo.info().ready);
        if(useApollo){
          const report=await analyze(src,body.token,body.apollo?.mode);
          if(body.apollo?.signature&&report.signature!==body.apollo.signature)throw problem('区域已变化，请刷新标注后重新生成。');
          input.apollo=Apollo.guidance(report,body.apollo?.edits);
        }
        controller.signal.throwIfAborted();
        const context=await memory.prepare(input,body.token,body,src);
        let result;
        try{result=await (options.generate||A.generate)(input,{signal:controller.signal});}
        catch(e){if(!controller.signal.aborted)await memory.failed(context).catch(()=>{});throw e;}
        if(!await sameSource(src,body.token))throw problem('照片已切换，请重新生成。',409);
        Paint.bindAreas(result.plan,input.apollo&&src.image?.apollo,true);
        const review=await memory.finish(context,src,input,result);
        return {...result,...review,paintMode,referenceCount:refs.length,apolloUsed:!!input.apollo};
      }finally{modelJob=null;}
    }
    if(route==='apply'){
      if(modelJob)throw problem('请先完成或取消绘光预览。',409);
      if(body.confirm!==true)throw problem('请确认写入 Photoshop。');
      const plan=require('./paint').validate(body.plan);
      if(!plan.layers.some(l=>l.visible&&l.opacity>0)||!(body.gain>0&&body.gain<=100))throw problem('请先打开一个可见的光照层。');
      if(body.token===local?.token&&local)throw problem('本机打开的图片只能预览。要写入，请先在 Photoshop 中打开并读取同一张原片。');
      const src=await snapshot(body.token);
      Paint.bindAreas(plan,src.image?.apollo);
      const target=body.token==='sample'?await studio.capture(true):src;
      if(body.token==='sample'&&src.image?.apollo){
        if(target.image.width!==src.image.width||target.image.height!==src.image.height)throw problem('练习文档尺寸有变化。');
        target.image.apollo=src.image.apollo;
      }
      const token=target.token;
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
        return send(res,{app,version,key,engine:options.generate?'fixture':A.engine(),model:A.model,mcp,apollo:apollo.info()});
      }
      if(req.method!=='POST'||req.headers['x-oyster-paint']!==key)throw problem('连接已过期，请刷新页面。',403);
      const body=route==='/api/import-native'?await rawImport(req):await json(req,route==='/api/import',route==='/api/restore');
      return send(res,await action(route.slice(5),body,res));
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
    modelJob?.controller.abort();apollo.close();studio.close();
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
