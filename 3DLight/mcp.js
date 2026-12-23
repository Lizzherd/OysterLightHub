'use strict';
// Local, newline-delimited JSON-RPC. All diagrams, lighting calculations and edits stay local.
const readline=require('node:readline');
const fs=require('node:fs/promises'),path=require('node:path');
const api=require('./server');
const M=require('./light');
const {types,presets,effects,quick,modes,textures}=M.catalogue;
const modern='2026-07-28',legacy=['2025-11-25','2025-06-18','2025-03-26','2024-11-05'];
const serverInfo={name:'oyster-light-lab',title:'OysterLightLab 3D灯光',version:api.version};
const instructions='先调用 oyster_catalog 查询类型与预设，再用 oyster_products 按形状和尺寸找型号。通过 oyster_command 修改本机当前场景，oyster_export 导出绘光信息。若 cinematicStyle 有选中的电影光感，用 oyster_references 查看该组参考图，只借鉴光线。此服务只操作布光面板。';
const dict=(properties,required=[])=>({type:'object',properties,required,additionalProperties:false});
const str=(description,values)=>({type:'string',description,...(values?{enum:values}:{})});
const num=(description,minimum,maximum)=>({type:'number',description,minimum,maximum});
const index={type:'integer',minimum:0,maximum:M.maxLights-1,description:'光源编号从 0 开始，省略表示当前选择'};
const lightType=str('光源类型',Object.keys(types));
const lightProps={
  name:str('光源名称'),
  relight:{...dict({mode:str('create 在原片没有光源时也主动造光。auto 清除本灯的造光指定',['auto','create']),
    subject:{...str('照片中的受光对象或部位'),minLength:1,maxLength:80},
    target:dict({x:num('原片从左到右',0,1000),y:num('原片从上到下',0,1000)},['x','y'])},['mode']),
    description:'整项替换。受光点可选，光源位置仍由三维角度和距离决定。'},lightType,model:str('使用 oyster_products 返回的 id，必须与类型相配'),
  lightColor:str('六位十六进制 RGB'),colorMode:str('色彩输入模式',['color','temperature']),
  colorTemperature:num('色温 K',2000,11000),intensity:num('相对亮度百分比',0,150),texture:str('投影纹理',Object.keys(textures)),
  horizontalAngle:num('水平角，从正前向右',0,360),verticalAngle:num('极角，从正上方向下',0,360),
  distance:num('场景距离，乘 metersPerUnit 得米数',3,12),
  sizeCm:num('直径、方形边长或矩形宽，厘米',...M.sizeLimits),
  heightCm:num('矩形、条形及柔光屏的高度，厘米',...M.sizeLimits),
  rotationDeg:num('正看出光面时顺时针角度',0,360),
  grid:{type:'boolean',description:'模拟格栅控光'},diffusion:str('前布扩散',['open','front','double']),
  focus:str('调焦抛物反光罩档位',['spot','balanced','flood']),
  fillPercent:num('两轴有效照满比例',1,100),beamAngle:num('可变焦灯的光束全角，须在该款范围内',1,179)
};
const filmStyle=str('单选电影光感中文名，来自 oyster_catalog 的 cinema 列表。“无”关闭电影模式。',M.cinema.names);
const sceneInfo='标准场景含 lights 数组、selected、metersPerUnit、skylight、cloud、fog、weather、dispersion、darken、cinematicStyle、lossless、renderMode。';
function tool(name,description,inputSchema,write=false){
  return {name,description,inputSchema,annotations:{readOnlyHint:!write,destructiveHint:false,openWorldHint:false}};
}
const tools=[
  tool('oyster_catalog','列出光源、纹理、效果、快捷角度与 17 套布光配置。',dict({})),
  tool('oyster_products','查询型号和分形状尺寸表。传 model 取详细规格、产品图路径与来源。按厘米检索，例如 size 为 30×120。',dict({
    lightType,model:str('精确型号 id'),shape:str('附件形状',Object.keys(M.equipment.shapes)),query:str('搜索型号或尺寸'),
    size:str('尺寸 cm，方形写作 60×60，圆形写作 90'),offset:{type:'integer',minimum:0},limit:{type:'integer',minimum:1,maximum:100}
  })),
  tool('oyster_scene','读取面板地址、场景和 revision。'+sceneInfo,dict({})),
  tool('oyster_references','读取当前电影光感的四张本地参考图和观察提示。可显式指定 style 或选择某一张。仅参考光线，保持原图固有色。',dict({
    style:filmStyle,index:{type:'integer',minimum:0,maximum:3,description:'省略读取四张参考图，0 至 3 表示按顺序读取单张'}
  })),
  tool('oyster_command','修改面板。light 用 patch，add 用 light，effect 用 key 和 patch（enabled、preset 等），preset 用 id，quick 用 key。patch 操作改全局字段，replace 使用 scene。'+sceneInfo,dict({
    op:str('操作',['light','add','select','remove','effect','patch','preset','quick','replace','reset']),
    index,key:str('快捷方向或全局效果名',[...Object.keys(quick),...M.effectKeys]),id:str('配置 id'),
    light:dict(lightProps),patch:{type:'object',description:'仅需改动的字段。light 时按光源字段修改。',properties:{...lightProps,
      enabled:{type:'boolean'},preset:str('效果预设名'),metersPerUnit:num('每一场景单位对应米数',.01,10),
      darken:{type:'boolean'},cinematicStyle:filmStyle,cinematic:{type:'boolean',description:'兼容旧的关闭指令。选择光感请写 cinematicStyle。'},lossless:{type:'boolean'},renderMode:str('渲染模式',modes)}},
    scene:{type:'object',description:sceneInfo},expectedRevision:{type:'integer',minimum:0,description:'可选，拒绝覆盖其他客户端的新修改'}
  },['op']),true),
  tool('oyster_export','导出 Agent 场景及逐灯 lightingEffectDescription，或整场提示词、当前灯的会话文字。传 scene 可离线分析且不修改面板。',dict({
    format:str('输出形式，默认 json',['json','prompt','chat']),scene:{type:'object',description:sceneInfo}
  }))
];
const metaKey='io.modelcontextprotocol/';
const capabilities={tools:{listChanged:false}};
const record=v=>!!v&&typeof v==='object'&&!Array.isArray(v);
function bad(message,code=-32602,data){throw Object.assign(new Error(message),{rpcCode:code,data});}
function result(value,isError=false){
  return {content:[{type:'text',text:typeof value==='string'?value:JSON.stringify(value)}],
    ...(record(value)&&!isError?{structuredContent:value}:{}),isError};
}
function protocol(address) {
  async function call(name,args) {
    const def=tools.find(t=>t.name===name);
    if(!def)bad('Unknown tool '+name);
    if(!record(args)||Object.keys(args).some(k=>!Object.hasOwn(def.inputSchema.properties,k)))bad('不支持的工具参数');
    if(name==='oyster_catalog'){
      return result({types,textures,quick,modes,cinema:M.cinema.summary(),shapes:Object.fromEntries(Object.entries(M.equipment.shapes).map(([k,v])=>[k,v.name])),
        presets:presets.map(p=>({id:p.id,name:p.name,count:p.lights.length})),
        effects:Object.fromEntries(Object.entries(effects).map(([k,v])=>[k,Object.fromEntries(Object.entries(v).map(([name,p])=>[name,p.label]))]))});
    }
    if(name==='oyster_products')return result(api.search(args));
    if(name==='oyster_references'){
      let style=args.style;
      if(style===undefined){
        const response=await fetch(address+'/api/scene',{signal:AbortSignal.timeout(4500),redirect:'error'});
        if(!response.ok)throw Error('无法读取本机场景');
        style=(await response.json()).scene.cinematicStyle;
      }
      const item=M.cinema.find(style);
      if(!item)return result({style,images:[],message:'未选电影光感，按原片和显式灯光参数绘制。'});
      const index=args.index;
      if(index!==undefined&&(!Number.isInteger(index)||index<0||index>=item.references.length))bad('参考图序号应为 0 至 3');
      const ref=M.cinema.reference(style);
      const images=index===undefined?ref.images:[ref.images[index]];
      const blocks=[],missingFiles=[];
      for(const img of images){
        const file=path.join(__dirname,item.folder,img.file);
        let data;
        try{data=await fs.readFile(file);}
        catch(error){if(error.code!=='ENOENT')throw error;missingFiles.push(img.file);continue;}
        blocks.push({type:'text',text:img.file+' 《'+img.film+'》 · 观察'+img.observe},
          {type:'image',mimeType:'image/jpeg',data:data.toString('base64')});
      }
      const out=result({style,...ref,images,...(missingFiles.length?{missingFiles,
        message:'缺少列出的本机剧照。仅对实际返回的图片作观察，其他部分参考 lighting。详情见 3DLight/README.md。'}:{})});
      out.content.push(...blocks);
      return out;
    }
    let endpoint='scene',method='GET',data;
    const headers={};
    if(name==='oyster_command'){
      const {expectedRevision,...cmd}=args;
      if(expectedRevision!==undefined){
        if(!Number.isInteger(expectedRevision)||expectedRevision<0)bad('expectedRevision 无效');
        headers['If-Match']=String(expectedRevision);
      }
      if(cmd.op==='replace'){method='PUT';data=cmd.scene;}
      else {endpoint='command';method='POST';data=cmd;}
    }else if(name==='oyster_export'){
      if(![undefined,'json','prompt','chat'].includes(args.format))bad('无效的导出形式');
      endpoint=!args.format||args.format==='json'?'export':'describe';
      if('scene' in args){method='POST';data=args.scene;}
    }
    if(method!=='GET')headers['Content-Type']='application/json';
    const r=await fetch(address+'/api/'+endpoint,{method,headers,body:JSON.stringify(data),redirect:'error',signal:AbortSignal.timeout(4500)});
    const value=await r.json();
    if(r.status===409)return result({error:'版本冲突，请先读取最新场景',revision:value.revision},true);
    if(!r.ok)return result(value,true);
    if(endpoint==='describe')return result(value[args.format]);
    return result(endpoint==='export'?value:{panel:address,revision:value.revision,scene:value.scene});
  }
  async function invoke(method,params){
    const version=params._meta?.[metaKey+'protocolVersion'];
    if(version!==undefined&&version!==modern)
      bad('Unsupported protocol version',-32022,{requested:version,supported:[modern,...legacy]});
    switch(method){
      case 'server/discover':return {supportedVersions:[modern,...legacy],capabilities,
        _meta:{[metaKey+'serverInfo']:serverInfo},instructions};
      case 'initialize':return {protocolVersion:legacy.includes(params.protocolVersion)?params.protocolVersion:legacy[0],
        serverInfo,capabilities,instructions};
      case 'ping':return {};
      case 'tools/list':return {tools};
      case 'tools/call':return call(params.name,params.arguments??{});
      default:bad('Method not found',-32601);
    }
  }
  return async function handle(line){
    let id=null,request;
    try{
      try{request=JSON.parse(line);}catch{bad('Parse error',-32700);}
      if(!record(request)||request.jsonrpc!=='2.0'||typeof request.method!=='string')bad('Invalid Request',-32600);
      if(request.id===undefined)return;
      if(typeof request.id!=='string'&&!Number.isSafeInteger(request.id))bad('Invalid Request',-32600);
      id=request.id;
      if(request.params!==undefined&&!record(request.params))bad('Invalid params');
      let response;
      try{response=await invoke(request.method,request.params||{});}
      catch(error){if(error.rpcCode||request.method!=='tools/call')throw error;response=result(error.message,true);}
      return {jsonrpc:'2.0',id,result:response};
    }catch(e){return {jsonrpc:'2.0',id,error:{code:e.rpcCode??-32603,message:e.message,...(e.data?{data:e.data}:{})}};}
  };
}
async function main(){
  const service=await api.connect(),handle=protocol(service.address);
  const reader=readline.createInterface({input:process.stdin,crlfDelay:Infinity,terminal:false});
  const stop=()=>reader.close();
  process.once('SIGINT',stop);process.once('SIGTERM',stop);
  try{
    for await(const line of reader){
      if(!line.trim())continue;
      const response=await handle(line);
      if(response)process.stdout.write(JSON.stringify(response)+'\n');
    }
  }finally{await service.close();}
}
if(require.main===module)main().catch(e=>{console.error(e.message);process.exitCode=1;});
module.exports={tools,protocol};
