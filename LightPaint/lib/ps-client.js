'use strict';
// Narrow client for kiki348/photoshop-beta-control. The browser and Astra never construct JSX.
const {spawn,execFileSync}=require('node:child_process');
const path=require('node:path'),fs=require('node:fs');
const readline=require('node:readline');
const base=path.join(__dirname,'..','vendor','photoshop-beta-control');
const adjustmentCode=fs.readFileSync(path.join(__dirname,'adjustments.jsx'),'utf8');
const driver=fs.readFileSync(path.join(__dirname,'photoshop.jsx'),'utf8').replace('/*OYSTER_ADJUSTMENTS*/',()=>adjustmentCode);
const backend='photoshop-beta-control';
function findPython(){
  if(process.env.OYSTER_PYTHON)return process.env.OYSTER_PYTHON;
  for(const root of [path.dirname(process.execPath),process.env.CODEX_MCP_NODE_PATH&&path.dirname(process.env.CODEX_MCP_NODE_PATH)]){
    if(!root)continue;
    const bundled=path.resolve(root,'..','..','python','python.exe');
    if(fs.existsSync(bundled))return bundled;
  }
  for(const name of ['python.exe','python3.exe','py.exe']){
    try{
      const match=execFileSync('where.exe',[name],{windowsHide:true,encoding:'utf8',stdio:['ignore','pipe','ignore']})
        .split(/\r?\n/).find(x=>x&&!/\\Microsoft\\WindowsApps\\/i.test(x));
      if(match)return match;
    }catch{}
  }
  return '';
}
const ascii=s=>s.replace(/[^\x00-\x7f]/g,c=>'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'));
class PhotoshopMCP {
  constructor({python=findPython()}={}){
    this.python=python;this.serial=0;this.pending=new Map();this.queue=Promise.resolve();
  }
  async connect(){
    if(this.ready)return this.ready;
    if(!this.python)throw Error('未找到 Python 3.10+。请设置 OYSTER_PYTHON 后重新启动。');
    const proc=spawn(this.python,['-I','-X','utf8',path.join(base,'scripts','mcp_server.py')],{
      cwd:base,windowsHide:true,stdio:['pipe','pipe','ignore']
    });
    this.child=proc;
    const failed=()=>{
      if(this.child!==proc)return;
      this.child=null;this.ready=null;
      for(const task of this.pending.values())task.reject(Error('Photoshop MCP 已断开，请检查 Python 后重新连接。'));
      this.pending.clear();
    };
    proc.once('error',failed);proc.once('exit',failed);proc.stdin.on('error',failed);
    const lines=readline.createInterface({input:proc.stdout,crlfDelay:Infinity});
    lines.on('line',line=>{
      let msg;try{msg=JSON.parse(line);}catch{return;}
      const item=this.pending.get(msg.id);
      if(!item)return;
      this.pending.delete(msg.id);
      if(msg.error)item.reject(Error('MCP 请求失败，'+msg.error.message));
      else item.resolve(msg.result);
    });
    this.ready=(async()=>{
      const info=await this.rpc('initialize',{protocolVersion:'2024-11-05',capabilities:{},clientInfo:{name:'OysterLightLab',version:'1.0.0'}},7000);
      if(info.serverInfo?.name!==backend||info.protocolVersion!=='2024-11-05')throw Error('Photoshop MCP 身份或版本不符');
      proc.stdin.write(JSON.stringify({jsonrpc:'2.0',method:'notifications/initialized'})+'\n');
      const {tools}=await this.rpc('tools/list',{},7000);
      if(!tools.some(t=>t.name==='photoshop_run_jsx'))throw Error('MCP 没有提供绘光所需的 photoshop_run_jsx');
      return {name:backend,version:info.serverInfo.version,tools:tools.length};
    })();
    try{return await this.ready;}catch(e){this.close();this.ready=null;throw e;}
  }
  rpc(method,params,timeout){
    const id=++this.serial;
    return new Promise((resolve,reject)=>{
      const t=setTimeout(()=>{
        this.pending.delete(id);
        reject(Error('Photoshop 响应超时。请先检查文档和对话框，再重新读取。'));
      },timeout);
      this.pending.set(id,{resolve:v=>{clearTimeout(t);resolve(v);},reject:e=>{clearTimeout(t);reject(e);}});
      this.child.stdin.write(JSON.stringify({jsonrpc:'2.0',method,id,params})+'\n');
    });
  }
  script(job){
    if(!['status','capture','apply','sample','source','proof','verify'].includes(job.action))throw Error('不支持该操作');
    return ascii(driver.replace('/*OYSTER_INPUT*/',()=>JSON.stringify(job)));
  }
  run(job){
    const work=async()=>{
      await this.connect();
      const jsx=this.script(job);
      const r=await this.rpc('tools/call',{name:'photoshop_run_jsx',arguments:{
        jsx,progId:'Photoshop.Application',timeoutSeconds:150
      }},155000);
      const text=r?.content?.[0]?.text;
      if(!text||r.isError)throw Error(/timed out/i.test(text)?'Photoshop 超时，请先检查画布再重新读取。':'Photoshop 无法响应。请打开 Photoshop 并关闭模态对话框，再试一次。');
      let result;
      try{result=JSON.parse(decodeURIComponent(JSON.parse(text).photoshopResult));}
      catch{throw Error('Photoshop 回传内容无法识别，请重新读取。');}
      if(!result.ok)throw Error(result.error||'Photoshop 绘光失败');
      return result;
    };
    const promise=this.queue.then(work);
    this.queue=promise.catch(()=>{});
    return promise;
  }
  close(){
    if(this.child&&!this.child.killed)this.child.stdin.end();
  }
}
module.exports={PhotoshopMCP,findPython,backend};
