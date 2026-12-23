'use strict';
const fs=require('node:fs/promises'),os=require('node:os'),path=require('node:path');
const {randomUUID}=require('node:crypto');
const {PhotoshopMCP}=require('./ps-client');
const png=require('./png');
const Paint=require('../paint'),Native=require('./native'),Review=require('../review');
async function temporary(task){
  const dir=await fs.mkdtemp(path.join(os.tmpdir(),'OysterLight-'));
  try{return await task(dir);}
  finally{await fs.rm(dir,{recursive:true,force:true,maxRetries:3,retryDelay:160}).catch(()=>{});}
}
class Studio {
  constructor(client=new PhotoshopMCP()){
    this.client=client;
    this.busy=false;
    this.current=null;
  }
  async run(task){
    if(this.busy)throw Error('正在处理其他绘光操作，请稍候。');
    this.busy=true;
    try{return await task();}
    finally{this.busy=false;}
  }
  status(){return this.client.run({action:'status'});}
  async capture(sample=false){
    return this.run(()=>temporary(async dir=>{
      const preview=path.join(dir,'preview.png'),selectionFile=path.join(dir,'selection.png');
      const job={action:sample?'sample':'capture',preview,selectionFile,edge:1800};
      if(sample){
        job.file=path.join(dir,'OysterLight-sample.png');
        await fs.copyFile(path.join(__dirname,'../assets/studio.png'),job.file);
      }
      const {document,version}=await this.client.run(job);
      const image=png.decode(await fs.readFile(preview));
      image.depth=document.depth;image.profile=document.profile;
      const pixels=png.encode(image);
      let selected=null;
      if(document.selection){
        const selection=png.decode(await fs.readFile(selectionFile));
        if(selection.width!==image.width||selection.height!==image.height)throw Error('选区与预览尺寸不一致。');
        selected=png.encode(selection);
      }
      this.current={token:randomUUID(),version,document,image,pixels,selected};
      return this.current;
    }));
  }
  snapshot(token){
    if(!this.current||this.current.token!==token)throw Error('照片预览已过期，请重新读取 Photoshop。');
    return this.current;
  }
  async verify(token){
    return this.run(()=>this.client.run({action:'verify',document:this.snapshot(token).document}));
  }
  async original(token){
    return this.run(()=>temporary(dir=>Native.nativeSource(this.client,this.snapshot(token),dir)));
  }
  async overview({token,plan,gain=100,clip=false}){
    const clean=Paint.validate(plan);
    if(!Number.isFinite(gain)||gain<=0||gain>100||typeof clip!=='boolean')throw Error('请检查整体强度与选区。');
    return this.run(()=>temporary(async dir=>{
      const src=this.snapshot(token),{document,image}=src;
      Paint.bindAreas(clean,src.image.apollo);
      const key=JSON.stringify([clean.layers,clean.probes,gain,clip,src.image.apollo?.signature]);
      if(src.overview?.key===key){
        await this.client.run({action:'verify',document});
        return {...src.overview.result};
      }
      const original=await Native.nativeSource(this.client,src,dir);
      const layers=await Native.renderFiles(src,original,clean,dir,clip);
      if(!layers.length)throw Error('当前范围没有可见的绘光效果。');
      const output=path.join(dir,'proof-all.png'),rect={left:0,top:0,width:document.width,height:document.height};
      const nativeOutput=document.width!==image.width||document.height!==image.height?
        path.join(dir,'proof-native.png'):undefined;
      await this.client.run({action:'proof',document,rect,output,layers,gain,clip,nativeOutput,
        groupName:'OysterLight · 全图校样',resize:nativeOutput?{width:image.width,height:image.height}:undefined});
      const after=png.decode(await fs.readFile(output),image);
      // A thumbnail can conceal thin clipping or produce false clipping
      // through interpolation. The report always measures the 1:1 pair.
      const labels=image.apollo;
      const ref={...original.image,apollo:labels?.native?{...labels.native,nodes:labels.nodes}:(nativeOutput?null:labels)};
      const scan=Review.collector(ref,clean.probes);
      if(nativeOutput)await png.scanProof(nativeOutput,ref,scan.add);
      else scan.add(after.data);
      const native={...scan.finish(),grid:{width:ref.width,height:ref.height,bits:8}};
      const result={engine:'photoshop',width:after.width,height:after.height,native,
        pixels:png.encode(after).toString('base64'),layers:layers.length};
      src.overview={key,result};
      return {...result};
    }));
  }
  async proof({token,plan,index,rect,gain=100,clip=false}){
    const clean=Paint.validate(plan);
    if(!Number.isFinite(gain)||gain<=0||gain>100||typeof clip!=='boolean'||
       !Number.isInteger(index)||!clean.layers[index])throw Error('请检查试画图层和强度。');
    return this.run(()=>temporary(async dir=>{
      const src=this.snapshot(token),{document}=src;
      const original=await Native.nativeSource(this.client,src,dir);
      const view=Native.localRender(src,original,clean,rect,index,gain,clip);
      const layers=await Native.renderFiles(src,original,clean,dir,clip,rect);
      const output=path.join(dir,'proof.png');
      await this.client.run({action:'proof',document,rect,output,layers,gain,clip,groupName:'OysterLight · 试画'});
      const after=png.decode(await fs.readFile(output),rect);
      return {...view,after,engine:'photoshop'};
    }));
  }
  async apply({token,plan,gain=100,clip=false}){
    const clean=Paint.validate(plan);
    if(!Number.isFinite(gain)||gain<=0||gain>100||typeof clip!=='boolean')throw Error('请设置 1 至 100% 的整体强度。');
    return this.run(()=>temporary(async dir=>{
      const src=this.snapshot(token),{document}=src;
      if(clip&&!document.selection)throw Error('当前文档没有选区。');
      const original=await Native.nativeSource(this.client,src,dir);
      const layers=await Native.renderFiles(src,original,clean,dir,clip);
      if(!layers.length)throw Error(clip?'可见光层与选区没有重叠。':'目前没有可见且有内容的绘光图层。');
      const groupName='OysterLight · 绘光 '+new Date().toLocaleTimeString('zh-CN',{hour12:false});
      const out=await this.client.run({action:'apply',document,groupName,layers,gain,clip});
      this.current=null;
      return {...out,maskSize:[document.width,document.height],maskDepth:document.depth};
    }));
  }
  close(){this.current=null;this.client.close();}
}
module.exports={Studio,temporary};
