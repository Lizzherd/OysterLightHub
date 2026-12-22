'use strict';
const fs=require('node:fs/promises'),os=require('node:os'),path=require('node:path');
const {randomUUID}=require('node:crypto');
const {PhotoshopMCP}=require('./ps-client');
const png=require('./png');
const Paint=require('../paint');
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
  async apply({token,plan,gain=100,clip=false}){
    const clean=Paint.validate(plan);
    if(!Number.isFinite(gain)||gain<=0||gain>100||typeof clip!=='boolean')throw Error('请设置 1 至 100% 的整体强度。');
    return this.run(()=>temporary(async dir=>{
      const {document,image,selected}=this.snapshot(token);
      if(clip&&!document.selection)throw Error('当前文档没有选区。');
      const selection=clip?png.decode(selected).data.filter((_,i)=>i%4===0):null;
      const layers=[];
      for(const l of clean.layers){
        if(!l.visible||!l.opacity)continue;
        const a=Paint.mask(l,image);
        if(!Paint.hasCoverage(a,selection))continue;
        const file=path.join(dir,'mask-'+layers.length+'.png');
        await fs.writeFile(file,png.encode(image,a));
        layers.push({file,name:Paint.photoshopName(l),opacity:l.opacity,blend:l.blend,color:l.color});
      }
      if(!layers.length)throw Error(clip?'可见光层与选区没有重叠。':'目前没有可见且有内容的绘光图层。');
      const groupName='OysterLight · 绘光 '+new Date().toLocaleTimeString('zh-CN',{hour12:false});
      const out=await this.client.run({action:'apply',document,groupName,layers,gain,clip});
      this.current=null;
      return out;
    }));
  }
  close(){this.current=null;this.client.close();}
}
module.exports={Studio,temporary};
