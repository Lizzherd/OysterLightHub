'use strict';
// Only anonymized test results and user-approved notes may reach disk. The source
// token, image, request, scene and sample coordinates remain in session memory.
const os=require('node:os'),fs=require('node:fs/promises'),path=require('node:path');
const {randomUUID,createHash}=require('node:crypto');
const R=require('../review'),P=require('../paint'),png=require('./png');
const Portrait=require('./portrait'),Surfaces=require('./surfaces');
const {forPortrait}=require('./sif-edits');
const branches=require('../assets/yggdrasil-branches.json');
const Relight=require('./relight');
const directory=()=>process.env.OYSTER_EXPERIENCE_DIR||path.join(process.env.LOCALAPPDATA||path.join(os.homedir(),'.local','share'),'OysterLightLab','LightPaint');
const digest=v=>createHash('sha256').update(JSON.stringify(v)).digest('hex');
function fileError(){return Error('经验库无法读写，已保留原文件。请检查本机的 experience.json 与目录权限。');}
class Experience {
  constructor(dir=directory()){
    this.dir=dir;this.file=dir&&path.join(dir,'experience.json');this.log=dir&&path.join(dir,'trials.ndjson');
    this.queue=Promise.resolve();this.cache=R.empty();this.recent=[];this.last=null;
  }
  serial(task){const result=this.queue.then(task);this.queue=result.catch(()=>{});return result;}
  async read(){
    if(!this.file)return structuredClone(this.cache);
    try{
      const content=await fs.readFile(this.file,'utf8');
      return R.validate(JSON.parse(content.replace(/^\uFEFF/,'')));
    }catch(e){if(e.code==='ENOENT')return R.empty();throw fileError();}
  }
  async write(data){
    data=R.validate(data);
    if(!this.file){this.cache=data;return;}
    const temp=this.file+'.'+randomUUID()+'.tmp';
    try{
      await fs.mkdir(this.dir,{recursive:true});
      await fs.writeFile(temp,JSON.stringify(data,null,2)+'\n',{flag:'wx',mode:0o600});
      await fs.rename(temp,this.file);
    }catch{await fs.unlink(temp).catch(()=>{});throw fileError();}
  }
  async tail(){
    if(!this.log)return this.recent.slice();
    let file;
    try{
      file=await fs.open(this.log,'r');
      const size=(await file.stat()).size,offset=Math.max(0,size-131072);
      const buffer=Buffer.alloc(size-offset);await file.read(buffer,0,buffer.length,offset);
      const lines=buffer.toString('utf8').trimEnd().split('\n');
      if(offset)lines.shift();
      return lines.filter(Boolean).slice(-24).flatMap(s=>{try{return [JSON.parse(s)];}catch{return [];}});
    }catch(e){if(e.code==='ENOENT')return [];throw fileError();}
    finally{await file?.close();}
  }
  async append(row){
    if(!this.log){this.recent=this.recent.slice(-23).concat(row);return;}
    try{
      await fs.mkdir(this.dir,{recursive:true});
      await fs.appendFile(this.log,JSON.stringify(row)+'\n',{mode:0o600});
    }catch{throw fileError();}
  }
  async snapshot(){
    const profile=await this.read();
    return {profile,revision:digest(profile),file:this.file,log:this.log,study:{...Portrait.summary,surfaces:Surfaces.summary,branches},trials:await this.tail()};
  }
  save(data,revision){
    return this.serial(async()=>{
      const before=await this.read();
      if(revision!==digest(before))throw Error('经验库刚刚有更新，请重新打开「复盘与经验」再试。');
      await this.write(data);return this.snapshot();
    });
  }
  clear(){this.last=null;}
  async prepare(input,token,body,src){
    let profile,warning;
    try{profile=await this.read();}
    catch(e){warning=e.message;profile=R.empty();profile.record=false;}
    const choice=Object.hasOwn(R.scopes,body.scope)&&typeof body.scope==='string'?body.scope:'auto';
    const mode=P.paintMode(input.paintMode);
    const match=digest([token,mode,input.message,input.scene?{...input.scene,selected:undefined}:null,input.clip,!!input.references.length,choice,input.apollo||null]);
    const prior=this.last?.key===match&&body.previousTrial===this.last.id?this.last:null;
    const subject=Relight.scope(choice,input,mode);
    const scope=R.scopeFor(subject,input.message,input.scene,prior?.points);
    const experience=R.select(profile,scope,prior?.reading,mode);
    if(profile.enabled&&profile.study&&scope==='portrait'&&src){
      const image=forPortrait(src.image||png.decode(src.pixels),input.apollo,body.apollo);
      const advice=Portrait.guidance(image,input.message,input.scene,!!input.apollo);
      if(advice)experience.portraitStudy=advice;
    }
    if(profile.enabled&&profile.study&&input.apollo&&src){
      const fromMap=Surfaces.guidance(src.image||png.decode(src.pixels),input.apollo,scope);
      if(fromMap)experience.surfaceStudy=fromMap;
    }
    if(mode==='create'&&profile.enabled&&profile.study)experience.design=Relight.design(experience,input);
    const feedback=typeof body.feedback==='string'?body.feedback.trim().slice(0,480):'';
    input.experience=experience;
    if(feedback)input.feedback=feedback;
    return {id:randomUUID(),key:match,prior,scope,choice:subject,mode,profile,warning,experience,feedback:!!feedback};
  }
  async failed(ctx){
    if(!ctx.profile.record)return;
    await this.serial(()=>this.append({id:ctx.id,time:new Date().toISOString(),scope:ctx.scope,paintMode:ctx.mode,status:'failed'}));
  }
  async finish(ctx,src,input,result){
    const plan=P.validate(result.plan);
    const img=src.image||png.decode(src.pixels),clip=input.clip&&src.selected?png.decode(src.selected).data.filter((_,i)=>i%4===0):null;
    // Keep sample locations fixed on a retry. Never treat a missing probe as a repair.
    const points=ctx.prior?.points?.length?ctx.prior.points:plan.probes||[];
    if(points.length)plan.probes=points;
    // Eliminate empty masks only on new AI plans. A temporarily nonintersecting
    // selection is reversible in the UI. Imported and hand-painted layers are untouched.
    const masks=[],requested=plan.layers.length;
    plan.layers=plan.layers.filter(layer=>{
      const m=P.mask(layer,img);
      if(!P.hasCoverage(m))return false;
      masks.push(m);return true;
    });
    if(!masks.length){
      await this.failed(ctx).catch(()=>{});
      throw Error('生成的蒙版全部为空。请重新绘光，每层先绘制受光面，再在同层擦除遮挡。');
    }
    const rendered=P.composite(img,plan.layers,masks,100,clip);
    const reading=R.evaluate(img,rendered,points);
    // Lamp coordinates and descriptions stay out of the persistent trial log.
    const lightChecks=R.relightChecks(img,input.scene,plan,masks,100,clip,rendered);
    reading.tests.emptyMask=requested-masks.length;
    if(reading.tests.emptyMask)reading.flags.push('emptyMask');
    const comparison=R.compare(ctx.prior?.reading,reading),used=ctx.experience.retry.map(x=>x.code);
    const scope=R.scopeFor(ctx.choice,input.message,input.scene,points);
    const row={
      id:ctx.id,time:new Date().toISOString(),scope,paintMode:ctx.mode,status:'reviewed',
      previous:ctx.prior?.id||null,lighting:input.scene?.lights.filter(l=>l.active).map(l=>l.lightType)||[],
      selection:input.clip,referenceCount:input.references.length,feedback:ctx.feedback,
      parameters:R.parameters(plan),reading,comparison,retry:used,
      guidance:{builtin:!!ctx.experience.principles.length,lessons:ctx.experience.lessons.length,
        versions:{...ctx.experience.portraitStudy?.versions,...ctx.experience.surfaceStudy?.versions},
        patterns:ctx.experience.patterns.map(p=>p.code),portrait:ctx.experience.portraitStudy?.version||null,
          ...(ctx.experience.surfaceStudy?{surfaces:ctx.experience.surfaceStudy.version}:{}),...(input.apollo?{apollo:input.apollo.version}:{})}
    };
    this.last={key:ctx.key,id:ctx.id,points,reading};
    let warning=ctx.warning,recorded=false;
    if(ctx.profile.record)try{
      await this.serial(async()=>{
        const latest=await this.read();
        if(!latest.record)return;
        const before=digest(latest);
        if(before===digest(ctx.profile))R.update(latest,scope,comparison,used);
        await this.append(row);recorded=true;
        if(before!==digest(latest))await this.write(latest);
      });
    }catch(e){warning=e.message;}
    const issue=R.lampWarning(lightChecks);
    if(issue)warning=[warning,issue+'。请核对落点和遮挡，必要时重新生成。'].filter(Boolean).join(' ');
    return {plan,trial:row,recorded,warning,lightChecks,design:ctx.experience.design||null,portraitStudy:ctx.experience.portraitStudy||null,surfaceStudy:ctx.experience.surfaceStudy||null};
  }
}
module.exports={Experience,directory};
