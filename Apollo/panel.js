// The server owns the original label raster. Browser edits can change a name,
// material or layer restriction, never the geometry of an imported map.
'use strict';
window.OysterApollo=function({context,call,notice,dialog,data,download,task,mark,render,locks}){
  const $=id=>document.getElementById(id),map=$('apMap'),atlas=$('atlas'),P=window.OysterPaint;
  const canvas=map.getContext('2d');
  const press=(button,yes)=>button.setAttribute('aria-pressed',String(!!yes));
  const face=new Set('面部 眉毛 眼睛 耳朵 耳饰 鼻子 口腔 上唇 下唇 颈部 项链'.split(' '));
  let info,report,edits={},picked=0,team='',mode='object',loading=false,failed=false,frame=0;
  const node=id=>report?.nodes[id-1];
  const name=n=>edits[n.id]?.name||n.name;
  const family=n=>n.kind==='part'?(face.has(n.label)?'Pyrois':'Aethon'):n.kind==='surface'?'Phlegon':'Eous';
  const needs=n=>n.needsReview&&!edits[n.id]?.name;
  const group=key=>report.nodes.filter(n=>!key||(key==='Phlegon'?
    n.kind==='surface'||n.materials.length||edits[n.id]?.material!==undefined:family(n)===key));
  function setup(value){
    info=value||{ready:false,families:[]};
    $('apEnabled').checked=info.ready;
    for(const f of info.families){
      const b=document.createElement('button'),icon=document.createElement('img'),labels=document.createElement('span');
      const title=document.createElement('strong'),detail=document.createElement('small');
      b.type='button';b.dataset.team=f.id;b.title=f.summary+'\n'+f.models.join(' + ');
      icon.alt='';icon.src='/apollo/assets/'+f.icon;
      title.textContent=f.id;detail.textContent=f.label;
      labels.append(title,detail);b.append(icon,labels);$('apTeams').append(b);
      b.onclick=()=>{
        team=team===f.id?'':f.id;
        mode=team==='Phlegon'?'material':team==='Pyrois'||team==='Aethon'?'part':'object';
        picked=0;update();
      };
    }
  }
  function clear(){
    cancelAnimationFrame(frame);frame=0;
    edits={};picked=0;team='';mode='object';report=null;failed=false;
    if(scheduled){precision.value=scheduled;scheduled='';}
    map.width=map.height=1;
    $('apRegions').replaceChildren();
    $('apDetail').hidden=true;
    $('apLayer').hidden=true;
    status();
  }
  function status(){
    if(!info)return;
    const enabled=$('apEnabled').checked,ready=info.ready;
    $('apStatus').textContent=!ready?'安装说明':loading?'解析中…':failed?'重试':
      report?report.nodes.length+' 个区域':enabled?'本机解析':'已关闭';
    $('apOpen').title=ready?'在本机检查区域、材质与绘制范围':info.reason||'如何安装 Apollo';
    $('apUse').hidden=!ready;
    $('apPrecisionRow').hidden=!enabled||!ready;
    $('apResolution').textContent=resolution(report);
    $('apResolution').title='自动模式在长边超过 1800 像素时读取原图并将完整画面分块。快速预览只解析概览，已有蒙版仍按文档尺寸绘制。';
  }
  function lock(busy){
    $('apEnabled').disabled=busy||!info?.ready;
    $('apOpen').disabled=busy;
    precision.disabled=!!busy||loading;
  }
  const precision=$('apPrecision');
  let scheduled='';
  const resolution=next=>{
    const r=next?.refinement;
    if(!next){
      if(loading)return '本机解析中…';
      if(precision.value==='quick')return '使用最长边 1800 像素的预览';
      if(precision.value==='full')return '原片分块，包含人物和背景';
      return '大图按原片分块细化';
    }
    const size=(r?.width||next.width)+' × '+(r?.height||next.height);
    return (next.restored?'已还原 · ':'')+(r?.tiles?size+' · '+r.tiles+' 块':
      (r?.mode==='overview'?'预览 ':'原尺寸 ')+size);
  };
  async function install(next,token,img){
    const pixels=await data('data:image/png;base64,'+next.mask);
    if(context().source.token!==token||context().img!==img)throw Error('照片已切换，请重新解析。');
    if(pixels.width!==img.width||pixels.height!==img.height)throw Error('Apollo 标注与照片尺寸不一致。');
    img.apollo={signature:next.signature,data:pixels.data,nodes:next.nodes,materials:next.materials};
    report=next;
    if(['auto','quick','full'].includes(next.mode))precision.value=next.mode;
    map.width=img.width;map.height=img.height;
    return report;
  }
  function progress(){
    const {source}=context(),d=source.document;
    const full=precision.value==='full'||precision.value==='auto'&&Math.max(d.width,d.height)>1800;
    return full?'Apollo 正在本机分块细化整幅原图':'Apollo 正在本机识别物体、人物与材质';
  }
  async function ensure(force=false){
    if(report&&!force)return report;
    if(!info?.ready)throw Error(info?.reason||'请先安装 Apollo。');
    const {source,img}=context(),token=source.token;
    loading=true;failed=false;status();
    try{
      return await install(await call('segment',{token,mode:precision.value}),token,img);
    }catch(error){failed=!report;throw error;}
    finally{loading=false;status();}
  }
  precision.onchange=async()=>{
    const chosen=precision.value;
    if(!report){status();return;}
    const prior=report.mode||'auto';
    if(prior===chosen)return;
    if(context().bound||context().applied){
      precision.value=prior;
      if(await dialog('已保留当前分割范围',[
        '已有图层或撤销记录使用了这张照片的标注。为保留目标与保护区域，当前方案继续使用原精度。',
        '选择「下张使用」后，将在下一次读取照片时采用所选精度。'
      ],[],[['','取消',''],['schedule','下张使用','primary']])==='schedule'){
        scheduled=chosen;notice('下一次读取照片时会切换分割精度。');
      }
      return;
    }
    if(Object.keys(edits).length&&await dialog('重新分割',[
      '新的精度可能改变区域编号。本次手动标注修正会重置，已画的笔触保留。'
    ],[],[['','取消',''],['apply','重新分割','primary']])!=='apply'){
      precision.value=prior;return;
    }
    await task(progress(),async()=>{
      try{await ensure(true);edits={};picked=0;render();notice('分割已更新 · '+resolution(report));}
      catch(e){precision.value=prior;throw e;}
    });
  };
  async function load(){
    if(!$('apEnabled').checked||context().source.token==='sample')return;
    $('progressMessage').textContent=progress();
    await ensure();
  }
  function request(){
    if(!info?.ready||!$('apEnabled').checked||(!report&&context().source?.token==='sample'))return {enabled:false};
    return {enabled:true,signature:report?.signature,mode:precision.value,edits};
  }
  function exportChanges(){
    return report?{enabled:$('apEnabled').checked,signature:report.signature,mode:precision.value,edits}:undefined;
  }
  async function restore(plan,saved){
    const required=plan.layers.some(l=>l.areas);
    if(saved?.archive){
      const {source,img}=context(),token=source.token;
      if(!info?.ready)throw Error('请先安装 Apollo，以读取标注快照。');
      const next=await call('restore',{token,plan,archive:saved.archive,signature:saved.signature});
      await install(next,token,img);
      P.bindAreas(plan,img.apollo);
    }else if(required||saved?.signature&&info.ready){
      await ensure();
      P.bindAreas(plan,context().img.apollo);
    }
    if(!saved||!report||saved.signature!==report.signature)return;
    const fresh={};
    for(const n of report.nodes){
      const change=saved.edits?.[n.id];
      if(!change||typeof change!=='object')continue;
      const item={};
      if(typeof change.name==='string'&&change.name.trim())item.name=change.name.trim().slice(0,32);
      if(Number.isInteger(change.material)&&report.materials[change.material])item.material=change.material;
      if(Object.keys(item).length)fresh[n.id]=item;
    }
    edits=fresh;$('apEnabled').checked=saved.enabled!==false;status();
  }
  function show(){
    if(!report)return;
    team='';mode='object';picked=0;
    $('apMask').hidden=!context().layer;
    const area=context().layer?.areas;
    if(area){picked=area.targets[0]||area.protect[0]||0;if(node(picked)?.parent)mode='part';}
    const devices=[...new Set(Object.values(report.devices||{}))];
    $('apSummary').textContent=report.nodes.length+' 个区域 · 覆盖 '+report.coverage+'% · '+report.seconds+' 秒'+
      (devices.length?' · '+devices.join(' + '):'');
    const r=report.refinement,a=report.adapters;
    const lines=[resolution(report)];
    if(r?.tiles&&r.workers)lines.push(r.workers+' 路并行'+(r.contextTiles?'，另有 '+r.contextTiles+' 个辅助分块':''));
    if(r?.centeredFaces)lines.push('另对 '+r.centeredFaces+' 张脸复核原像素边界');
    if(r?.candidates?.length)lines.push(r.candidates.length+' 处局部候选待复核');
    if(r?.unresolvedPixels)lines.push('不同视野的类别分歧占 '+(100*r.unresolvedPixels/r.pixels).toFixed(2)+'%，请检查边界');
    $('apReviewNote').textContent=lines.join(' · ');
    $('apSummary').title=(a?.aethonVersion?a.aethonVersion+'\n':'')+Object.entries(report.devices||{}).map(([k,v])=>k+' · '+v).join('\n');
    $('apMaterial').replaceChildren(new Option('采用识别结果',''));
    for(const m of report.materials)$('apMaterial').add(new Option(m.label,m.id));
    update();
    atlas.showModal();atlas.scrollTop=0;
  }
  function open(){
    if(!info?.ready)return dialog('在本机安装 Apollo',[
      'Apollo 可在本机分割场景、人体、服饰、五官并标出材质。未安装时仍可直接绘光。',
      '在项目目录中双击 Apollo/Install.cmd，按提示安装 Python 依赖和七份模型文件。安装完成后刷新本页。',
      '模型约 803 MiB。使用前请查阅 Apollo 目录中各模型的来源和许可。']);
    return task('Apollo 正在本机解析照片',async()=>{await ensure();show();});
  }
  $('apEnabled').onchange=()=>{
    status();locks();
    if($('apEnabled').checked&&!report)return task('Apollo 正在本机解析照片',async()=>{await ensure();});
    notice($('apEnabled').checked?'下一轮将使用标注摘要。':'下一轮将不发送标注。已设置的图层范围保持不变。');
  };
  $('apOpen').onclick=$('apEdit').onclick=open;
  $('apClose').onclick=()=>atlas.close();
  atlas.onclose=()=>{cancelAnimationFrame(frame);frame=0;locks();};
  function field(layer){
    $('apEdit').hidden=!info?.ready;
    $('apEdit').textContent=layer.areas?'Apollo · 限定 '+layer.areas.targets.length+' 处，保护 '+layer.areas.protect.length+' 处':'Apollo · 指定绘制或保护区域';
  }
  function update(message=''){
    const items=group(team),current=node(picked);
    for(const b of $('apTeams').children){
      press(b,b.dataset.team===team);
      const f=info.families.find(f=>f.id===b.dataset.team);
      b.querySelector('small').textContent=f.label+' · '+group(f.id).length;
    }
    const f=info.families.find(f=>f.id===team);
    $('apAbout').textContent=f?f.summary+' '+f.models.join(' + ')+(f.id==='Phlegon'?' 这里只统计含材质候选的区域。':''):
      '选择马头筛选任务，再次点击取消筛选。颜色仅用于区分区域。名称和材质修正会随下一次生成请求提交，原始蒙版留在本机。';
    $('apRegions').replaceChildren(new Option(items.length?'全部 '+items.length+' 个区域':'未检出相应区域',0));
    for(const n of items){
      const prefix=n.parent?'↳ ':'';
      $('apRegions').add(new Option(prefix+'#'+n.id+' '+name(n)+(needs(n)?' · 待核对':edits[n.id]?' · 已修正':''),n.id));
    }
    $('apRegions').value=String(picked);
    $('apDetail').hidden=!current;
    if(current){
      const n=current;
      $('apName').value=name(n);
      $('apMaterial').value=edits[n.id]?.material??'';
      $('apSignal').classList.toggle('review',needs(n));
      $('apSignal').textContent=(n.parent?name(node(n.parent))+' / ':'')+n.name+' · '+(n.coverage<.01?'<0.01':n.coverage.toFixed(2))+
        '% 画面 · 识别分数 '+Math.round(n.confidence*100)+'%'+(needs(n)?' · 待核对':'');
      $('apGuess').textContent='自动候选 · '+(n.materials.map(m=>m.label+(m.conflict?'（冲突）':m.uncertain?'（待核对）':'')).join('、')||'暂无可靠判断');
      $('apReset').disabled=!edits[n.id];
      $('apAck').textContent=message;
    }
    layerView();draw();
  }
  function pick(id){
    if(!node(id))id=0;
    if(id&&!group(team).some(n=>n.id===id))team='';
    picked=id;
    if(mode==='object'&&node(id)?.parent)mode='part';
    update();
  }
  $('apRegions').onchange=()=>pick(+$('apRegions').value);
  $('apUnselect').onclick=()=>{team='';pick(0);};
  $('apCorrect').onclick=()=>{
    if(!picked)return;
    const label=$('apName').value.trim();
    if(!label){$('apAck').textContent='请填写区域名。';return;}
    const e={name:label};
    if($('apMaterial').value!=='')e.material=Number($('apMaterial').value);
    edits[picked]=e;update('已确认。保留原边界，仅更新说明。');locks();
  };
  $('apReset').onclick=()=>{delete edits[picked];update('已恢复识别结果。');locks();};
  function layerView(){
    const {layer,applied}=context();
    $('apLayer').hidden=!layer||applied;
    if(!layer||applied)return;
    const a=layer.areas||{targets:[],protect:[]};
    $('apLayerName').textContent='当前层 · '+layer.name;
    const list=ids=>ids.map(id=>name(node(id))).join('、');
    $('apLayerInfo').textContent='绘制 '+(list(a.targets)||'不限')+'　保护 '+(list(a.protect)||'无');
    for(const [id,k]of [['apTarget','targets'],['apProtect','protect']]){
      $(id).disabled=!picked;press($(id),a[k].includes(picked));
    }
    $('apClear').disabled=!layer.areas;
    $('apInterior').hidden=!a.targets.length;
    $('apInside').value=a.targetFeather||0;
    $('apHole').checked=!!a.fillGaps;
    $('apHole').disabled=!a.targets.some(id=>node(id)?.kind==='part');
    $('apGuard').hidden=!a.protect.length;
    $('apFeather').value=a.protectFeather||0;
    featherWidth();
  }
  function featherWidth(){
    const n=+$('apFeather').value,{img}=context();
    const width=+$('apInside').value;
    $('apInsideWidth').textContent=width+'‰ · 预览 '+(width*Math.min(img.width,img.height)/1000).toFixed(1)+' px';
    $('apWidth').textContent=n+'‰ · 预览 '+(n*Math.min(img.width,img.height)/1000).toFixed(1)+' px';
  }
  $('apInside').oninput=featherWidth;
  function updateInterior(key,value){
    const {layer,applied}=context();
    if(applied||!layer?.areas?.targets.length||(layer.areas[key]||0)===(value||0))return;
    mark();
    if(value)layer.areas[key]=value;
    else delete layer.areas[key];
    render();layerView();draw();
  }
  $('apInside').onchange=()=>updateInterior('targetFeather',+$('apInside').value);
  $('apHole').onchange=()=>updateInterior('fillGaps',$('apHole').checked);
  $('apFeather').oninput=featherWidth;
  $('apFeather').onchange=()=>{
    const {layer,applied}=context(),value=+$('apFeather').value;
    if(applied||!layer?.areas?.protect.length||value===(layer.areas.protectFeather||0))return;
    mark();
    if(value)layer.areas.protectFeather=value;
    else delete layer.areas.protectFeather;
    render();layerView();draw();
  };
  function restrict(key){
    const layer=context().layer;
    if(!layer||context().applied)return;
    const a=structuredClone(layer.areas||{targets:[],protect:[],signature:report.signature});
    if(key){
      if(!picked)return;
      const remove=a[key].includes(picked);
      for(const k of ['targets','protect'])a[k]=a[k].filter(id=>id!==picked);
      if(!remove)a[key].push(picked);
      try{P.bindAreas({layers:[{areas:a}]},context().img.apollo);}
      catch(e){$('apAck').textContent=e.message;return;}
    }
    mark();
    if(!a.protect.length)delete a.protectFeather;
    if(!a.targets.length)delete a.targetFeather;
    if(!a.targets.some(id=>node(id)?.kind==='part'))delete a.fillGaps;
    if(key&&(a.targets.length||a.protect.length))layer.areas=a;
    else delete layer.areas;
    render();layerView();draw();
  }
  $('apTarget').onclick=()=>restrict('targets');
  $('apProtect').onclick=()=>restrict('protect');
  $('apClear').onclick=()=>restrict('');
  function draw(){
    for(const b of $('apModes').children)press(b,b.dataset.map===mode);
    $('apMix').disabled=mode==='photo'||mode==='mask';
    if(mode==='mask'){
      $('apHint').textContent='白色表示本层蒙版生效，黑色表示保留原片。已计入选区，未计入图层不透明度。';
      if(!frame)frame=requestAnimationFrame(paint);
      return;
    }
    $('apHint').textContent=picked?'#'+picked+'  '+name(node(picked))+'  ·  白线为当前区域边界':
      mode==='material'?'点按查看材质。灰暗部分为未确认或未检出区域。':'点图选中区域，或在区域列表中查看细小部位。';
    if(!frame)frame=requestAnimationFrame(paint);
  }
  const colors=Array.from({length:256},(_,i)=>{
    const phi=i*2.399963+2.31;
    return [0,2.0944,4.1888].map(r=>Math.round(149+102*Math.cos(phi+r)));
  });
  function paint(){
    frame=0;
    if(!report)return;
    const {img}=context();
    if(mode==='photo'){canvas.putImageData(img,0,0);return;}
    const {width:w,height:h,data:src,apollo}=img,raw=apollo.data;
    const image=new ImageData(w,h),out=image.data,alpha=+$('apMix').value/100;
    if(mode==='mask'){
      const {layer,clip}=context();
      if(!layer)return;
      const values=P.mask(layer,img,clip);
      for(let i=0,j=0;i<values.length;i++,j+=4){
        out[j]=out[j+1]=out[j+2]=values[i];out[j+3]=255;
      }
      canvas.putImageData(image,0,0);
      return;
    }
    const ids=new Uint8Array(256),overrides=new Int16Array(256).fill(-1);
    for(const n of group(team))ids[n.id]=1;
    for(const [id,change] of Object.entries(edits)){
      if(Number.isInteger(change.material))overrides[id]=change.material;
    }
    const showParts=mode==='part',material=mode==='material';
    const ch=node(picked)?.parent?1:0;
    for(let i=0;i<out.length;i+=4){
      const obj=raw[i],part=raw[i+1],chosen=!!picked&&raw[i+ch]===picked;
      const region=material||showParts?part||obj:obj;
      const mat=overrides[part]>=0?overrides[part]:overrides[obj]>=0?overrides[obj]:raw[i+2];
      const mark=material?mat:showParts?part:obj;
      const active=mark&&(!team||ids[region]);
      const rgb=colors[mark];
      const tint=active?alpha:0,dim=picked?(chosen?1:.48):active?1:(team||material ? .57 : .86);
      const edge=chosen&&(i%(w*4)===0||i%(w*4)===(w-1)*4||raw[i+ch-4]!==picked||raw[i+ch+4]!==picked||
        raw[i+ch-w*4]!==picked||raw[i+ch+w*4]!==picked);
      for(let k=0;k<3;k++)out[i+k]=edge?255:dim*((1-tint)*src[i+k]+tint*rgb[k]);
      out[i+3]=255;
    }
    canvas.putImageData(image,0,0);
    // A few non-overlapping labels keep the rest of the photograph visible.
    const font=Math.max(12,Math.round(Math.max(w,h)/64)),labels=[];
    canvas.font='600 '+font+'px "Segoe UI","Microsoft YaHei",sans-serif';
    const items=picked?[node(picked)]:group(team).filter(n=>material||!!n.parent===showParts)
      .sort((a,b)=>b.coverage-a.coverage);
    for(const n of items){
      if(labels.length>=10)break;
      const m=edits[n.id]?.material??n.materials.find(m=>!m.conflict&&!m.uncertain)?.id;
      const caption='#'+n.id+' '+name(n)+(material?' · '+(report.materials[m]?.label||'待确认'):'');
      const cw=Math.min(w-4,Math.ceil(canvas.measureText(caption).width+font)),ch=font*1.6;
      const ax=n.anchor[0]*w/1000,ay=n.anchor[1]*h/1000;
      const bx=n.box.map((v,i)=>v*(i%2?h:w)/1000),gap=font*.8;
      // Small eyes and fingertips must remain visible. Use a callout beside
      // the box instead of putting a caption over the feature itself.
      const side=!!picked||bx[2]-bx[0]<cw*1.45||bx[3]-bx[1]<ch*1.7;
      const choices=side?[
        [bx[2]+gap,ay-ch/2],[bx[0]-gap-cw,ay-ch/2],
        [ax-cw/2,bx[1]-gap-ch],[ax-cw/2,bx[3]+gap]
      ]:[[ax-cw/2,ay-ch/2]];
      let position;
      for(const [left,top] of choices){
        const x=Math.max(2,Math.min(w-cw-2,left)),y=Math.max(2,Math.min(h-ch-2,top));
        if(side&&x<bx[2]&&x+cw>bx[0]&&y<bx[3]&&y+ch>bx[1])continue;
        if(labels.some(b=>x+cw+3>b.x&&b.x+b.cw+3>x&&y+ch+3>b.y&&b.y+ch+3>y))continue;
        position={x,y,cw};break;
      }
      if(!position)continue;
      const {x,y}=position;
      labels.push(position);
      if(side){
        const ex=P.clamp(ax,x+2,x+cw-2),ey=P.clamp(ay,y+2,y+ch-2);
        const dx=ex-ax,dy=ey-ay,scale=Math.min(.55,font*.35/(Math.hypot(dx,dy)||1));
        canvas.beginPath();canvas.moveTo(ax+dx*scale,ay+dy*scale);canvas.lineTo(ex,ey);
        canvas.lineWidth=Math.max(2,font*.18);canvas.strokeStyle='#131c2aae';canvas.stroke();
        canvas.lineWidth=Math.max(1,font*.075);canvas.strokeStyle='#fff';canvas.stroke();
      }
      canvas.fillStyle='#101826d9';canvas.beginPath();canvas.roundRect(x,y,cw,ch,font*.32);canvas.fill();
      canvas.fillStyle='#ffffff';canvas.fillText(caption,x+font/2,y+font*1.15,Math.max(1,cw-font));
    }
  }
  function at(e){
    const b=map.getBoundingClientRect(),{img}=context();
    const x=P.clamp(Math.floor((e.clientX-b.x)*img.width/b.width),0,img.width-1);
    const y=P.clamp(Math.floor((e.clientY-b.y)*img.height/b.height),0,img.height-1);
    const index=(y*img.width+x)*4,raw=img.apollo.data;
    const owner=raw[index],part=raw[index+1];
    const id=mode==='object'?owner:part||owner;
    const material=edits[part]?.material??edits[owner]?.material??raw[index+2];
    return {id,owner,material};
  }
  map.onclick=e=>{
    if(mode==='mask')mode='object';
    const {id}=at(e);pick(id);
    if(!id)$('apHint').textContent='这里尚未分配区域。可用手绘蒙版补充。';
  };
  map.onpointermove=e=>{
    const {id,owner,material}=at(e);
    const label=id?'#'+id+' '+name(node(id))+(owner&&owner!==id?' · '+name(node(owner)):''):'未分区';
    map.title=label+' · '+(report.materials[material]?.label||'待确认');
  };
  for(const b of $('apModes').children)b.onclick=()=>{
    mode=b.dataset.map;team='';picked=0;update();
  };
  $('apMix').oninput=draw;
  $('apSavePng').onclick=()=>{
    cancelAnimationFrame(frame);paint();
    map.toBlob(blob=>{if(blob)download({name:'OysterLightLab-Apollo-'+mode+'.png',blob});},'image/png');
  };
  $('apSaveJson').onclick=()=>{
    const content={...report,edits};
    download({name:'OysterLightLab-Apollo.json',blob:new Blob([JSON.stringify(content,null,2)],{type:'application/json'})});
  };
  return {setup,clear,lock,load,request,exportChanges,restore,field,ensure};
};
