'use strict';
// An independent, discardable draft. Only "Keep" transfers edits to the preview.
window.OysterProofPanel=function({call,mark,render,setRange,notice,state,accept}){
  const $=id=>document.getElementById(id),P=window.OysterPaint,F=P.precision;
  const edit=$('proofDialog'),nav=$('proofNav'),viewport=$('proofImage');
  const photo=$('proofPhoto'),overlay=$('proofOverlay'),tools=$('proofManual');
  const controls=['fineBlack','fineIn','fineOut','fineWhite'];
  const tones=['fineLow','fineMid','fineHigh'];
  let working,view,index,mode,focus,job=null,history=[],pending=[],stroke=null,navContext,full=false;
  function penPoint(e,pos){
    const pressure=e.pointerType==='pen'&&e.pressure>0?e.pressure:1;
    const radius=+$('radius').value*(.24+.76*pressure),feather=radius*+$('softness').value/100;
    return {...pos,radius,flow:+$('flow').value*pressure,feather,featherLeft:feather};
  }
  const A=P.adjustments;
  for(const [kind,{name}]of Object.entries(A.kinds))$('fineMethod').add(new Option(name,kind));
  function adjustmentFields(layer){
    const controls=$('adjustControls'),a=layer.adjustment;
    controls.hidden=!a;
    controls.replaceChildren();
    if(!a)return;
    const spec=A.kinds[a.kind];
    function entry(key,config,index){
      const input=document.createElement(config.type==='choice'?'select':'input');
      if(config.type==='choice'){
        for(const [value,label]of Object.entries(config.choices))input.add(new Option(label,value));
      }else if(config.type==='boolean')input.type='checkbox';
      else if(config.type==='color')input.type='color';
      else Object.assign(input,{type:'number',min:config.min,max:config.max,step:config.step||1});
      input.id='adjust-'+key+(index!=null?'-'+index:'');
      const label=config.name+(index!=null?' '+(index+1):'');
      input.setAttribute('aria-label',label);
      if(config.type==='boolean')input.checked=a[key];
      else input.value=index==null?a[key]:a[key][index];
      input.onchange=()=>{
        const next=structuredClone(a);
        if(index!=null)next[key][index]=input.valueAsNumber;
        else next[key]=input.type==='checkbox'?input.checked:input.type==='number'?input.valueAsNumber:input.value;
        try{
          const checked=A.valid(next);
          mark();layer.adjustment=checked;render();
        }catch(e){notice(e.message,true);fields(layer);}
      };
      return input;
    }
    for(const [key,f]of Object.entries(spec.fields)){
      const row=document.createElement('div'),title=document.createElement('label');
      row.className='adjustRow';title.textContent=f.name;title.htmlFor='adjust-'+key+(f.type==='triple'?'-0':'');
      row.append(title);
      if(f.type==='triple')for(let i=0;i<3;i++)row.append(entry(key,f,i));
      else row.append(entry(key,f));
      controls.append(row);
    }
    const tip=document.createElement('p');tip.textContent=spec.tip;controls.append(tip);
  }
  function replaceRange(layer,value){
    const {at,plan}=state();
    if(plan.layers[at]!==layer)return;
    try{
      const next=value?.colors.length?F.validColorRange(value):null;
      mark();
      if(next)layer.colorRange=next;else delete layer.colorRange;
      render();
    }catch(e){notice(e.message,true);rangeFields(layer);}
  }
  function rangeFields(layer){
    const v=layer.colorRange,box=$('sampleColors'),disabled=!v;
    $('sampleSettings').hidden=disabled;
    $('sampleReset').disabled=disabled;
    $('samplePick').disabled=v?.colors.length>=6;
    $('colorSummary').textContent=v?(v.mode==='include'?'选中':'保护')+' · '+v.colors.length+' 色':'未启用';
    const mode=$('sampleMode');
    mode.value=v?.mode||'include';
    box.replaceChildren();
    if(disabled)return;
    $('sampleLight').value=v.lightness;
    $('sampleTolerance').value=v.tolerance;
    $('sampleFeather').value=v.feather;
    v.colors.forEach((value,i)=>{
      const slot=document.createElement('span'),c=document.createElement('input'),b=document.createElement('button');
      c.type='color';c.value=value;c.title=value;
      c.setAttribute('aria-label','取样色 '+(i+1));
      c.onchange=()=>replaceRange(layer,{...v,colors:v.colors.map((h,k)=>k===i?c.value:h)});
      b.type='button';b.textContent='×';b.title='删除 '+value;
      b.setAttribute('aria-label','删除取样色 '+(i+1));
      b.onclick=()=>replaceRange(layer,{...v,colors:v.colors.filter((_,k)=>k!==i)});
      slot.append(c,b);box.append(slot);
    });
  }
  for(const key of ['sampleMode','sampleLight','sampleTolerance','sampleFeather']){
    $(key).onchange=()=>{
      const {plan,at}=state(),l=plan.layers[at];
      if(!l?.colorRange)return;
      replaceRange(l,{...l.colorRange,mode:$('sampleMode').value,lightness:$('sampleLight').valueAsNumber,
        tolerance:$('sampleTolerance').valueAsNumber,feather:$('sampleFeather').valueAsNumber});
    };
  }
  $('sampleReset').onclick=()=>{
    const {plan,at}=state(),l=plan.layers[at];
    if(l?.colorRange)replaceRange(l,null);
  };
  function sampleAt(p){
    const {img,plan,at}=state(),l=plan.layers[at];
    if(!l||!img)return;
    const x=P.clamp(Math.floor(img.width*p.x/1000),0,img.width-1);
    const y=P.clamp(Math.floor(img.height*p.y/1000),0,img.height-1),i=4*(y*img.width+x);
    if(!img.data[i+3])return notice('此处为透明像素，请改选可见区域。');
    const hex='#'+Array.from(img.data.subarray(i,i+3),v=>v.toString(16).padStart(2,'0')).join('').toUpperCase();
    const v=l.colorRange||{mode:$('sampleMode').value,tolerance:5,feather:8,lightness:40,colors:[]};
    if(v.colors.includes(hex))return notice('已选择 '+hex);
    if(v.colors.length===6)return notice('已取 6 色，可先删除相近的颜色。');
    replaceRange(l,{...v,colors:v.colors.concat(hex)});
    $('rangePanel').open=true;
    notice('已从原片取色 '+hex+'，可在「颜色范围」调整。');
  }
  function fields(layer){
    rangeFields(layer);
    const opt=layer.finish||F.defaultFinish(),curve=opt.curve.length>0;
    adjustmentFields(layer);
    $('fineMethod').value=layer.adjustment?.kind||(curve?(opt.luminosity?'luma':'rgb'):'color');
    $('curveFields').hidden=!curve;
    $('blend').hidden=curve;$('color').parentElement.hidden=curve||!!(layer.adjustment&&layer.adjustment.kind!=='photoFilter');
    tones.forEach((id,i)=>{$(id).value=curve?opt.curve[i]:0;});
    controls.forEach((id,i)=>{$(id).value=opt.range[i];});
    $('fineClip').checked=!!opt.clipGuard;
    $('fineShadow').checked=!!opt.shadowGuard;
    $('fineSource').value=opt.rangeSource||'original';
    $('rangeHint').textContent=opt.rangeSource==='underlying'?
      (F.underlyingRange(opt)?'随下方合成变化，可在 PS「混合颜色带」中再调。蒙版视图保留完整范围。':'当前覆盖全部明度。缩小范围后，PS 会按下方图层的明暗动态混合。'):
      '按原图明暗控制蒙版。暗端至渐入逐渐显现，渐出至亮端逐渐消失。沿边收敛只影响精细笔触。';
    setRange('fineLight',opt.protectHighlights);setRange('fineEdge',opt.edgeAware);
    const n=layer.regions.filter(r=>r.shape==='brush').length,k=layer.patches?.length;
    $('fineNote').textContent=(n?n+' 条精细笔触':'')+(k?' · '+k+' 处精修':'');
  }
  function update(event){
    const {plan,at}=state(),l=plan.layers[at];
    if(!l)return;
    const method=$('fineMethod').value,opt=structuredClone(l.finish||F.defaultFinish());
    const changed=event.target.id==='fineMethod',opening=changed&&!opt.curve.length;
    const advanced=Object.hasOwn(A.kinds,method);
    opt.curve=method==='color'||advanced?[]:opening?[0,10,0]:tones.map(id=>$(id).valueAsNumber);
    opt.range=controls.map(id=>$(id).valueAsNumber);
    opt.clipGuard=$('fineClip').checked;
    opt.shadowGuard=$('fineShadow').checked;
    opt.rangeSource=$('fineSource').value;
    opt.luminosity=method==='luma';opt.protectHighlights=+$('fineLight').value;opt.edgeAware=+$('fineEdge').value;
    try{
      const result=F.validFinish(opt);
      mark();l.finish=result;
      if(changed){
        if(advanced){
          l.adjustment=A.create(method);
          l.blend=method==='gradientMap'?'color':'normal';
          if(method==='photoFilter'&&l.color.toUpperCase()==='#FFFFFF')l.color='#F6C180';
        }else{
          delete l.adjustment;
          if(method!=='color')l.blend='normal';
        }
      }
      render();
    }catch(e){notice(e.message,true);fields(l);}
  }
  for(const id of [...controls,...tones,'fineLight','fineEdge','fineMethod','fineSource','fineClip','fineShadow'])$(id).onchange=update;
  const message=text=>{$('proofMessage').textContent=text;};
  const asUrl=bytes=>'data:image/png;base64,'+bytes;
  function lock(){
    for(const id of ['proofLayer','proofRun','proofUndo','proofManualRun','proofRewind','proofSize','proofKeep','proofRequest']){
      $(id).disabled=!!job;
    }
    $('proofWait').hidden=!job;$('proofCancel').hidden=!job;
    $('proofCancel').disabled=false;
    $('proofRun').disabled=!!job||!view||state().draft||!!pending.length;
    $('proofRun').title=state().draft?'灯位或绘光要求已更改，请先生成新预览。':'';
    $('proofManualRun').disabled=!!job||!pending.length;
    $('proofRewind').disabled=!!job||!pending.length;
    $('proofUndo').disabled=!!job||!history.length;
    $('proofKeep').disabled=!!job||!history.length||!!pending.length;
    $('proofLayer').disabled=$('proofSize').disabled=!!job||!!pending.length;
    nav.parentElement.inert=!!job||!!pending.length;
    overlay.style.pointerEvents=view&&!job&&tools.open?'auto':'none';
  }
  function modes(next){
    mode=next;
    if(view)photo.src=asUrl(view.images[mode]);
    for(const b of edit.querySelectorAll('[data-proof-mode]'))b.setAttribute('aria-pressed',String(b.dataset.proofMode===mode));
  }
  for(const b of edit.querySelectorAll('[data-proof-mode]'))b.onclick=()=>modes(b.dataset.proofMode);
  function size(){
    const s=viewport.querySelector('.proofSurface');
    if(!view)return;
    const {width,height}=view.rect;
    const z=full?1:Math.min(1,(viewport.clientWidth-10)/width,(viewport.clientHeight-10)/height);
    s.style.width=Math.max(1,Math.round(width*z))+'px';s.style.height=Math.max(1,Math.round(height*z))+'px';
    $('proofZoom').textContent=full?'适应窗口':'查看 100%';
    $('proofZoom').setAttribute('aria-pressed',String(full));
  }
  new ResizeObserver(size).observe(viewport);
  $('proofZoom').onclick=()=>{
    full=!full;size();
    viewport.scrollLeft=(viewport.scrollWidth-viewport.clientWidth)/2;
    viewport.scrollTop=(viewport.scrollHeight-viewport.clientHeight)/2;
  };
  function drawNav(){
    if(!navContext)return;
    const {img}=state(),ctx=nav.getContext('2d');
    ctx.drawImage(navContext,0,0,nav.width,nav.height);
    if(!view)return;
    const [a,b,c,d]=view.box,x=a*nav.width/1000,y=b*nav.height/1000,w=(c-a)*nav.width/1000,h=(d-b)*nav.height/1000;
    ctx.fillStyle='#0a163469';ctx.beginPath();ctx.rect(0,0,nav.width,nav.height);ctx.rect(x,y,w,h);ctx.fill('evenodd');
    ctx.lineWidth=4;ctx.strokeStyle='#fff';ctx.strokeRect(x,y,w,h);
    ctx.lineWidth=2;ctx.strokeStyle='#1967d2';ctx.strokeRect(x-2,y-2,w+4,h+4);
  }
  function show(v){
    view=v;
    const {rect,metrics:m}=v;
    overlay.width=rect.width;overlay.height=rect.height;
    $('proofSubtitle').textContent=(v.engine==='photoshop'?'Photoshop 原像素试画':state().source.document.local?'本机预览尺寸':'练习图本地预览')+
      ' · '+rect.width+' × '+rect.height+' px · '+rect.left+', '+rect.top;
    $('proofReading').textContent='亮度变化 '+(m.meanLumaChange>0?'+':'')+m.meanLumaChange+'　新增近白 '+m.newNearWhite+' px'+
      '　蒙版覆盖 '+m.maskPct+'%';
    drawNav();modes(mode);size();
  }
  async function run(action){
    if(job)return;
    const s=state(),id=crypto.randomUUID(),manual=action==='manual',refine=action==='refine';
    const args={id,token:s.source.token,focus:{...focus,size:+$('proofSize').value},gain:s.gain,clip:s.clip,index,plan:working};
    const wait=$('proofWait');
    job=id;lock();
    wait.textContent=refine?'Astra 正在复核局部…':'正在试画…';
    message(refine?'正在对照原片、试画与当前蒙版。':'准备局部图像。');
    try{
      if(manual){
        const plan=structuredClone(working),layer=plan.layers[index];
        (layer.patches??=[]).push({box:view.box,regions:structuredClone(pending),after:layer.regions.length});
        args.plan=P.validate(plan);
      }
      if(refine)Object.assign(args,{scene:s.scene,paintMode:s.paintMode,message:s.message,detail:$('proofRequest').value,confirm:true});
      const out=await call(refine?'refine':'proof',args);
      if(job!==id||!edit.open)return;
      if(refine||manual){
        if(manual||out.changed){
          history.push(working);
          working=manual?args.plan:P.validate(out.plan);
        }
        pending=[];mode='after';
      }
      show(refine?out.proof:out);
      message(refine?out.summary:manual?'手动笔触已试画。采用后才会进入当前方案。':
        s.draft?'灯位或要求已改变。此处只展示上一次的预览。':'点击右侧缩略图定位。试画不改原文档。');
    }catch(e){
      if(job===id){
        if(!refine&&!manual){view=null;photo.removeAttribute('src');drawNav();}
        message(e.message);
      }
    }finally{if(job===id){job=null;lock();}}
  }
  function select(x,y){
    if(job||pending.length)return;
    focus={x:P.clamp(x,0,1000),y:P.clamp(y,0,1000)};
    run('read');
  }
  nav.onclick=e=>{
    const r=nav.getBoundingClientRect();
    select((e.clientX-r.left)*1000/r.width,(e.clientY-r.top)*1000/r.height);
  };
  nav.onkeydown=e=>{
    const step=({ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowDown:[0,1],ArrowUp:[0,-1]})[e.key];
    if(!step)return;
    e.preventDefault();select(focus.x+step[0]*20,focus.y+step[1]*20);
  };
  $('proofSize').onchange=()=>run('read');
  $('proofLayer').onchange=()=>{index=+$('proofLayer').value;run('read');};
  $('proofRun').onclick=()=>run('refine');
  $('proofManualRun').onclick=()=>run('manual');
  $('proofRewind').onclick=()=>{pending.pop();overlayInk();lock();};
  $('proofUndo').onclick=()=>{if(history.length){working=history.pop();pending=[];overlayInk();run('read');}};
  $('proofKeep').onclick=()=>{
    if(job||!history.length||pending.length)return;
    const plan=working,i=index;
    edit.close();accept(plan,i);
  };
  function close(){
    if(job)call('cancel',{id:job}).catch(()=>{});
    job=null;working=null;history=[];pending=[];view=null;stroke=null;navContext=null;
    photo.removeAttribute('src');overlay.width=overlay.height=nav.width=nav.height=0;
  }
  $('proofClose').onclick=()=>edit.close();
  edit.onclose=close;
  $('proofCancel').onclick=()=>{
    if(job){$('proofCancel').disabled=true;message('已请求取消，等待当前本地操作退出。');call('cancel',{id:job}).catch(e=>message(e.message));}
  };
  tools.ontoggle=lock;
  function overlayInk(){
    if(!view)return;
    const {width:w,height:h}=view.rect,ctx=overlay.getContext('2d');
    ctx.clearRect(0,0,w,h);
    for(const line of pending){
      const p=line.points;
      ctx.beginPath();ctx.lineCap='round';ctx.lineJoin='round';
      ctx.lineWidth=Math.max(1,p[0].radius*Math.min(w,h)/500);
      ctx.strokeStyle=line.op==='erase'?'#ff8e6c94':'#55bfff94';
      ctx.moveTo(p[0].x*w/1000,p[0].y*h/1000);
      for(const v of p)ctx.lineTo(v.x*w/1000,v.y*h/1000);
      ctx.stroke();
    }
  }
  function position(e){
    const {width,height}=view.rect,s=1000/Math.min(width,height);
    const n=(k,a,b)=>P.clamp(+$(k).value,a,b),r=overlay.getBoundingClientRect();
    const pressure=e.pointerType==='pen'&&e.pressure>0?e.pressure:1;
    return {x:+P.clamp((e.clientX-r.left)*1000/r.width,0,1000).toFixed(3),
      y:+P.clamp((e.clientY-r.top)*1000/r.height,0,1000).toFixed(3),
      radius:Math.min(1500,n('proofRadius',.25,200)*s*(.25+.75*pressure)),
      feather:Math.min(1500,n('proofRight',0,240)*s),featherLeft:Math.min(1500,n('proofLeft',0,240)*s),
      flow:n('proofFlow',1,100)*pressure};
  }
  overlay.onpointerdown=e=>{
    if(e.button!==0||stroke||job||!view||!tools.open)return;
    if(pending.length>=32){message('请先试画这 32 条笔触。');return;}
    const line=F.currentStroke({shape:'brush',op:$('proofOperation').value,points:[position(e)]});
    pending.push(line);stroke={id:e.pointerId,line};overlay.setPointerCapture(e.pointerId);
    message('彩色线条表示笔触的位置。点击「试画手动笔触」查看实际效果。');
    overlayInk();lock();
  };
  overlay.onpointermove=e=>{
    if(stroke?.id!==e.pointerId)return;
    const p=position(e),line=stroke.line,last=line.points.at(-1);
    if(Math.hypot(last.x-p.x,last.y-p.y)<.55)return;
    if(line.points.length>=256)line.points=F.simplify(line.points,180,view.rect.width,view.rect.height);
    line.points.push(p);overlayInk();
  };
  overlay.onlostpointercapture=e=>{
    if(stroke?.id!==e.pointerId)return;
    stroke.line.points=F.smoothStroke(stroke.line.points,view.rect.width,view.rect.height,
      {taper:$('proofTaper').checked,smoothing:+$('proofSmooth').value/100});
    stroke=null;overlayInk();
  };
  $('openProof').onclick=()=>{
    const s=state();
    if(!s.source||!s.plan.layers[s.at]||edit.open)return;
    working=structuredClone(s.plan);index=s.at;
    mode='after';pending=[];history=[];full=false;
    const pick=$('proofLayer');
    pick.replaceChildren();
    for(const [i,l] of working.layers.entries())if(l.visible&&l.opacity)pick.add(new Option(l.name,i));
    pick.value=index;
    tools.open=false;$('proofRequest').value='';
    const l=working.layers[index],region=l.regions.find(r=>r.op==='paint');
    const point=region?.points[Math.floor(region.points.length/2)];
    const centre=region?.shape==='ellipse'?{x:(region.points[0].x+region.points[1].x)/2,y:(region.points[0].y+region.points[1].y)/2}:point;
    focus={x:P.clamp(centre?.x??500,0,1000),y:P.clamp(centre?.y??500,0,1000)};
    navContext=document.createElement('canvas');navContext.width=s.img.width;navContext.height=s.img.height;
    navContext.getContext('2d').putImageData(s.img,0,0);
    const zoom=Math.min(520/s.img.width,350/s.img.height);
    nav.width=Math.max(1,Math.round(s.img.width*zoom));nav.height=Math.max(1,Math.round(s.img.height*zoom));
    drawNav();edit.showModal();run('read');
  };
  return {fields,penPoint,sampleAt};
};
