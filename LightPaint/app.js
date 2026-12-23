(()=>{
  'use strict';
  const P=window.OysterPaint,$=id=>document.getElementById(id),all=q=>[...document.querySelectorAll(q)];
  const paths={
    spark:'M10 3c-1.3 6.3-2 7.4-8 9 6 1.5 6.7 2.5 8 9 1.3-6.5 2-7.5 8-9-6-1.6-6.7-2.7-8-9Z M19 2v6 M16 5h6 M19 17v5 M16.5 19.5h5',
    orbit:'M12 8a4 4 0 1 0 .01 8A4 4 0 0 0 12 8 M21 5C17 1 0 15 3 19S24 9 21 5 M4 8a9 9 0 0 1 12-4M20 16a9 9 0 0 1-12 4',
    plus:'M12 5v14M5 12h14',minus:'M5 12h14',x:'m6 6 12 12M6 18 18 6',
    out:'M6 18 18 6M7 6h11v11',up:'m6 15 6-6 6 6',down:'m6 9 6 6 6-6',
    back:'m14 5-7 7 7 7',next:'m9 6 6 6-6 6',drag:'m8 7-5 5 5 5 M16 7l5 5-5 5',
    help:'M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20M9 9a3 3 0 1 1 4 3c-1 .5-1 1-1 2M12 17v.2',
    tune:'M3 6h6m4 0h8M3 12h11m4 0h3M3 18h2m4 0h12M9 4v4m7 2v4m-9 2v4',
    photo:'M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Zm-2 13 5-5 4 4 4-6 5 6M9 8a1 1 0 1 0 0 2 1 1 0 1 0 0-2',
    split:'M12 2v20M8 5H4a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h4M16 5h4a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1h-4',
    undo:'m8 5-5 5 5 5M3 10h12a5 5 0 0 1 0 10H9',redo:'m16 5 5 5-5 5m5-5H9a5 5 0 0 0 0 10h6',
    reset:'M3 11a9 9 0 1 1 2 7M3 5v6h6',fit:'M9 4H4v5M15 4h5v5M20 15v5h-5M4 15v5h5',
    hand:'M7 12V5a1.6 1.6 0 0 1 3.2 0v5V3a1.6 1.6 0 0 1 3.2 0v7-6a1.6 1.6 0 0 1 3.2 0v7-4a1.6 1.6 0 0 1 3.2 0v8a7 7 0 0 1-7 7c-3 0-5-1-7-4l-3-5c-1-2 1-4 3-2l1.2 1.5',
    brush:'M9 13 18 3c2-2 5 1 3 3l-10 9M8 13c-4-1-4 5-6 7 4 1 8 0 9-3 1-2-1-4-3-4Z',
    erase:'M10 20h11M5 10l9-8 8 8-10 10H8l-6-6 3-4ZM7 9l8 8',
    mask:'M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18Zm0 0v18m4-16v14m3-12v10',
    light:'M9 18h6m-5 3h4M9 15c0-2.7-3.5-3-3.5-7a6.5 6.5 0 0 1 13 0c0 4-3.5 4.3-3.5 7Z',
    layers:'m2 7 10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5',
    notes:'M4 3h12l4 4v14H4V3ZM15 3v5h5M8 12h8m-8 4h6',
    eye:'M2 12c3-5 6-7 10-7s7 2 10 7c-3 5-6 7-10 7s-7-2-10-7Zm10-3a3 3 0 1 0 0 6 3 3 0 0 0 0-6',
    off:'m3 3 18 18M9 5a10 10 0 0 1 3-.4c4 0 7 2.4 10 7.4l-3 4M5 7l-3 5c3 5 6 7 10 7 2 0 3-.3 4-1m-7-8a3 3 0 0 0 5 5',
    folder:'M3 5a1 1 0 0 1 1-1h6l2 3h8a1 1 0 0 1 1 1v11H3V5ZM3 10h18',
    send:'M4 16v4h16v-4M12 16V3m-5 5 5-5 5 5',save:'M4 16v4h16v-4M12 3v13m-5-5 5 5 5-5',
    trash:'M4 6h16M9 3h6M6 6l1 15h10l1-15m-8 4v7m4-7v7',check:'m4 12 5 5 11-11'
  };
  function icon(key){
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('aria-hidden','true');
    const p=document.createElementNS(svg.namespaceURI,'path');p.setAttribute('d',paths[key]);svg.append(p);return svg;
  }
  const el=(tag,cls,label)=>{const x=document.createElement(tag);if(cls)x.className=cls;if(label)x.textContent=label;return x;};
  const pressed=(b,v)=>b.setAttribute('aria-pressed',String(!!v));
  all('[data-icon]').forEach(b=>b.prepend(icon(b.dataset.icon)));
  all('.fold').forEach(b=>{
    b.append(icon('down'));
    b.onclick=()=>{const area=$(b.getAttribute('aria-controls'));area.hidden=!area.hidden;b.setAttribute('aria-expanded',String(!area.hidden));};
  });
  for(const [id,set] of Object.entries({blend:P.blends,tones:P.tones}))for(const [k,v] of Object.entries(set))$(id).add(new Option(v,k));
  function slider(s){
    s.style.setProperty('--range',100*(s.value-s.min)/(s.max-s.min)+'%');
    const label=$(s.id+'Value')||$(s.id+'Tag');if(label)label.textContent=s.value+'%';
  }
  all('input[type=range]').forEach(s=>{slider(s);s.addEventListener('input',()=>slider(s));});
  const view=$('viewport'),photo=$('photo'),before=$('before'),after=$('after');
  let config={},sample,source,img,clip,masks=[],scene=null,initial,plan={layers:[]},at=0;
  let mode='compare',tool='move',maskMode=false,zoom=1,panX=0,panY=0,split=.46,base=1,drag=null,space=false;
  let busy='',applied=false,editing=false,undo=[],redo=[],gain=100,timer,cancelId='',toastTimer;
  const current=()=>plan.layers[at];
  const selectedOnly=()=>!!clip&&$('clip').checked;
  const placeholder=$('message').placeholder;
  const chosenMode=()=>P.paintMode($('modeCreate').checked?'create':'enhance');
  function updateMode(mode=chosenMode()){
    const create=P.paintMode(mode)==='create';
    $('modeCreate').checked=create;$('modeEnhance').checked=!create;
    const specified=scene?.lights.some(l=>lampSettings(l).relight?.mode==='create');
    $('modeHint').textContent=create?
      (scene?.scene.lossless&&!scene.scene.darken?'无损模式仅补光。用柔光塑造受光面，保留原有暗部。':
        scene?.lights.length?'按灯位重塑主光、投影与反射，结合光影经验安排明暗。':'结合光影经验重塑主光与投影，留空可由 Astra 自主设计。'):
      (specified?'保留现场光，另外落实已指定的造光灯。':'沿用原片的光向，补足暗部、反射与局部层次。');
    $('message').placeholder=create?'可以留空，或指定光线的落点、氛围和需要保护的部位…':
      scene?'留空将按 3D 布光绘制，也可以补充要保护的部位或光感…':placeholder;
    $('generateLabel').textContent=create?'生成造光预览':scene?'按 3D 布光生成预览':'生成绘光预览';
    $('empty').textContent=create?'可直接生成新光感，也可以指定灯位和受光对象。':
      scene?'灯位已就绪，点上方蓝色按钮生成图层。也可以点 ＋ 手绘。':'输入要求生成预览，或点 ＋ 新建图层并用画笔绘制。';
  }
  $('paintModes').onchange=()=>{updateMode();locks();};
  const requestKey=()=>JSON.stringify([chosenMode(),$('message').value.trim(),scene?{...scene.scene,selected:undefined}:null,$('refs').checked,apollo.request()]);
  let plannedFor=null,initialPractice=false;
  let proofPhoto=null;
  function proofKey(){
    return JSON.stringify([source?.token,plan.layers,plan.probes,gain,selectedOnly(),img.apollo?.signature]);
  }
  const isProof=()=>drag?.type!=='gradient'&&!!proofPhoto&&proofPhoto.key===proofKey();
  $('verifyPS').onclick=async()=>{
    if(!current()||applied||busy||source.document.local||source.token==='sample')return;
    await task('正在 Photoshop 副本上校样，原文档保持不变',async()=>{
      const key=proofKey(),result=await call('overview',{token:source.token,plan,gain,clip:selectedOnly()});
      const full=await data('data:image/png;base64,'+result.pixels);
      if(key!==proofKey()||full.width!==img.width||full.height!==img.height)throw Error('画面已变化，请重新校样。');
      proofPhoto={key,data:full.data,native:result.native};
      maskMode=false;setMode('compare');draw();
      notice('已切换为 Photoshop 合成结果。调整图层后自动恢复快速预览。');
    });
  };

  function modalChoice(id){
    return new Promise(resolve=>{
      const modal=$(id);modal.returnValue='cancel';
      modal.addEventListener('close',()=>resolve(modal.returnValue==='ok'),{once:true});
      modal.showModal();
    });
  }
  $('quitCritique').onclick=()=>$('critiqueDialog').close('cancel');
  $('critiqueSplit').oninput=()=>$('critiquePhotos').style.setProperty('--position',$('critiqueSplit').value+'%');
  const critiquePhoto=(id,bytes)=>{$(id).src='data:image/png;base64,'+bytes;};
  async function compareSuggestion(result,key){
    const {changed,summary,log,before,after,previous,reading}=result;
    $('critiqueHeading').textContent=changed?'建议修改 '+log.length+' 处':'建议保留当前效果';
    $('critiqueSummary').textContent=summary;
    const area=$('critiqueImpact'),list=$('impactList'),rows=previous.localImpact||[];
    area.hidden=!rows.length;area.open=false;
    list.replaceChildren();
    const signed=n=>(n>0?'+':'')+n.toFixed(1);
    for(const row of rows){
      const block=el('section');
      block.append(el('strong','',P.roles[row.role]));
      for(const item of row.contributions){
        const line=el('div'),name=plan.layers[item.layer-1]?.name;
        line.append(el('span','',name||'第 '+item.layer+' 层'),
          el('span','',item.contrastPoints!=null?'纹理反差 '+signed(item.contrastPoints)+' 个百分点':
              Math.abs(item.delta)>=Math.abs(item.redMinusBlue)*.55?'亮度 '+signed(item.delta):'红减蓝 '+signed(item.redMinusBlue)));
        block.append(line);
      }
      list.append(block);
    }
    $('critiqueLog').replaceChildren();
    for(const item of log){
      const line=el('section'),name=P.adjustments.kinds[item.tool]?.name||(item.tool==='curves'?'曲线':'纯色');
      const detail=item.window?'明度范围与高光保护':item.from===null?'新增 · '+item.to+'%':item.from===item.to?'微调参数':item.from+'% → '+item.to+'%';
      line.append(el('b','',item.name+' · '+name+' · '+detail),el('p','',item.purpose));
      if(item.window)line.append(el('p','',item.window.join(' → ')));
      $('critiqueLog').append(line);
    }
    const metric=(r,title)=>title+'新增近白 '+r.newNearWhites+'，通道触顶 '+r.newClips+'，归零 '+r.newChannelFloors+' 个像素';
    $('critiqueStats').textContent=metric(previous,'当前')+(changed?'。'+metric(reading,'建议方案'):'')+
      (previous.grid&&reading.grid?'。按原尺寸合成测量，8 位读数。':'。数值取自校样预览。');
    const extra=reading.flags.filter(key=>!previous.flags.includes(key));
    const lampIssue=changed&&window.OysterReview.lampWarning(reading.lightChecks||[]);
    $('critiqueRisks').textContent=[extra.length?'建议方案新增 '+extra.length+' 项提醒，请核对照片后决定是否采用。':'',
      lampIssue?'建议方案的快速预览提示 '+lampIssue+'。请核对指定造光。':''].filter(Boolean).join(' ');
    $('critiqueCompare').hidden=$('critiqueAfter').hidden=$('takeCritique').hidden=!changed;
    $('critiquePhotos').classList.toggle('split',changed);
    $('critiqueSplit').value=50;$('critiqueSplit').oninput();
    critiquePhoto('critiqueBefore',before);
    if(changed)critiquePhoto('critiqueAfter',after);
    try{
      const adopt=await modalChoice('critiqueDialog')&&changed;
      if(key!==proofKey())throw Error('画面已变化，本次复核结果没有载入。');
      const pixels=await data('data:image/png;base64,'+(adopt?after:before));
      if(pixels.width!==img.width||pixels.height!==img.height)throw Error('校样尺寸与当前照片不一致。');
      if(adopt){
        const checked=P.validate(result.plan);
        const selected=at+log.filter(item=>item.action==='add'&&item.layer<=at).length;
        mark();plan=checked;at=selected;editing=true;
      }
      const measured=adopt?reading:previous;
      proofPhoto={key:proofKey(),data:pixels.data,native:measured?.grid?measured:null};
      maskMode=false;render();setMode('compare');
      notice(adopt?'已采用建议，随时可以撤销。Photoshop 原片未修改。':'已保留原方案，显示 Photoshop 合成效果。');
    }finally{
      for(const id of ['critiqueBefore','critiqueAfter'])$(id).removeAttribute('src');
    }
  }
  $('openCritique').onclick=async()=>{
    if(!current()||applied||busy||hasDraft()||source.document.local||source.token==='sample')return;
    const key=proofKey();
    if(!await modalChoice('critiqueRequest')||key!==proofKey()||hasDraft())return;
    cancelId=crypto.randomUUID();
    await task('正在校样并请 Astra 检查明暗和光色',async()=>{
      const res=await call('critique',{id:cancelId,token:source.token,plan,gain,clip:selectedOnly(),confirm:true,
        paintMode:chosenMode(),scene:scene?.scene,allowWindow:$('critiqueWindow').checked,message:$('message').value.trim(),detail:$('critiqueDetail').value.trim()});
      if(key!==proofKey())throw Error('画面已变化，本次复核已丢弃。');
      $('progress').hidden=true;
      await compareSuggestion(res,key);
    },true);
  };

  const review=window.OysterReviewPanel({call,download,context:()=>({img,plan,masks,gain,proof:isProof()?proofPhoto.data:null,
    native:isProof()?proofPhoto.native:null,scene:scene?.scene,ap:apollo.request(),paintMode:chosenMode(),draft:hasDraft(),
    clip:selectedOnly()?clip:null,message:$('message').value.trim(),applied})});
  const apollo=window.OysterApollo({call,data,download,mark,render,dialog,locks,notice,task,
    context:()=>({img,source,layer:current(),applied,clip:selectedOnly()?clip:null,
      bound:!![plan,initial?.plan,...undo.map(x=>x.plan),...redo.map(x=>x.plan)].some(p=>p?.layers.some(l=>l.areas))})});
  const hasDraft=()=>!!current()&&plannedFor!==null&&plannedFor!==requestKey();
  const fine=window.OysterProofPanel({call,mark,render,setRange,notice,
    state:()=>({source,img,at,plan,gain,clip:selectedOnly(),paintMode:chosenMode(),scene:scene?.scene,message:$('message').value.trim(),draft:hasDraft()}),
    accept:(value,index)=>{mark();plan=value;at=index;editing=true;maskMode=false;render();setMode('after');}});
  const coverage=new WeakMap();
  function writable(l,i){
    const mask=masks[i],within=selectedOnly();
    if(!mask||!l.visible||!l.opacity)return false;
    if(!coverage.has(mask))coverage.set(mask,{});
    const cache=coverage.get(mask);
    return cache[within]??=P.hasCoverage(mask,within?clip:null);
  }
  function canPaint(){
    const left=P.remaining(plan);
    if(left.regions<1||left.points<1){notice('方案已达到笔画上限，请撤销部分笔画或删除不需要的层。');return 0;}
    return Math.min(left.points,P.limits.stroke);
  }
  async function call(name,body){
    const res=await fetch('/api/'+name,body?{method:'POST',headers:{'Content-Type':'application/json','X-Oyster-Paint':config.key},body:JSON.stringify(body)}:{cache:'no-store'});
    const v=await res.json();if(!res.ok)throw Error(v.error||'操作失败');return v;
  }
  function notice(s,warning=false){
    $('toast').firstElementChild.textContent=s;$('toast').hidden=false;
    clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,warning?11000:3600);
  }
  $('dismiss').onclick=()=>$('toast').hidden=true;
  function dialog(title,paragraphs,choices=[],buttons=[]){
    if($('dialog').open)return Promise.resolve('');
    $('dialogTitle').textContent=title;
    const body=$('dialogBody');body.replaceChildren();$('dialogButtons').replaceChildren();
    for(const p of paragraphs)body.append(el(p.startsWith('##')?'h3':'p','',p.replace(/^##/,'')));
    function finish(k){$('dialog').close(k);}
    for(const [k,i,t,s] of choices){
      const b=el('button','entry'),desc=el('span');desc.append(el('strong','',t),el('small','',s));
      b.append(icon(i),desc);b.onclick=()=>finish(k);body.append(b);
    }
    for(const [k,s,c] of buttons){const b=el('button',c,s);b.onclick=()=>finish(k);$('dialogButtons').append(b);}
    $('dialog').returnValue='';$('dialog').showModal();
    return new Promise(resolve=>$('dialog').onclose=()=>resolve($('dialog').returnValue));
  }
  $('close').onclick=()=>$('dialog').close('');
  const ask=(title,ps,ok)=>dialog(title,ps,[],[['','取消',''],['yes',ok,'primary']]);
  function locks(){
    const local=!!source?.document.local,fromPS=!!source&&source.token!=='sample'&&!local;
    apollo.lock(!!busy);$('openLocal').disabled=!!busy;
    const ink=plan.layers.some(writable),pending=hasDraft()&&!applied;
    $('pendingInput').hidden=!pending;
    refreshLampEyes();
    $('apply').disabled=local||!!busy||applied||!gain||!current()||!ink;
    $('apply').title=local?'本机照片只供预览。请从 Photoshop 读取后绘制。':applied?'继续绘光前，请重新读取照片。':!ink&&selectedOnly()?'可见光层与选区没有重叠。':pending?'新指令尚未应用，写入时只使用当前预览。':'';
    $('generate').disabled=!!busy||!source||(!scene&&chosenMode()==='enhance'&&!$('message').value.trim())||applied;
    $('modeEnhance').disabled=$('modeCreate').disabled=!!busy||applied;
    $('undo').disabled=!!busy||!undo.length;$('redo').disabled=!!busy||!redo.length;
    $('proofBar').hidden=!fromPS||!current()||applied;
    $('verifyPS').disabled=!!busy||!ink||!gain||applied||!fromPS;
    $('openCritique').disabled=$('verifyPS').disabled||pending;
    $('openCritique').title=pending?'请先应用已更改的指令或布光':'比较原片和 Photoshop 校样，先看建议再决定是否采用';
    $('proofQuality').textContent=isProof()?(proofPhoto.native?'原尺寸已校样':'Photoshop 已校样'):'快速预览 · 局部颜色可能有差别';
    $('openProof').disabled=!!busy||applied||!current()?.visible||!current()?.opacity||!gain;
    $('mask').disabled=!current();$('readPlan').disabled=!plan.summary;
    $('reset').disabled=!!busy||!initial;
    $('read').lastElementChild.textContent=fromPS?'重新读取':'读取 Photoshop';
    $('read').disabled=!!busy;
    for(const id of ['files','addLayer','pickScene','removeScene','followStage','gain','clip','refs','prompts','message','clearPrompt','openReview'])$(id).disabled=!!busy;
    $('layerPanel').inert=!!busy;
    $('apply').lastChild.textContent=local?'本机照片仅预览':applied?'已写入 Photoshop':'写入 Photoshop';
    for(const b of all('[data-tool]'))b.disabled=b.dataset.tool!=='move'&&(!current()||!!busy);
  }
  async function task(text,fn,canStop=false){
    if(busy)return;
    busy=text;locks();$('toast').hidden=true;$('progress').hidden=false;$('progressMessage').textContent=text;
    $('cancel').hidden=!canStop;$('cancel').disabled=false;$('seconds').textContent='';
    const started=Date.now();
    timer=setInterval(()=>$('seconds').textContent=Math.round((Date.now()-started)/1000)+'s',1000);
    try{await fn();}
    catch(e){notice(e.message==='Failed to fetch'?'本机服务已断开，请运行 LightPaint/Start.cmd。':e.message,true);}
    finally{busy='';clearInterval(timer);cancelId='';$('progress').hidden=true;locks();}
  }
  $('cancel').onclick=()=>{$('cancel').disabled=true;call('cancel',{id:cancelId}).catch(e=>notice(e.message,true));};
  function setRange(id,value){$(id).value=value;slider($(id));}
  function data(src){
    return new Promise((resolve,reject)=>{
      const i=new Image();i.onload=()=>{
        const c=el('canvas');c.width=i.width;c.height=i.height;
        const ctx=c.getContext('2d');ctx.drawImage(i,0,0);resolve(ctx.getImageData(0,0,i.width,i.height));
      };i.onerror=()=>reject(Error('无法读取预览图'));i.src=src;
    });
  }
  async function loadPhoto(next){
    const demo=next.token==='sample',url='data:image/png;base64,';
    const pixels=await data(demo?'/assets/studio.png':url+next.image);
    clip=next.selection?(await data(url+next.selection)).data.filter((_,i)=>i%4===0):null;
    const keepPrompt=!demo&&source?.token==='sample'&&$('message').value!==sample.message;
    proofPhoto=null;$('critiqueDetail').value='';resetTrace();
    source={token:next.token,document:next.document,version:next.version};img=pixels;img.depth=next.document.depth;img.profile=next.document.profile;review.reset();apollo.clear();
    applied=false;$('clip').checked=!!clip;$('clip').parentElement.hidden=!clip;
    $('fileTitle').textContent=source.document.name;$('fileTitle').title=source.document.name;
    $('fileSize').textContent=source.document.width+' × '+source.document.height+(img.profile==='a98'?' · Adobe RGB':'');
    $('fileSize').title=img.profile==='a98'?'预览从 sRGB 快照估算 Adobe RGB 图层，请用 PS 校样检查饱和色。':
      img.profile==='other'?'当前颜色配置使用 sRGB 快速预览，请用 PS 校样复核。':'';
    before.width=after.width=img.width;before.height=after.height=img.height;
    before.getContext('2d').putImageData(img,0,0);
    if(!keepPrompt)$('message').value=demo?sample.message:'';
    updateMode(demo?P.paintMode(sample.paintMode):chosenMode());
    setPlan(demo?sample.plan:{summary:'',layers:[]},demo?1:0);
    setMode(demo?'compare':'before');fit();
    $('loading').hidden=true;
    await apollo.load();
  }
  function setPlan(input,index=0,strength=100){
    plan=structuredClone(input);at=index;gain=strength;editing=false;maskMode=false;
    plannedFor=input.summary?requestKey():null;
    initialPractice=input===sample.plan;
    undo=[];redo=[];initial=snapshot();setTool('move');render();
    if($('layerPanel').hidden)document.querySelector('[aria-controls="layerPanel"]').click();
  }
  function snapshot(){return structuredClone({plan,at,gain});}
  function mark(){
    undo.push(snapshot());if(undo.length>50)undo.shift();redo=[];locks();
  }
  function restore(v){
    if(!v)return;
    plan=v.plan;at=v.at;gain=v.gain;
    if(!current()){editing=false;setTool('move');maskMode=false;}
    render();
  }
  $('undo').onclick=()=>{if(undo.length){redo.push(snapshot());restore(undo.pop());}};
  $('redo').onclick=()=>{if(redo.length){undo.push(snapshot());restore(redo.pop());}};
  $('reset').onclick=()=>{mark();restore(structuredClone(initial));fit();};
  function draw(){
    if(!img)return;
    let out;
    if(maskMode&&masks[at]){
      const m=masks[at];out=new Uint8ClampedArray(img.data.length);
      for(let i=0;i<m.length;i++){const a=m[i]*(selectedOnly()?clip[i]/255:1),p=i*4;out[p]=out[p+1]=out[p+2]=a;out[p+3]=255;}
    }else if(isProof())out=proofPhoto.data;
    else out=P.composite(img,plan.layers,masks,gain,selectedOnly()?clip:null);
    after.getContext('2d').putImageData(new ImageData(out,img.width,img.height),0,0);
    locks();viewState();traceRefresh();
  }
  function viewState(){
    pressed($('tracePick'),tool==='trace');
    const compare=mode==='compare'&&!maskMode;
    before.hidden=maskMode||mode==='after';after.hidden=!maskMode&&mode==='before';
    after.style.clipPath=compare?'inset(0 0 0 '+split*100+'%)':'none';
    $('tagBefore').hidden=!compare||split<.13;$('tagAfter').hidden=!maskMode&&(!compare||split>.83);
    $('tagAfter').textContent=maskMode?(current()?.name||'')+' · 蒙版':isProof()?'PS 校样':'绘光后';
    $('divider').hidden=!compare;$('divider').style.left=split*100+'%';
    $('divider').setAttribute('aria-valuenow',Math.round(split*100));
    pressed($('mask'),maskMode);
    for(const b of all('[data-mode]'))pressed(b,b.dataset.mode===mode&&!maskMode);
    for(const b of all('[data-tool]'))pressed(b,b.dataset.tool===tool);
    const grad=$('brushKind').value!=='brush';
    view.dataset.cursor=tool==='move'||space?'move':tool==='pick'||tool==='trace'||grad?'crosshair':'brush';
    document.querySelector('.brushTools').hidden=tool==='move'||tool==='pick'||tool==='trace';
    for(const id of ['radius','softness','midpoint']){
      const hidden=id==='midpoint'?!grad:grad;
      $(id).hidden=hidden;
      document.querySelector('label[for="'+id+'"]').hidden=hidden;
      if($(id+'Tag'))$(id+'Tag').hidden=hidden;
    }
    pressed($('samplePick'),tool==='pick');
    if(view.dataset.cursor!=='brush')$('cursor').hidden=true;
  }
  function setMode(next){
    mode=next;
    if(next!=='after')tool='move';
    if(maskMode){maskMode=false;draw();}else viewState();
  }
  function setTool(next){
    if(next!=='move'){
      if(!current()||busy)return;
      mode='after';if(!current().visible){mark();current().visible=true;draw();list();}
    }
    tool=next;viewState();
  }
  all('[data-mode]').forEach(b=>b.onclick=()=>setMode(b.dataset.mode));
  all('[data-tool]').forEach(b=>b.onclick=()=>setTool(b.dataset.tool));
  $('mask').onclick=()=>{maskMode=!maskMode;draw();};
  function layout(){
    if(!img)return;
    const width=view.clientWidth,height=view.clientHeight;
    base=Math.min(width/img.width,height/img.height);
    const w=img.width*base*zoom,h=img.height*base*zoom;
    panX=P.clamp(panX,-Math.max(0,(w-width)/2),Math.max(0,(w-width)/2));
    panY=P.clamp(panY,-Math.max(0,(h-height)/2),Math.max(0,(h-height)/2));
    Object.assign(photo.style,{width:w+'px',height:h+'px',left:((width-w)/2+panX)+'px',top:((height-h)/2+panY)+'px'});
    $('zoom').textContent=Math.round(base*zoom*100)+'%';
  }
  function fit(){panX=panY=0;zoom=1;layout();}
  function magnify(next,x=0,y=0){
    const prev=zoom;zoom=P.clamp(next,1,12);
    panX=x-(x-panX)*zoom/prev;panY=y-(y-panY)*zoom/prev;
    layout();
  }
  new ResizeObserver(layout).observe(view);
  $('minus').onclick=()=>magnify(zoom/1.25);$('plus').onclick=()=>magnify(zoom*1.25);
  $('zoom').onclick=()=>Math.abs(zoom*base-1)<.01?fit():magnify(1/base);
  $('fit').onclick=fit;
  view.ondblclick=()=>{if(tool==='move')fit();};
  view.addEventListener('wheel',e=>{
    if(!img||innerWidth<=790&&!e.ctrlKey)return;
    e.preventDefault();const r=view.getBoundingClientRect();
    magnify(zoom*Math.exp(-e.deltaY*.0012),e.clientX-r.left-r.width/2,e.clientY-r.top-r.height/2);
  },{passive:false});
  const locationOnPhoto=e=>{const r=photo.getBoundingClientRect();return {x:+((e.clientX-r.left)*1000/r.width).toFixed(3),y:+((e.clientY-r.top)*1000/r.height).toFixed(3)};};
  function shiftSplit(e){split=P.clamp(locationOnPhoto(e).x/1000,.015,.985);viewState();}
  $('divider').onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
    e.preventDefault();split=P.clamp(split+(e.key==='ArrowLeft'?-.02:.02),.015,.985);viewState();
  };
  function cursor(e){
    if(view.dataset.cursor!=='brush'||busy){$('cursor').hidden=true;return;}
    const c=$('cursor'),r=view.getBoundingClientRect();
    const px=Math.min(photo.clientWidth,photo.clientHeight)*$('radius').value/500;
    c.hidden=false;Object.assign(c.style,{width:px+'px',height:px+'px',left:e.clientX-r.left+'px',top:e.clientY-r.top+'px'});
  }
  let frame;
  function dragGradient(e){
    const r=photo.getBoundingClientRect(),v=view.getBoundingClientRect();
    const [start,end]=drag.line.points,p=locationOnPhoto(e);
    end.x=P.clamp(p.x,-1000,2000);end.y=P.clamp(p.y,-1000,2000);
    const dx=(end.x-start.x)*r.width/1000,dy=(end.y-start.y)*r.height/1000;
    const length=Math.hypot(dx,dy),guide=$('gradientLine');
    drag.valid=length>=2&&Math.hypot(end.x-start.x,end.y-start.y)>=.001;
    guide.hidden=!drag.valid;
    Object.assign(guide.style,{left:r.left-v.left+start.x*r.width/1000+'px',top:r.top-v.top+start.y*r.height/1000+'px',
      width:length+'px',transform:'rotate('+Math.atan2(dy,dx)+'rad)'});
    if(!frame)frame=requestAnimationFrame(paintFrame);
  }
  function paintFrame(){
    frame=null;
    if(!current())return;
    let l=current();
    if(drag?.type==='gradient'&&drag.valid){
      l=structuredClone(l);
      P.appendStroke(l,drag.line);
    }
    masks[at]=P.mask(l,img);draw();
  }
  $('brushKind').onchange=viewState;
  const traceLabels={stroke:'笔触与渐变',area:'区域保护',tone:'明度范围',highlight:'高光保护',clipGuard:'亮端通道保护',shadowGuard:'暗端通道保护',
    color:'颜色范围',dynamic:'混合颜色带',selection:'文档选区',opacity:'图层不透明度',gain:'整体强度'};
  const tracePanel=$('tracePanel'),marker=$('traceMarker'),traceRole=$('traceRole');
  let tracePoint=null,traceFrame=0;
  function resetTrace(){
    tracePoint=null;traceRole.replaceChildren();marker.hidden=true;tracePanel.open=false;$('traceTotal').textContent='';
  }
  function traceRefresh(){
    if(!tracePanel.open||!editing||!current()||!img||drag){
      marker.hidden=true;
      if(!tracePanel.open||!editing||!current())$('traceTotal').textContent='';
      return;
    }
    if(traceFrame)return;
    traceFrame=requestAnimationFrame(()=>{
      traceFrame=0;
      if(!tracePanel.open||!editing||!current()||!img||drag){marker.hidden=true;return;}
      const probes=P.validProbes(plan.probes);
      const last=traceRole.value;
      const names=probes.map(p=>p.role);
      if(names.join(',')!==traceRole.dataset.labels||!traceRole.options.length){
        traceRole.replaceChildren();
        for(const p of probes)traceRole.add(new Option(P.roles[p.role],p.role));
        traceRole.add(new Option('自选位置','point'));
        traceRole.dataset.labels=names.join(',');
        if(names.includes(last)||last==='point')traceRole.value=last;
      }
      const point=traceRole.value==='point'?tracePoint:probes.find(p=>p.role===traceRole.value);
      const rows=$('traceRows'),note=$('traceNote');
      rows.replaceChildren();$('traceTotal').textContent='';marker.hidden=true;
      if(!point){note.textContent='点「画面取点」，再点照片上的任意位置，查看这层光在哪里变弱。';return;}
      const {x,y,radius}=point;
      const r=Math.max(1,radius*Math.min(img.width,img.height)/1000);
      marker.style.cssText='left:'+x/10+'%;top:'+y/10+'%;width:'+200*r/img.width+'%;height:'+200*r/img.height+'%';
      marker.hidden=false;
      const result=P.traceMask(img,plan.layers,masks,at,point,gain,selectedOnly()?clip:null);
      if(!result){note.textContent='这里没有可见像素，请换一个取样位置。';return;}
      $('traceTotal').textContent=' · '+result.total+'%';
      for(const step of result.steps){
        const line=el('div'),track=el('i'),bar=el('b');
        bar.style.width=step.value+'%';track.append(bar);
        line.append(el('span','',traceLabels[step.key]),track,el('span','',step.value+'%'));
        rows.append(line);
      }
      const bad=result.steps.find((s,i)=>i>0&&result.steps[i-1].value>=15&&s.value<=result.steps[i-1].value*.42);
      const start=!current().visible?'本层已隐藏。':result.steps[0].value<.5?'取样点几乎没有笔触覆盖。':
        bad?'「'+traceLabels[bad.key]+'」削弱了大部分效果，请先核对这里是否需要保护。':'';
      note.textContent=start+'每行是经过该步骤后剩下的平均权重，按预览取样估算。最终亮度还取决于颜色、混合和其他图层。';
    });
  }
  tracePanel.ontoggle=()=>{
    if(!tracePanel.open&&tool==='trace')setTool('move');
    traceRefresh();
  };
  traceRole.onchange=traceRefresh;
  $('tracePick').onclick=()=>{
    if(tool==='trace'){setTool('move');return;}
    if(!current()||busy||drag)return;
    tool='trace';mode='after';maskMode=false;draw();
    notice('点按照片查看这一层的实际权重，Esc 取消。');
  };
  $('samplePick').onclick=()=>{
    if(tool==='pick'){setTool('move');setMode('after');return;}
    if(!current()||busy||drag)return;
    tool='pick';mode='before';maskMode=false;draw();
    notice('点按原图取色，Esc 取消。');
  };
  view.onpointerdown=e=>{
    if(!img||e.button>1||busy||drag)return;
    if(e.target.closest('#divider'))drag={type:'split'};
    else if(space||tool==='move'||e.button===1)drag={type:'pan',dx:panX-e.clientX,dy:panY-e.clientY};
    else if(current()&&e.target.closest('#photo')){
      if(tool==='trace'){
        tracePoint={...locationOnPhoto(e),radius:9};
        traceRole.value='point';setTool('move');traceRefresh();return;
      }
      if(tool==='pick'){
        fine.sampleAt(locationOnPhoto(e));setTool('move');setMode('after');return;
      }
      if(P.strokeCount(current())>=P.limits.perLayer){notice('本层笔画较多，请新建图层。');return;}
      const maxPoints=canPaint();if(!maxPoints)return;
      if($('brushKind').value!=='brush'){
        if(maxPoints<2){notice('渐变需要两个可用端点。');return;}
        const start=locationOnPhoto(e);
        drag={type:'gradient',valid:false,layer:current(),line:{op:tool,shape:'gradient',style:$('brushKind').value,
          flow:+$('flow').value,midpoint:+$('midpoint').value,smoothness:100,points:[start,{...start}]}};
      }else{
        mark();
        const line=P.precision.currentStroke({op:tool,shape:'brush',points:[fine.penPoint(e,locationOnPhoto(e))]});
        P.appendStroke(current(),line);drag={type:'draw',line,maxPoints};frame=requestAnimationFrame(paintFrame);
      }
    }else return;
    view.setPointerCapture(e.pointerId);drag.id=e.pointerId;
  };
  view.onpointermove=e=>{
    cursor(e);if(!drag||drag.id!==e.pointerId)return;
    if(drag.type==='split')shiftSplit(e);
    else if(drag.type==='gradient')dragGradient(e);
    else if(drag.type==='pan'){panX=e.clientX+drag.dx;panY=e.clientY+drag.dy;layout();}
    else{
      const p=locationOnPhoto(e),pts=drag.line.points,prev=pts.at(-1);
      p.x=P.clamp(p.x,-1000,2000);p.y=P.clamp(p.y,-1000,2000);
      if(Math.hypot(p.x-prev.x,p.y-prev.y)<Math.max(.25,prev.radius*.06))return;
      if(drag.maxPoints===1)return;
      if(pts.length>=drag.maxPoints)
        drag.line.points=P.precision.simplify(pts,Math.max(1,Math.floor(drag.maxPoints*.75)),img.width,img.height);
      drag.line.points.push(fine.penPoint(e,p));
      if(!frame)frame=requestAnimationFrame(paintFrame);
    }
  };
  view.onpointerleave=()=>$('cursor').hidden=true;
  view.onpointerup=e=>{if(drag?.type==='gradient'&&drag.id===e.pointerId)dragGradient(e);};
  view.onpointercancel=e=>{if(drag?.type==='gradient'&&drag.id===e.pointerId)drag.valid=false;};
  view.onlostpointercapture=e=>{
    if(!drag||e.pointerId!==drag.id)return;
    if(drag.type==='gradient'){
      $('gradientLine').hidden=true;
      cancelAnimationFrame(frame);frame=null;
      if(drag.valid&&current()===drag.layer){mark();P.appendStroke(current(),P.precision.validGradient(drag.line));}
      drag=null;render();return;
    }
    if(drag.type==='draw'){
      drag.line.points=P.precision.smoothStroke(drag.line.points,img.width,img.height,{limit:drag.maxPoints});
      cancelAnimationFrame(frame);paintFrame();list();
    }
    drag=null;traceRefresh();
  };
  function resize(x){if(innerWidth>790)document.documentElement.style.setProperty('--side',P.clamp(x,324,Math.min(548,innerWidth*.5))+'px');}
  $('splitter').onpointerdown=e=>$('splitter').setPointerCapture(e.pointerId);
  $('splitter').onpointermove=e=>{if($('splitter').hasPointerCapture(e.pointerId))resize(innerWidth-e.clientX);};
  $('splitter').ondblclick=()=>document.documentElement.style.removeProperty('--side');
  $('splitter').onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key))resize(document.querySelector('aside').clientWidth+(e.key==='ArrowLeft'?10:-10));};
  function thumb(index){
    const c=el('canvas');c.width=78;c.height=64;
    const ctx=c.getContext('2d'),d=ctx.createImageData(c.width,c.height),src=masks[index];
    for(let i=0;i<78*64;i++){
      const px=Math.floor((i%78+.5)*img.width/78)+Math.floor((Math.floor(i/78)+.5)*img.height/64)*img.width;
      const level=Math.round(27+Math.sqrt(src[px]/255)*216);
      d.data.set([level,level+3,level+7,255],i*4);
    }
    ctx.putImageData(d,0,0);return c;
  }
  function list(){
    $('count').textContent=plan.layers.length;
    $('empty').hidden=!!plan.layers.length;
    $('layerPanel').append($('layerFields'));
    $('layerList').replaceChildren();
    for(let i=plan.layers.length-1;i>=0;i--){
      const l=plan.layers[i],row=el('div','layer');
      row.classList.toggle('selected',at===i);
      row.classList.toggle('off',!l.visible);
      const eye=el('button','icon'),pick=el('button','choose'),holder=el('span','thumb'),t=el('b'),d=el('span','details');
      pick.title=l.purpose;pick.setAttribute('aria-label','调整 '+l.name);
      pick.setAttribute('aria-expanded',String(at===i&&editing));
      eye.title=(l.visible?'隐藏':'显示')+' '+l.name;eye.setAttribute('aria-label',eye.title);
      t.style.backgroundColor=l.color;holder.append(thumb(i),t);eye.append(icon(l.visible?'eye':'off'));
      const sources=[l.source,...(l.supports||[])].filter(Boolean);
      d.append(el('strong','',l.name),el('small','',(l.adjustment?P.adjustments.kinds[l.adjustment.kind].name:l.finish?.curve?.length?(l.finish.luminosity?'明度曲线':'RGB 曲线'):P.blends[l.blend])+
        (sources.length?' · 光源'+sources.join('+'):'')+(l.patches?.length?' · 精修 '+l.patches.length:'')));
      const arrow=el('span','openArrow');arrow.append(icon(at===i&&editing?'up':'next'));
      pick.append(holder,d,el('span','amount',Math.round(l.opacity)+'%'),arrow);
      eye.onclick=()=>{mark();l.visible=!l.visible;list();draw();};
      pick.onclick=()=>{
        if(drag)return;
        editing=at!==i||!editing;at=i;list();draw();
        if(editing)$('layerFields').scrollIntoView({behavior:'smooth',block:'nearest'});
      };
      row.append(pick,eye);$('layerList').append(row);
      if(at===i&&editing)$('layerList').append($('layerFields'));
    }
    fields();
  }
  function fields(){
    const l=current(),f=$('layerFields');
    f.hidden=!editing||!l;
    if(f.hidden&&tool==='trace')setTool('move');
    traceRefresh();
    if(f.hidden)return;
    apollo.field(l);
    fine.fields(l);
    $('layerName').value=l.name;$('purpose').textContent=l.purpose;
    $('blend').value=l.blend;$('tones').value=l.tones;
    $('color').value=l.color;$('color').nextElementSibling.style.background=l.color;
    setRange('opacity',l.opacity);$('upLayer').disabled=at===plan.layers.length-1;$('downLayer').disabled=at===0;
  }
  function render(){
    masks=plan.layers.map(l=>P.mask(l,img));
    setRange('gain',gain);list();draw();
  }
  $('addLayer').onclick=()=>{
    if(plan.layers.length>=P.limits.layers)return notice('当前最多使用 12 个图层。');
    if(!canPaint())return;
    mark();at=plan.layers.length;
    plan.layers.push({name:'手绘光 '+(at+1),source:0,purpose:'在画面上拖动画笔，或用橡皮擦修正边缘。',visible:true,
      blend:'screen',color:'#FFE1A7',opacity:52,tones:'all',
      regions:[{shape:'stroke',op:'paint',radius:1,feather:0,flow:0,points:[{x:0,y:0}]}]});
    if($('layerPanel').hidden)document.querySelector('[aria-controls="layerPanel"]').click();
    editing=true;maskMode=false;render();setTool('paint');$('layerFields').scrollIntoView({block:'nearest'});
  };
  $('deleteLayer').onclick=()=>{
    mark();plan.layers.splice(at,1);at=Math.max(0,at-1);editing=false;maskMode=false;setTool('move');render();
    notice('已移除图层，可以按 Ctrl+Z 撤销。');
  };
  function move(index){mark();const l=plan.layers.splice(at,1)[0];plan.layers.splice(index,0,l);at=index;render();}
  $('upLayer').onclick=()=>move(at+1);$('downLayer').onclick=()=>move(at-1);
  $('backLayer').onclick=()=>{editing=false;list();};
  $('layerName').onchange=()=>{mark();current().name=$('layerName').value.trim()||current().name;list();};
  for(const id of ['blend','tones'])$(id).onchange=()=>{mark();current()[id]=$(id).value;masks[at]=P.mask(current(),img);list();draw();};
  const changing=new Set();
  for(const id of ['gain','opacity','color']){
    const input=$(id);
    input.oninput=()=>{
      if(!changing.has(id)){mark();changing.add(id);}
      if(id==='gain')gain=+input.value;
      if(id==='opacity'){
        current().opacity=+input.value;
        document.querySelector('.selected .amount').textContent=input.value+'%';
      }
      if(id==='color'){
        current().color=input.value.toUpperCase();
        input.nextElementSibling.style.background=input.value;
        document.querySelector('.selected .thumb b').style.background=input.value;
      }
      draw();
    };
    input.onchange=input.onblur=()=>changing.delete(id);
  }
  $('clip').onchange=draw;
  $('readPlan').onclick=()=>dialog('绘光方案',[plan.summary,...plan.layers.flatMap(l=>['##'+l.name+' · '+P.blends[l.blend]+' '+l.opacity+'%',l.purpose])]);
  $('message').oninput=locks;
  $('clearPrompt').onclick=()=>{$('message').value='';$('message').focus();locks();};
  const recipes=[
    ['柔和窗光','从左前上方模拟大窗漫射光。保留表面纹理和接触影，右侧面比左侧暗一些，不改变背景颜色。'],
    ['暖光勾边','傍晚的暖光从右后方擦过主体，只在迎光边缘留一道窄亮边。用微弱冷天光补暗面，避免轮廓全亮。'],
    ['冷暖双灯','左上方用暖色大柔光箱塑形，右后方用细长的冷色条形灯勾边。让两种光自然交叠，阴影始终保留细节。'],
    ['产品质感','模拟柔光棚拍，抬起主体暗面，沿转折处留一条连续高光。压住背景溢光，保留细节、颜色和印刷文字。']
  ];
  $('prompts').onclick=async()=>{
    const k=await dialog('指令示例',['选中一条后，可以继续修改。'],recipes.map(([t,s],i)=>[String(i),'light',t,s]));
    if(k){$('message').value=recipes[+k][1];locks();$('message').focus();}
  };
  let linkTimer,linkJob;
  const lampSettings=l=>scene.scene.lights[l.source-1];
  $('aimClose').onclick=()=>$('aimDialog').close('cancel');
  async function aimLamp(l,cfg){
    if(!img||applied||busy)return;
    const previous=scene,old=cfg.relight,box=$('aimPhoto'),paper=$('aimImage'),dot=$('aimDot');
    const enabled=$('aimCreate'),subject=$('aimSubject');
    const follow=$('followStage').checked;
    $('aimTitle').textContent='光源 '+l.source+' · '+l.name;
    $('aimLabel').textContent=l.direction+' · '+l.quality+' · '+l.color;
    $('aimFollow').hidden=!follow;
    paper.width=before.width;paper.height=before.height;
    paper.getContext('2d').drawImage(before,0,0);
    box.style.width='min(100%, '+(45*paper.width/paper.height)+'vh)';
    paper.style.width='100%';
    enabled.checked=!!old;subject.value=old?.subject||'';
    let target=old?.target;
    function refresh(){
      dot.hidden=!target||!enabled.checked;
      if(target){
        dot.style.left=target.x/10+'%';dot.style.top=target.y/10+'%';
        dot.style.setProperty('--lamp',l.color);
      }
      $('aimClear').disabled=!target||!enabled.checked;
      $('aimCoords').textContent=enabled.checked&&target?'横向 '+Number((target.x/10).toFixed(2))+'% · 纵向 '+Number((target.y/10).toFixed(2))+'%':
        enabled.checked?'由 Astra 选择落点':'跟随绘光模式';
      subject.disabled=!enabled.checked;
    }
    function pin(x,y){
      enabled.checked=true;target={x:P.clamp(Math.round(x),0,1000),y:P.clamp(Math.round(y),0,1000)};refresh();
    }
    box.onclick=e=>{
      const b=paper.getBoundingClientRect();
      if(e.detail===0){pin(target?.x??500,target?.y??500);return;}
      pin(1000*(e.clientX-b.left)/b.width,1000*(e.clientY-b.top)/b.height);
    };
    box.onkeydown=e=>{
      const move={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
      if(!move)return;
      e.preventDefault();const step=e.shiftKey?10:1;
      pin((target?.x??500)+step*move[0],(target?.y??500)+step*move[1]);
    };
    $('aimClear').onclick=()=>{target=undefined;refresh();};
    enabled.onchange=refresh;
    refresh();
    const ok=await modalChoice('aimDialog');
    paper.width=paper.height=1;
    if(!ok||scene!==previous||applied||busy)return;
    const next=structuredClone(previous.scene),lamp=next.lights[l.source-1];
    if(enabled.checked)lamp.relight={mode:'create',...(subject.value.trim()?{subject:subject.value.trim()}:{}),...(target?{target}:{})};
    else delete lamp.relight;
    if(JSON.stringify(lamp.relight)===JSON.stringify(old))return;
    await task('正在更新受光点',async()=>{
      const updated=await call('scene',{scene:next}),refs=$('refs').checked;
      showScene(updated,'本地');$('refs').checked=refs&&!!updated.refs;
      notice('已更新本方案的灯位设置。'+(follow?'已暂停跟随 3D 打光。':'')+'重新生成后生效。');
    });
  }
  async function describeLamp(l){
    const cfg=lampSettings(l),size=l.dimensions?' · '+l.dimensions:'';
    const color=cfg.colorMode==='temperature'?cfg.colorTemperature+' K · '+l.color:l.color;
    const action=await dialog('光源 '+l.source+' · '+l.name,[
      (cfg.model||l.type)+size+' · '+color+' · '+l.intensity+'%',
      l.direction+' · 水平 '+cfg.horizontalAngle+'° · 垂直 '+cfg.verticalAngle+'° · 距离 '+cfg.distance,
      '##'+l.quality,l.description,l.setup||'',
      '本灯指定来光方向与光质。Astra 可按原图拆分受光面或与其他灯共同形成一处反射。共同图层会随任一关联灯一起显隐。'
    ],[],!img||busy||applied?[]:[['','关闭',''],['aim',cfg.relight?'调整造光位置':'在照片上指定造光','primary']]);
    if(action==='aim'&&scene?.lights.includes(l))await aimLamp(l,cfg);
  }
  function lampRow(l){
    const cfg=lampSettings(l),row=el('button','lamp'),badge=el('span','lampId',String(l.source));
    const c=l.color.slice(1).match(/../g).map(x=>parseInt(x,16));
    badge.style.background=l.color;badge.style.color=(c[0]*.21+c[1]*.72+c[2]*.07)>146?'#1e2d43':'white';
    const info=el('span'),value=el('span','lightValue');
    const equipment=(cfg.model||l.type)+(l.dimensions?' · '+l.dimensions:'');
    const aim=cfg.relight;
    row.classList.toggle('creating',!!aim);
    info.append(el('strong','',l.name+' · '+l.direction),el('small','',aim?'主动造光 · '+(aim.subject||aim.target&&('落点 '+aim.target.x/10+'% · '+aim.target.y/10+'%')||equipment):equipment+' · '+l.quality));
    value.append(el('strong','',l.intensity+'%'),el('small','',cfg.colorMode==='temperature'?cfg.colorTemperature+' K':l.color));
    row.title=equipment+' · '+l.quality+'。点开查看光照范围与灯位。';
    row.append(badge,info,value);row.onclick=()=>describeLamp(l);
    const line=el('div','lampLine'),eye=el('button','icon lampEye');
    eye.dataset.source=l.source;eye.hidden=true;
    eye.onclick=()=>{
      const related=plan.layers.filter(layer=>layer.source===l.source||layer.supports?.includes(l.source));
      if(!related.length||busy||hasDraft())return;
      mark();const turnOn=!related.some(layer=>layer.visible);
      for(const layer of related)layer.visible=turnOn;
      if(maskMode||mode==='before')setMode('after');
      list();draw();
      notice((turnOn?'已显示':'已隐藏')+'光源'+l.source+' 的 '+related.length+' 个图层。');
    };
    line.append(row,eye);return line;
  }
  function refreshLampEyes(){
    const stale=hasDraft();
    for(const eye of all('.lampEye')){
      const id=+eye.dataset.source,layers=plan.layers.filter(l=>l.source===id||l.supports?.includes(id));
      eye.hidden=stale||!layers.length;
      if(eye.hidden)continue;
      const on=layers.some(l=>l.visible),label=(on?'隐藏':'显示')+'光源'+id+' 的 '+layers.length+' 个图层';
      eye.disabled=!!busy;
      if(eye.title!==label){
        eye.title=label;eye.setAttribute('aria-label',label);eye.replaceChildren(icon(on?'eye':'off'));
        eye.setAttribute('aria-pressed',String(on));
      }
    }
  }
  function expandLights(open){
    $('lampPanel').hidden=!open;$('toggleLights').setAttribute('aria-expanded',String(open));
  }
  $('toggleLights').onclick=()=>expandLights($('lampPanel').hidden);
  function showScene(next,kind='方案',follow=false){
    const keepRefs=follow&&next?.style===scene?.style&&next?.refs===scene?.refs&&$('refs').checked;
    const open=!follow||!$('lampPanel').hidden;
    if(!follow){clearTimeout(linkTimer);$('followStage').checked=false;}
    scene=next;
    updateMode();
    $('sceneBox').classList.toggle('linked',!!scene);
    $('sceneTitle').textContent=scene?scene.lights.length+' 盏灯 · '+(scene.style==='无'?'3D 布光':scene.style):'添加 3D 布光';
    $('sceneKind').textContent=scene?kind:'JSON';
    $('scenePlus').hidden=!!scene;$('removeScene').hidden=$('toggleLights').hidden=!scene;
    $('followLine').hidden=!scene||kind!=='联动';
    $('lampList').replaceChildren(...(scene?.lights||[]).map(lampRow));
    const notes=[];
    if(scene){
      const off=scene.scene.lights.length-scene.lights.length;
      if(off)notes.push(off+' 盏灯亮度为零，已忽略');
      if(!scene.scene.lights.length)notes.push('场景中没有独立灯光');
      for(const [k,name] of Object.entries({skylight:'环境光',fog:'雾效',cloud:'云层',weather:'雨雪沙',dispersion:'色散',darken:'画面压暗',lossless:'无损模式'})){
        if(scene.scene[k]===true||scene.scene[k]?.enabled)notes.push(name);
      }
    }
    $('sceneEffects').textContent=notes.join(' · ');$('sceneEffects').hidden=!notes.length;
    expandLights(!!scene&&open);
    $('refBlock').hidden=!scene?.refs;$('refs').checked=!!keepRefs;
    $('refText').textContent=scene?.refs?'同时发送 '+scene.refs+' 张本机电影光感参考图':'';
  }
  $('removeScene').onclick=()=>{showScene(null);locks();};
  $('refs').onchange=locks;
  $('pickScene').onclick=async()=>{
    const texts=scene?['选择其他来源可以替换灯位。点任意一盏灯查看尺寸、光照特性与范围。',
      '电影光感 · '+scene.style+(scene.style!=='无'&&!scene.refs?'（仅使用文字分析）':''),
      ...(scene.environment||[])]:['从 3D 打光点「导出示意 JSON」，再选择下方「导入场景 JSON」，也可以直接把文件拖进绘光面板。'];
    const k=await dialog('添加 3D 布光',texts,[
      ['live','orbit','读取 LuminPlanet 当前场景','读取联动版的灯位、环境与电影光感，可勾选持续同步'],
      ['file','folder','导入场景 JSON','使用 3D 打光导出的文件，指令留空也能生成']
    ]);
    if(k==='live')loadScene();
    if(k==='file')pickFile('scene');
  };
  function loadScene(input,kind=input?'JSON':'联动'){
    return task('正在读取 3D 布光',async()=>{
      const newScene=await call('scene',input?{scene:input}:{});
      if(initialPractice&&$('message').value===sample.message)$('message').value='';
      if(initialPractice&&!undo.length&&!redo.length&&!applied){
        setPlan({summary:'',layers:[]});setMode('before');
      }
      showScene(newScene,kind);
      if($('request').hidden)document.querySelector('[aria-controls="request"]').click();
      $('sceneBox').scrollIntoView({block:'nearest'});
      notice('已读取 '+scene.lights.length+' 盏启用光源。可直接生成，或补充绘光要求。');
    });
  }
  // Follow only when explicitly enabled. A file import always detaches from the live service.
  function followLights(){
    clearTimeout(linkTimer);
    if(!scene||!$('followStage').checked||applied)return;
    if(linkJob)return linkJob;
    const target=scene;
    linkJob=call('scene',{since:target.revision}).then(next=>{
      if(target!==scene||!$('followStage').checked||next.unchanged||busy||document.querySelector('dialog[open]'))return;
      showScene(next,'联动',true);locks();
    }).catch(()=>{
      if(scene===target&&$('followStage').checked){
        $('followStage').checked=false;notice('灯位同步已暂停，当前灯位保留。请检查 3D 打光后重新读取。',true);
      }
    }).finally(()=>{
      linkJob=null;
      if($('followStage').checked&&!applied)linkTimer=setTimeout(tick,1400);
    });
    return linkJob;
  }
  function tick(){
    if(!$('followStage').checked)return;
    if(busy||document.hidden||document.querySelector('dialog[open]')){linkTimer=setTimeout(tick,1400);return;}
    followLights();
  }
  $('followStage').onchange=()=>{clearTimeout(linkTimer);if($('followStage').checked)tick();};
  window.addEventListener('focus',()=>{clearTimeout(linkTimer);tick();});
  let stageTab,stageOrigin;
  window.addEventListener('message',e=>{
    if(!stageTab||e.source!==stageTab||e.origin!==stageOrigin)return;
    if(e.data==='OysterLightLab/3DLight/ready')stageTab.postMessage('OysterLightLab/LightPaint/ready',stageOrigin);
    if(e.data?.type==='OysterLightLab/3DLight/scene'){
      if(busy||document.querySelector('dialog[open]'))return notice('面板正在使用，请稍后再从 3D 打光带回灯位。');
      loadScene(e.data.scene,'联动');
    }
  });
  $('openStage').onclick=async()=>{
    if(stageTab&&!stageTab.closed){stageTab.focus();return;}
    const tab=new URLSearchParams(location.search).has('panel')?null:window.open('about:blank','_blank');
    try{
      const {url}=await call('stage',{});
      if(tab){stageTab=tab;stageOrigin=new URL(url).origin;tab.location.replace(url+'/#lightpaint');}
      else await dialog('3D 打光',['请在浏览器打开 '+url+'，布光后回到此处，点「添加 3D 布光」读取场景。']);
    }catch(e){tab?.close();notice(e.message,true);}
  };
  $('openLocal').onclick=()=>{$('localPhoto').value='';$('localPhoto').click();};
  $('localPhoto').onchange=()=>openPhoto($('localPhoto').files[0]);
  async function importOriginal(bitmap,preview,name){
    const {width,height}=bitmap;
    if(width>30000||height>30000||width*height>120000000)throw Error('本机原图最多 1.2 亿像素，长边不超过 30000。');
    const png=await new Promise(resolve=>preview.toBlob(resolve,'image/png'));
    if(!png)throw Error('无法读取预览。');
    const header=new DataView(new ArrayBuffer(12));
    header.setUint32(0,width);header.setUint32(4,height);header.setUint32(8,png.size);
    const c=el('canvas'),rows=Math.min(height,Math.max(1,Math.floor(2500000/width)));
    c.width=width;c.height=rows;
    const ctx=c.getContext('2d',{alpha:false,willReadFrequently:true});
    if(!ctx)throw Error('无法读取原图像素，请在 Photoshop 中打开。');
    const chunks=[header.buffer,png];
    for(let y=0;y<height;y+=rows){
      const n=Math.min(rows,height-y);
      ctx.fillStyle='white';ctx.fillRect(0,0,width,n);
      ctx.drawImage(bitmap,0,y,width,n,0,0,width,n);
      chunks.push(new Blob([ctx.getImageData(0,0,width,n).data]));
    }
    c.width=c.height=1;
    const res=await fetch('/api/import-native',{method:'POST',
      headers:{'Content-Type':'application/octet-stream','X-Oyster-Paint':config.key,
        'X-Oyster-Name':encodeURIComponent(name.slice(0,120))},body:new Blob(chunks)});
    const result=await res.json();
    if(!res.ok)throw Error(result.error||'无法导入原图。');
    return result;
  }
  async function openPhoto(file){
    if(!file||!source||busy||document.querySelector('dialog[open]'))return;
    if(!/\.(jpe?g|png|webp)$/i.test(file.name)&&!/^image\/(jpeg|png|webp)$/i.test(file.type))return notice('请选择 JPEG、PNG 或 WebP 图片。');
    if((!initialPractice||undo.length)&&!applied&&current()&&
       !await ask('打开本机照片',['当前预览和图层将被替换。需要保留时，请先导出方案。'],'打开照片'))return;
    await task('正在本机读取照片',async()=>{
      let bitmap;
      try{bitmap=await createImageBitmap(file,{imageOrientation:'from-image'});}
      catch{throw Error('无法解码图片，请换用 JPEG、PNG 或 WebP。');}
      const c=el('canvas');
      let next;
      try{
        const scale=Math.min(1,1800/Math.max(bitmap.width,bitmap.height));
        c.width=Math.round(bitmap.width*scale);c.height=Math.round(bitmap.height*scale);
        if(Math.min(c.width,c.height)<32)throw Error('照片短边至少需要 32 像素。');
        const ctx=c.getContext('2d',{alpha:false});
        ctx.fillStyle='white';ctx.fillRect(0,0,c.width,c.height);
        ctx.imageSmoothingQuality='high';ctx.drawImage(bitmap,0,0,c.width,c.height);
        next=scale<1?await importOriginal(bitmap,c,file.name):
          await call('import',{name:file.name,image:c.toDataURL('image/png').split(',')[1]});
      }finally{bitmap.close();}
      await loadPhoto(next);
      notice('本机照片仅供预览。要写入图层，请在 Photoshop 中打开照片再点「读取 Photoshop」。');
    });
  }
  $('read').onclick=async()=>{
    if((!initialPractice||undo.length)&&!applied&&current()&&
      !await ask('重新读取 Photoshop',['读取当前活动文档将替换面板里的方案。需要留存时，可先在「方案」中导出。'],'继续读取'))return;
    await task('正在读取 Photoshop',async()=>{
      await loadPhoto(await call('capture',{}));
      notice(clip?'已读取 Photoshop 选区，默认只在选区内绘制。':scene?'已读取照片，可按当前 3D 布光生成预览。':'已读取合并预览。可描述光线或拖入 3D 打光 JSON。');
    });
  };
  $('generate').onclick=async()=>{
    if(config.engine==='missing')return connection();
    if($('followStage').checked){
      await followLights();
      if(!$('followStage').checked||busy||$('dialog').open)return;
    }
    if(undo.length&&!await ask('重新生成预览',['生成完成后将替换当前调整，Photoshop 文档保持不变。'],'继续生成'))return;
    if(apollo.request().enabled&&!img.apollo){
      await task('Apollo 正在本机解析照片',()=>apollo.ensure());
      if(!img.apollo)return;
    }
    cancelId=crypto.randomUUID();
    await task('Astra 正在分析光线',async()=>{
      const r=await call('generate',{token:source.token,id:cancelId,paintMode:chosenMode(),message:$('message').value.trim()||P.defaultRequest(chosenMode(),scene),scene:scene?.scene,
        useReferences:$('refs').checked,clip:selectedOnly(),apollo:apollo.request(),...review.request()});
      setPlan(P.bindAreas(P.validate(r.plan),img.apollo));setMode('compare');
      review.receive(r);
      if(scene&&scene.lights.length>3)expandLights(false);
      $('model').querySelector('i').className='verified';
      notice(r.warning||('已生成 '+plan.layers.length+' 个图层。'+(r.trial?.reading?.flags.length?'点「复盘与经验」查看需要复核的区域。':'点图层名可调色或编辑蒙版。')),!!r.warning);
    },true);
  };
  $('apply').onclick=async()=>{
    const count=plan.layers.filter(writable).length;
    const pending=hasDraft();
    const demo=source.token==='sample';
    const ok=await ask('写入 Photoshop',[
      demo?'将在 Photoshop 中新建「小牡蛎」练习文档，保留其他已打开的照片。':'目标文档 · '+source.document.name+'（'+source.document.width+' × '+source.document.height+'）',
      ...(pending?['指令或灯光设置已更改。当前预览尚未使用这些修改。要让新设置生效，请取消并生成绘光预览。']:[]),
      ...review.applyNotes(),
      count+' 个可见图层 · 原尺寸蒙版 · 整体强度 '+gain+'% · '+(selectedOnly()?'仅限当前选区':'整幅画布'),
      '写入独立的绘光组，每层都有可编辑蒙版。不会合并或保存原文件。完成后可以在 Photoshop 中按 Ctrl+Z 一次撤销。'
    ],pending?'仅写入当前预览':demo?'新建练习并写入':'确认写入');
    if(!ok)return;
    await task('正在创建蒙版和图层',async()=>{
      const r=await call('apply',{confirm:true,token:source.token,plan,clip:selectedOnly(),gain});
      applied=true;
      await dialog('已经写入 Photoshop',['「'+r.document.name+'」中已新增图层组「'+r.groupName+'」，含 '+r.layers.length+' 个可编辑图层。',
        '回到 Photoshop 双击图层缩略图调整颜色或曲线，点蒙版缩略图修改范围。继续绘光时，请重新读取当前文档。'],[],[['done','完成','primary']]);
    });
  };
  function download(obj){
    const a=el('a'),url=URL.createObjectURL(obj.blob);
    a.href=url;a.download=obj.name;document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),30000);
  }
  async function importJSON(f,action='auto'){
    if(!f)return;
    if(!source||busy||document.querySelector('dialog[open]'))return notice('请等待当前操作结束，再导入文件。');
    try{
      if(f.size>32000000)throw Error('请使用小于 32 MB 的方案文件。');
      if(!/\.json$/i.test(f.name)&&f.type!=='application/json')throw Error('请拖入 3D 打光场景或绘光方案的 JSON 文件。');
      const j=JSON.parse(await f.text());
      if(f.size>2000000&&(!j?.apollo?.archive||j?.format!=='OysterLightLab/LightPaint/1'))throw Error('普通方案请使用小于 2 MB 的 JSON 文件。');
      if(Array.isArray(j?.lights))return loadScene(j);
      if(action==='scene'){
        if(j?.format==='OysterLightLab/LightPaint/1'&&j.scene)return loadScene(j.scene);
        throw Error('请使用 3D 打光「导出示意 JSON」生成的场景文件。');
      }
      if(j?.format!=='OysterLightLab/LightPaint/1')throw Error('请使用 3D 打光场景或 AgPicasso 绘光方案。');
      const checked=P.validate(j.plan),savedMode=P.paintMode(j.paintMode);
      if(!Number.isFinite(j.gain)||j.gain<0||j.gain>100)throw Error('整体强度无效');
      if(applied)throw Error('请重新读取 Photoshop 后再载入。');
      if(!await ask('载入绘光方案',['将按照当前画布大小调整蒙版，替换面板里的图层。','方案画布 '+j.width+' × '+j.height+'，当前画布 '+source.document.width+' × '+source.document.height+'。请确认画面内容和构图一致。'],'载入方案'))return;
      return task('正在载入绘光方案',async()=>{
        const nextScene=j.scene?await call('scene',{scene:j.scene}):null;
        await apollo.restore(checked,j.apollo);
        showScene(nextScene);updateMode(savedMode);$('message').value=typeof j.message==='string'?j.message.slice(0,2200):'';
        if(clip)$('clip').checked=!!j.clip;
        setPlan(checked,0,j.gain);review.reset();if(j.pendingInput===true)plannedFor='';
        setMode('compare');locks();notice('绘光方案已载入。');
      });
    }catch(e){notice(e instanceof SyntaxError?'无效的 JSON 文件。':e.message,true);}
  }
  function pickFile(action){
    const input=$('inputFile');input.value='';
    input.onchange=()=>importJSON(input.files[0],action);
    input.click();
  }
  function dragging(e){
    if(!e.dataTransfer?.types.includes('Files')||$('lab').open)return;
    e.preventDefault();
    const blocked=!!busy||!source||!!document.querySelector('dialog[open]');
    e.dataTransfer.dropEffect=blocked?'none':'copy';
    $('dropHint').hidden=blocked;
  }
  document.addEventListener('dragenter',dragging);
  document.addEventListener('dragover',dragging);
  document.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('dropHint').hidden=true;});
  document.addEventListener('dragend',()=>$('dropHint').hidden=true);
  document.addEventListener('drop',e=>{
    $('dropHint').hidden=true;
    if(!e.dataTransfer?.types.includes('Files'))return;
    e.preventDefault();
    if(e.dataTransfer.files.length!==1)return notice('请一次拖入一个文件。');
    if(document.querySelector('dialog[open]'))return;
    if(/\.(jpe?g|png|webp)$/i.test(e.dataTransfer.files[0].name))return openPhoto(e.dataTransfer.files[0]);
    importJSON(e.dataTransfer.files[0]);
  });
  $('files').onclick=async()=>{
    const items=[['load','folder','载入绘光方案','在当前预览上恢复光层、颜色和蒙版。']];
    if(current())items.unshift(['save','save','导出绘光方案','保存指令、3D 布光参数和图层数据，不含照片。'],
      ['png','photo','下载效果图','保存当前绘光后的 PNG 预览。']);
    if(current()&&img.apollo&&!applied)items.push(['archive','mask','导出方案和分割快照','保留区域轮廓和原图蒙版，便于同一照片复现。含人物轮廓，请妥善保管。']);
    items.push(['sample','orbit','重新打开练习图','使用随项目附带的 Astra 七层示例。']);
    const k=await dialog('方案与预览',[],items);
    if(k==='load')pickFile('plan');
    if(k==='save'||k==='archive'){
      const out={format:'OysterLightLab/LightPaint/1',width:source.document.width,height:source.document.height,
        message:$('message').value,paintMode:chosenMode(),scene:scene?.scene,apollo:apollo.exportChanges(),plan,gain,clip:selectedOnly(),pendingInput:hasDraft()};
      if(k==='archive'){
        try{out.apollo.archive=await call('archive',{token:source.token,signature:img.apollo.signature});}
        catch(e){notice(e.message,true);return;}
      }
      download({name:k==='archive'?'OysterLightLab-Apollo.lightpaint.json':'OysterLightLab-LightPaint.json',blob:new Blob([JSON.stringify(out,null,2)],{type:'application/json'})});
    }
    if(k==='png'){
      const c=el('canvas');c.width=img.width;c.height=img.height;
      c.getContext('2d').putImageData(new ImageData(isProof()?proofPhoto.data:P.composite(img,plan.layers,masks,gain,selectedOnly()?clip:null),img.width,img.height),0,0);
      c.toBlob(blob=>download({name:'OysterLightLab-preview.png',blob}),'image/png');
    }
    if(k==='sample'&&await ask('打开练习图',['当前方案将被示例替换，Photoshop 保持不变。'],'继续')){
      if(source.token!=='sample')await call('clear',{token:source.token}).catch(()=>{});
      showScene(null);await loadPhoto(demoSource());locks();
    }
  };
  function help(){
    return dialog('使用语义绘光',[
      '##1　选择画面','点「读取 Photoshop」读取当前照片的可见合成图。也可以用「打开照片」或拖入单张图片做本机预览。已安装 Apollo 时会自动分割，点「区域标注」核对名称和材质，点马头筛选任务。练习图按需解析。',
      '##2　告诉 Astra 怎样打光','默认增强原光，保留现场主光。切到主动造光后，可以留空请 Astra 结合光影经验重新布光。也可用文字描述光线，或直接拖入 3D 打光的「导出示意 JSON」文件。收到灯位后可留空文字，点单盏灯可查看详细参数。按 Ctrl+Enter 生成预览。',
      '##3　检查蒙版','拖动分隔线比较。点图层名调颜色、混合模式和不透明度。按 B 加笔触，E 擦除，M 查看蒙版，H 移动画面。滚轮缩放，按住空格拖动，Ctrl+Z 撤销面板操作。',
      '##4　复盘与经验','打开「复盘与经验」，检查取样点和提示。用「下轮参考」指定人像或场景。在「下轮反馈」写需要调整的细节。保持模式、原图、灯位、标注和指令等条件一致，再次生成可对比相同位置。',
      '##5　写入新图层组','点「写入 Photoshop」，核实文档和图层数。若已在 Photoshop 修改文档，请重新读取。支持 RGB 8 位和 16 位文档。'
    ]);
  }
  async function connection(){
    const engine=config.engine==='codex'?'本机 Codex 登录':config.engine==='api'?'OpenAI API':'未找到可用连接';
    const k=await dialog('连接与隐私',['##GPT-6.3 Astra','调用方式 · '+engine+'。模型 ID 为 gpt-6.3-astra。'+(config.engine==='missing'?'请登录 Codex 或设置 OPENAI_API_KEY 后重启服务。':'实际可用性以生成结果为准。'),
      '##Photoshop MCP',config.mcp?.error||('本机 '+config.mcp?.name+' '+config.mcp?.version+' 已加载。点下方按钮检查 Photoshop。'),
      '##发送范围','生成预览时会发送合成图（长边最多 1800 像素）、绘光要求、布光、勾选的参考图和本轮反馈。启用 Apollo 时还会提供区域与材质摘要和手动修正，像素级标注图留在本机。开启经验后还会发送匹配的问题、改法、复测提示及启用的光感统计。经验验证备注、选区蒙版和 PSD 文件留在本机。模型调用可能消耗账号额度。',
      '预览由本机计算，色彩配置和蒙版缩放可能带来轻微差别。写入 Photoshop 后以实际图层为准。'
    ],[['check','check','测试 Photoshop 连接','必要时启动 Photoshop，只查看版本和文档数量。'],['help','help','查看操作说明','从读取原片到写入新图层组。']]);
    if(k==='check')task('正在连接 Photoshop',async()=>{
      const v=await call('status',{});notice('Photoshop '+v.version+' 已连接 · '+v.count+' 个文档');
    });
    if(k==='help')help();
  }
  $('help').onclick=help;$('model').onclick=$('settings').onclick=connection;
  document.addEventListener('keydown',e=>{
    if(document.querySelector('dialog[open]')||busy||drag||!source||e.isComposing)return;
    const k=e.key.toLowerCase(),ctrl=e.ctrlKey||e.metaKey;
    if(ctrl&&k==='enter'){e.preventDefault();$('generate').click();return;}
    if(e.target.matches('textarea,input,select'))return;
    if(ctrl&&['z','y'].includes(k)){e.preventDefault();$(k==='y'||e.shiftKey?'redo':'undo').click();return;}
    if(ctrl||e.altKey)return;
    if(k===' '&&!e.target.closest('button')){e.preventDefault();space=true;viewState();}
    if(k==='b'){$('brushKind').value='brush';setTool('paint');}
    if(k==='g'){if($('brushKind').value==='brush')$('brushKind').value='linear';setTool('paint');}
    if(k==='e')setTool('erase');
    if(k==='i')$('samplePick').click();
    if(k==='h')setTool('move');if(k==='m')$('mask').click();
    if(k==='escape'){setTool('move');setMode('after');}
  });
  function release(){space=false;viewState();}
  window.addEventListener('keyup',e=>{if(e.key===' ')release();});
  window.addEventListener('blur',release);
  window.addEventListener('pagehide',event=>{
    if(event.persisted||!source||source.token==='sample'||applied)return;
    fetch('/api/clear',{method:'POST',keepalive:true,
      headers:{'Content-Type':'application/json','X-Oyster-Paint':config.key},
      body:JSON.stringify({token:source.token})}).catch(()=>{});
  });
  function demoSource(){return {token:'sample',document:{name:'小牡蛎 · 练习图',width:1600,height:1240}};}
  async function init(){
    if(location.protocol==='file:'){
      $('loading').textContent='请双击 LightPaint 文件夹里的 Start.cmd 启动。';return;
    }
    try{
      [config,sample]=await Promise.all([call('init'),fetch('/assets/example.json').then(r=>r.json())]);
      apollo.setup(config.apollo);
      if(config.engine==='missing')$('model').querySelector('i').className='missing';
      await loadPhoto(demoSource());locks();
      document.querySelector('.titlebar').inert=false;$('workspace').inert=false;
      if(location.hash==='#scene')await loadScene();
    }catch(e){$('loading').textContent='启动失败，请检查本机服务。';notice(e.message,true);}
  }
  init();
})();
