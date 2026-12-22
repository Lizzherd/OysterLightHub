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
  const fromLights='按 3D 布光中的光源、环境及电影光感绘制，遵守照片的空间与遮挡，保留主体细节和原有材质。';
  const requestKey=()=>JSON.stringify([$('message').value.trim(),scene?.scene,$('refs').checked]);
  let plannedFor=null,initialPractice=false;
  const hasDraft=()=>!!current()&&plannedFor!==null&&plannedFor!==requestKey();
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
    const fromPS=!!source&&source.token!=='sample';
    const ink=plan.layers.some(writable),pending=hasDraft()&&!applied;
    $('pendingInput').hidden=!pending;
    $('apply').disabled=!!busy||applied||!gain||!current()||!ink;
    $('apply').title=applied?'继续绘光前，请重新读取照片。':!ink&&selectedOnly()?'可见光层与选区没有重叠。':pending?'新指令尚未应用，写入时只使用当前预览。':'';
    $('generate').disabled=!!busy||!source||(!scene&&!$('message').value.trim())||applied;
    $('undo').disabled=!!busy||!undo.length;$('redo').disabled=!!busy||!redo.length;
    $('mask').disabled=!current();$('readPlan').disabled=!plan.summary;
    $('reset').disabled=!!busy||!initial;
    $('read').lastElementChild.textContent=fromPS?'重新读取':'读取 Photoshop';
    $('read').disabled=!!busy;
    for(const id of ['files','addLayer','pickScene','removeScene','gain','clip','refs','prompts','message','clearPrompt'])$(id).disabled=!!busy;
    $('layerPanel').inert=!!busy;
    $('apply').lastChild.textContent=applied?'已写入 Photoshop':'写入 Photoshop';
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
    source={token:next.token,document:next.document,version:next.version};img=pixels;
    applied=false;$('clip').checked=!!clip;$('clip').parentElement.hidden=!clip;
    $('fileTitle').textContent=source.document.name;$('fileTitle').title=source.document.name;
    $('fileSize').textContent=source.document.width+' × '+source.document.height;
    before.width=after.width=img.width;before.height=after.height=img.height;
    before.getContext('2d').putImageData(img,0,0);
    if(!keepPrompt)$('message').value=demo?sample.message:'';
    setPlan(demo?sample.plan:{summary:'',layers:[]},demo?1:0);
    setMode(demo?'compare':'before');fit();
    $('loading').hidden=true;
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
    }else out=P.composite(img,plan.layers,masks,gain,selectedOnly()?clip:null);
    after.getContext('2d').putImageData(new ImageData(out,img.width,img.height),0,0);
    locks();viewState();
  }
  function viewState(){
    const compare=mode==='compare'&&!maskMode;
    before.hidden=maskMode||mode==='after';after.hidden=!maskMode&&mode==='before';
    after.style.clipPath=compare?'inset(0 0 0 '+split*100+'%)':'none';
    $('tagBefore').hidden=!compare||split<.13;$('tagAfter').hidden=!maskMode&&(!compare||split>.83);
    $('tagAfter').textContent=maskMode?(current()?.name||'')+' · 蒙版':'绘光后';
    $('divider').hidden=!compare;$('divider').style.left=split*100+'%';
    $('divider').setAttribute('aria-valuenow',Math.round(split*100));
    pressed($('mask'),maskMode);
    for(const b of all('[data-mode]'))pressed(b,b.dataset.mode===mode&&!maskMode);
    for(const b of all('[data-tool]'))pressed(b,b.dataset.tool===tool);
    view.dataset.cursor=tool==='move'||space?'move':'brush';
    document.querySelector('.brushTools').hidden=tool==='move';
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
  const locationOnPhoto=e=>{const r=photo.getBoundingClientRect();return {x:Math.round((e.clientX-r.left)*1000/r.width),y:Math.round((e.clientY-r.top)*1000/r.height)};};
  function shiftSplit(e){split=P.clamp(locationOnPhoto(e).x/1000,.015,.985);viewState();}
  $('divider').onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
    e.preventDefault();split=P.clamp(split+(e.key==='ArrowLeft'?-.02:.02),.015,.985);viewState();
  };
  function cursor(e){
    if(tool==='move'||space||busy){$('cursor').hidden=true;return;}
    const c=$('cursor'),r=view.getBoundingClientRect();
    const px=Math.min(photo.clientWidth,photo.clientHeight)*$('radius').value/500;
    c.hidden=false;Object.assign(c.style,{width:px+'px',height:px+'px',left:e.clientX-r.left+'px',top:e.clientY-r.top+'px'});
  }
  let frame;
  function paintFrame(){
    if(!current())return;
    masks[at]=P.mask(current(),img);draw();frame=null;
  }
  view.onpointerdown=e=>{
    if(!img||e.button>1||busy||drag)return;
    if(e.target.closest('#divider'))drag={type:'split'};
    else if(space||tool==='move'||e.button===1)drag={type:'pan',dx:panX-e.clientX,dy:panY-e.clientY};
    else if(current()&&e.target.closest('#photo')){
      if(current().regions.length>=P.limits.perLayer){notice('本层笔画较多，请新建图层。');return;}
      const maxPoints=canPaint();if(!maxPoints)return;
      mark();
      const line={op:tool,shape:'stroke',radius:+$('radius').value,feather:+$('radius').value*.69,flow:+$('flow').value,points:[locationOnPhoto(e)]};
      current().regions.push(line);drag={type:'draw',line,maxPoints};frame=requestAnimationFrame(paintFrame);
    }else return;
    view.setPointerCapture(e.pointerId);drag.id=e.pointerId;
  };
  view.onpointermove=e=>{
    cursor(e);if(!drag||drag.id!==e.pointerId)return;
    if(drag.type==='split')shiftSplit(e);
    else if(drag.type==='pan'){panX=e.clientX+drag.dx;panY=e.clientY+drag.dy;layout();}
    else{
      const p=locationOnPhoto(e),pts=drag.line.points,prev=pts.at(-1);
      p.x=P.clamp(p.x,-1000,2000);p.y=P.clamp(p.y,-1000,2000);
      if(Math.hypot(p.x-prev.x,p.y-prev.y)<Math.max(2,drag.line.radius*.09))return;
      if(drag.maxPoints===1)return;
      if(pts.length>=drag.maxPoints)drag.line.points=pts.filter((_,i)=>i%2===0);
      drag.line.points.push(p);
      if(!frame)frame=requestAnimationFrame(paintFrame);
    }
  };
  view.onpointerleave=()=>$('cursor').hidden=true;
  view.onlostpointercapture=e=>{
    if(!drag||e.pointerId!==drag.id)return;
    if(drag.type==='draw'){cancelAnimationFrame(frame);paintFrame();list();}
    drag=null;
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
      d.append(el('strong','',l.name),el('small','',P.blends[l.blend]+(l.source?' · 光源'+l.source:'')));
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
    if(f.hidden)return;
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
  function showScene(next){
    scene=next;
    $('message').placeholder=scene?'留空将按 3D 布光绘制，也可以补充要保护的部位或光感…':placeholder;
    $('sceneTitle').textContent=scene?scene.lights.length+' 盏灯 · '+(scene.style==='无'?'3D 布光':scene.style):'添加 3D 布光';
    $('scenePlus').hidden=!!scene;$('removeScene').hidden=!scene;
    $('refBlock').hidden=!scene?.refs;$('refs').checked=false;
    $('refText').textContent=scene?.refs?'同时发送 '+scene.refs+' 张本机电影光感参考图':'';
  }
  $('removeScene').onclick=()=>{showScene(null);locks();};
  $('refs').onchange=locks;
  $('pickScene').onclick=async()=>{
    const texts=scene?[...scene.lights.map(l=>l.name+' · '+l.direction+' · '+l.quality+' · '+l.intensity+'%'),
      '电影光感 · '+scene.style+(scene.style!=='无'&&!scene.refs?'（仅使用文字分析）':'')]:['可和文字指令一起发送给 Astra。读取的是当下的灯位快照，调整后请重新读取。'];
    const k=await dialog('添加 3D 布光',texts,[
      ['live','orbit','读取 3DLight 当前场景','使用本机联动版的光源、环境与电影光感'],
      ['file','folder','导入场景 JSON','支持蓝色「导出示意 JSON」按钮保存的文件']
    ]);
    if(k==='live')loadScene();
    if(k==='file')pickFile('scene');
  };
  function loadScene(input){
    return task('正在读取 3D 布光',async()=>{
      showScene(await call('scene',input?{scene:input}:{}));
      notice('已添加 '+scene.lights.length+' 盏启用的光源，生成预览时生效。');
    });
  }
  let stageTab,stageOrigin;
  window.addEventListener('message',e=>{
    if(!stageTab||e.source!==stageTab||e.origin!==stageOrigin)return;
    if(e.data==='OysterLightLab/3DLight/ready')stageTab.postMessage('OysterLightLab/LightPaint/ready',stageOrigin);
    if(e.data?.type==='OysterLightLab/3DLight/scene'){
      if(busy||$('dialog').open)return notice('面板正在使用，请稍后再从 3D 打光带回灯位。');
      loadScene(e.data.scene);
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
  $('read').onclick=async()=>{
    if((!initialPractice||undo.length)&&!applied&&current()&&
      !await ask('重新读取 Photoshop',['读取当前活动文档将替换面板里的方案。需要留存时，可先在「方案」中导出。'],'继续读取'))return;
    await task('正在读取 Photoshop',async()=>{
      await loadPhoto(await call('capture',{}));
      notice(clip?'已读取 Photoshop 选区，默认只在选区内绘制。':'已读取合并预览。请描述希望添加的光线。');
    });
  };
  $('generate').onclick=async()=>{
    if(config.engine==='missing')return connection();
    if(undo.length&&!await ask('重新生成预览',['生成完成后将替换当前调整，Photoshop 文档保持不变。'],'继续生成'))return;
    cancelId=crypto.randomUUID();
    await task('Astra 正在分析光线',async()=>{
      const r=await call('generate',{token:source.token,id:cancelId,message:$('message').value.trim()||fromLights,scene:scene?.scene,
        useReferences:$('refs').checked,clip:selectedOnly()});
      setPlan(P.validate(r.plan));setMode('compare');
      $('model').querySelector('i').className='verified';
      notice('已生成 '+plan.layers.length+' 个图层。点图层名可调色或编辑蒙版。');
    },true);
  };
  $('apply').onclick=async()=>{
    const count=plan.layers.filter(writable).length;
    const pending=hasDraft();
    const demo=source.token==='sample';
    const ok=await ask('写入 Photoshop',[
      demo?'将在 Photoshop 中新建「小牡蛎」练习文档，保留其他已打开的照片。':'目标文档 · '+source.document.name+'（'+source.document.width+' × '+source.document.height+'）',
      ...(pending?['指令或灯光设置已更改。当前预览尚未使用这些修改。要让新设置生效，请取消并生成绘光预览。']:[]),
      count+' 个可见填充层 · 整体强度 '+gain+'% · '+(selectedOnly()?'仅限当前选区':'整幅画布'),
      '写入独立的绘光组，每层都有可编辑蒙版。不会合并或保存原文件。完成后可以在 Photoshop 中按 Ctrl+Z 一次撤销。'
    ],pending?'仅写入当前预览':demo?'新建练习并写入':'确认写入');
    if(!ok)return;
    await task('正在创建蒙版和图层',async()=>{
      const r=await call('apply',{confirm:true,token:source.token,plan,clip:selectedOnly(),gain});
      applied=true;
      await dialog('已经写入 Photoshop',['「'+r.document.name+'」中已新增图层组「'+r.groupName+'」，含 '+r.layers.length+' 个可编辑图层。',
        '回到 Photoshop 双击颜色缩略图可以调色，点蒙版缩略图可以修改范围。继续绘光时，请重新读取当前文档。'],[],[['done','完成','primary']]);
    });
  };
  function download(obj){
    const a=el('a'),url=URL.createObjectURL(obj.blob);
    a.href=url;a.download=obj.name;document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),30000);
  }
  function pickFile(action){
    const input=$('inputFile');input.value='';
    input.onchange=async()=>{
      const f=input.files[0];if(!f)return;
      try{
        if(f.size>2000000)throw Error('请使用小于 2 MB 的 JSON 文件。');
        const j=JSON.parse(await f.text());
        if(action==='scene')return loadScene(j);
        if(j.format!=='OysterLightLab/LightPaint/1')throw Error('请载入绘光方案。3D 场景文件请从「添加 3D 布光」导入。');
        const checked=P.validate(j.plan);
        if(!Number.isFinite(j.gain)||j.gain<0||j.gain>100)throw Error('整体强度无效');
        if(!await ask('载入绘光方案',['将按照当前画布大小调整蒙版，替换面板里的图层。','方案画布 '+j.width+' × '+j.height+'，当前画布 '+source.document.width+' × '+source.document.height+'。请确认画面内容和构图一致。'],'载入方案'))return;
        if(applied)throw Error('请重新读取 Photoshop 后再载入。');
        const nextScene=j.scene?await call('scene',{scene:j.scene}):null;
        showScene(nextScene);$('message').value=typeof j.message==='string'?j.message.slice(0,2200):'';
        if(clip)$('clip').checked=!!j.clip;
        setPlan(checked,0,j.gain);if(j.pendingInput===true)plannedFor='';
        setMode('compare');locks();notice('绘光方案已载入。');
      }catch(e){notice(e instanceof SyntaxError?'无效的 JSON 文件。':e.message,true);}
    };input.click();
  }
  $('files').onclick=async()=>{
    const items=[['load','folder','载入绘光方案','在当前预览上恢复光层、颜色和蒙版。']];
    if(current())items.unshift(['save','save','导出绘光方案','保存指令、3D 布光参数和图层数据，不含照片。'],
      ['png','photo','下载效果图','保存当前绘光后的 PNG 预览。']);
    items.push(['sample','orbit','重新打开练习图','使用随项目附带的 Astra 七层示例。']);
    const k=await dialog('方案与预览',[],items);
    if(k==='load')pickFile('plan');
    if(k==='save'){
      const out={format:'OysterLightLab/LightPaint/1',width:source.document.width,height:source.document.height,
        message:$('message').value,scene:scene?.scene,plan,gain,clip:selectedOnly(),pendingInput:hasDraft()};
      download({name:'OysterLightLab-LightPaint.json',blob:new Blob([JSON.stringify(out,null,2)],{type:'application/json'})});
    }
    if(k==='png'){
      const c=el('canvas');c.width=img.width;c.height=img.height;
      c.getContext('2d').putImageData(new ImageData(P.composite(img,plan.layers,masks,gain,selectedOnly()?clip:null),img.width,img.height),0,0);
      c.toBlob(blob=>download({name:'OysterLightLab-preview.png',blob}),'image/png');
    }
    if(k==='sample'&&await ask('打开练习图',['当前方案将被示例替换，Photoshop 保持不变。'],'继续')){
      if(source.token!=='sample')await call('clear',{token:source.token}).catch(()=>{});
      showScene(null);await loadPhoto(demoSource());locks();
    }
  };
  function help(){
    return dialog('使用语义绘光',[
      '##1　选择画面','点「读取 Photoshop」读取当前照片的可见合成图。内置练习图可以直接试用，写入时会单独新建练习文档。',
      '##2　告诉 Astra 怎样打光','描述方向、颜色、软硬、范围和要保护的部位。需要精确灯位时，再点「添加 3D 布光」。按 Ctrl+Enter 生成预览。',
      '##3　检查蒙版','拖动分隔线比较。点图层名调颜色、混合模式和不透明度。按 B 加笔触，E 擦除，M 查看蒙版，H 移动画面。滚轮缩放，按住空格拖动，Ctrl+Z 撤销面板操作。',
      '##4　写入新图层组','点「写入 Photoshop」，核实文档和图层数。若已在 Photoshop 修改文档，请重新读取。支持 RGB 8 位和 16 位文档。'
    ]);
  }
  async function connection(){
    const engine=config.engine==='codex'?'本机 Codex 登录':config.engine==='api'?'OpenAI API':'未找到可用连接';
    const k=await dialog('连接与隐私',['##GPT-6.3 Astra','调用方式 · '+engine+'。模型 ID 为 gpt-6.3-astra。'+(config.engine==='missing'?'请登录 Codex 或设置 OPENAI_API_KEY 后重启服务。':'实际可用性以生成结果为准。'),
      '##Photoshop MCP',config.mcp?.error||('本机 '+config.mcp?.name+' '+config.mcp?.version+' 已加载。点下方按钮检查 Photoshop。'),
      '##发送范围','只有生成预览时才会把合成图（长边最多 1800 像素）、绘光要求、选中的布光参数和勾选的参考图发送给模型服务。模型调用可能消耗账号额度。不会发送 PSD 文件。',
      '预览由本机计算，色彩配置和蒙版缩放可能带来轻微差别。写入 Photoshop 后以实际图层为准。'
    ],[['check','check','测试 Photoshop 连接','必要时启动 Photoshop，只查看版本和文档数量。'],['help','help','查看操作说明','从读取原片到写入新图层组。']]);
    if(k==='check')task('正在连接 Photoshop',async()=>{
      const v=await call('status',{});notice('Photoshop '+v.version+' 已连接 · '+v.count+' 个文档');
    });
    if(k==='help')help();
  }
  $('help').onclick=help;$('model').onclick=$('settings').onclick=connection;
  document.addEventListener('keydown',e=>{
    if($('dialog').open||busy||drag||!source||e.isComposing)return;
    const k=e.key.toLowerCase(),ctrl=e.ctrlKey||e.metaKey;
    if(ctrl&&k==='enter'){e.preventDefault();$('generate').click();return;}
    if(e.target.matches('textarea,input,select'))return;
    if(ctrl&&['z','y'].includes(k)){e.preventDefault();$(k==='y'||e.shiftKey?'redo':'undo').click();return;}
    if(ctrl||e.altKey)return;
    if(k===' '&&!e.target.closest('button')){e.preventDefault();space=true;viewState();}
    if(k==='b')setTool('paint');if(k==='e')setTool('erase');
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
      if(config.engine==='missing')$('model').querySelector('i').className='missing';
      await loadPhoto(demoSource());locks();
      document.querySelector('.titlebar').inert=false;$('workspace').inert=false;
      if(location.hash==='#scene')await loadScene();
    }catch(e){$('loading').textContent='启动失败，请检查本机服务。';notice(e.message,true);}
  }
  init();
})();
