(function(){
  'use strict';
  const M=window.OysterLight,O=window.OysterOptics,D=window.OysterDescribe;
  const $=id=>document.getElementById(id);
  const stack=[],redo=[],storeKey='oyster-light-3d-configs-1';
  let scene=M.scene(),library=[],timer,gesture=false,recorded=false,tab='prompt',stage;
  let push=()=>{};
  const exporting=$('export');
  function notify(msg) {
    clearTimeout(timer);
    $('status').textContent=msg;
    timer=setTimeout(()=>$('status').textContent='',2600);
  }
  function safely(fn) {
    return (...args)=>{
      try {return fn(...args);}
      catch(e){notify(e.message);render();}
    };
  }
  function perform(cmd) {
    const next=M.dispatch(scene,cmd);
    apply(next);
    if(cmd.op==='reset'){stage?.resetView();$('configSelect').value='';updateLibraryButtons();}
    return M.clone(scene);
  }
  const action=safely(perform);
  const sync=window.OysterControls.create(action);
  const gear=window.OysterGear.create(action);
  const drawers=window.OysterDrawers.create(action);
  try {
    stage=window.OysterStage.create($('stage'),action);
  } catch(e) {
    console.error(e);
    $('stageError').hidden=false;
    $('stageError').textContent='三维预览需要 WebGL。请在启用图形加速的 Edge 或 Chrome 中打开。仍可调整参数和导出描述。';
    $('saveImage').disabled=true;
  }
  function render(){
    sync(scene);gear(scene);drawers(scene);stage?.set(scene);
    document.querySelectorAll('input[type=range]').forEach(el=>{
      const fraction=(Number(el.value)-Number(el.min))/(Number(el.max)-Number(el.min));
      el.style.setProperty('--progress',fraction*100+'%');
    });
    $('undo').disabled=!stack.length; $('redo').disabled=!redo.length;
    if(exporting.open)fillDialog();
    window.dispatchEvent(new CustomEvent('oyster:change',{detail:M.clone(scene)}));
  }
  function apply(next,{history=true,local=true}={}) {
    if(JSON.stringify(next)===JSON.stringify(scene))return;
    if(history&&(!gesture||!recorded)) {
      stack.push(scene);if(stack.length>80)stack.shift();
      redo.length=0;recorded=true;
    }
    scene=next;render();
    if(local)push(scene);
  }
  document.addEventListener('pointerdown',e=>{
    gesture=e.target.matches('input[type=range],#viewport');
    recorded=false;
  },true);
  for(const type of ['pointerup','pointercancel','blur'])window.addEventListener(type,()=>{gesture=recorded=false;});
  function go(from,to) {
    if(!from.length)return;
    to.push(scene); apply(from.pop(),{history:false});
  }
  $('undo').onclick=()=>go(stack,redo);
  $('redo').onclick=()=>go(redo,stack);
  window.addEventListener('keydown',e=>{
    if(e.target.matches('input[type=number],input[type=text],input[type=search],textarea')||document.querySelector('dialog[open]'))return;
    if((e.ctrlKey||e.metaKey) && ['y','z'].includes(e.key.toLowerCase())) {
      e.preventDefault();(e.key.toLowerCase()==='y'||e.shiftKey?$('redo'):$('undo')).click();
    }
  });
  const layout=$('workspace');
  function showWorkspace(show) {
    layout.hidden=!show;
    $('paused').hidden=show;
    $('fold').setAttribute('aria-expanded',String(show));
    $('fold').title=show?'收起面板':'展开面板';
    $('fold').setAttribute('aria-label',$('fold').title);
  }
  $('fold').onclick=()=>showWorkspace(layout.hidden);
  $('close').onclick=()=>showWorkspace(false);
  $('resume').onclick=()=>showWorkspace(true);
  const split=$('split');
  function resize(width) {
    const px=M.clamp(width,220,Math.min(460,innerWidth*.5));
    document.documentElement.style.setProperty('--side',px+'px');
  }
  split.onpointerdown=e=>{if(e.button===0)split.setPointerCapture(e.pointerId);};
  split.onpointermove=e=>{if(split.hasPointerCapture(e.pointerId))resize(innerWidth-e.clientX);};
  split.ondblclick=()=>document.documentElement.style.removeProperty('--side');
  split.onkeydown=e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft')resize(document.querySelector('aside').offsetWidth+(e.key==='ArrowLeft'?12:-12));};

  // Library storage is scoped to this page's origin. The bundled presets are immutable.
  const selector=$('configSelect'), configName=$('configName');
  try {
    const raw=JSON.parse(localStorage.getItem(storeKey)||'[]');
    library=raw.map(row=>({id:row.id,name:row.name,scene:O.importScene(row.scene)}));
  }catch{notify('无法读取本地配置，仍可使用 JSON 保存场景');}
  function selectedUser(){return library.find(c=>c.id===selector.value);}
  function updateLibraryButtons(){
    $('configSummary').textContent=selector.value?selector.selectedOptions[0]?.textContent:$('configCount').textContent+' 套';
    $('deleteConfig').disabled=$('updateConfig').disabled=!selectedUser();
    if(!selector.value)configName.value='';
  }
  function list(id=''){
    selector.replaceChildren(new Option('请选择配置',''));
    for(const [name,items] of [['内置',M.catalogue.presets],['我的配置',library]]){
      if(!items.length)continue;
      const group=document.createElement('optgroup');group.label=name;
      for(const c of items)group.append(new Option(c.name,c.id));
      selector.append(group);
    }
    $('configCount').textContent=library.length+M.catalogue.presets.length;
    selector.value=id;updateLibraryButtons();
  }
  selector.onchange=safely(()=>{
    updateLibraryButtons();
    const user=selectedUser();
    if(!selector.value)return;
    if(user) apply(M.scene(user.scene));
    else perform({op:'preset',id:selector.value});
    configName.value=selector.selectedOptions[0].textContent;
  });
  function save(next,id) {
    localStorage.setItem(storeKey,JSON.stringify(next));
    library=next;list(id);
  }
  function storeConfig(update){
    const name=configName.value.trim();
    if(!name){configName.focus();return notify('请先输入配置名称');}
    const id=update?selectedUser()?.id:('user_'+Date.now());
    if(!id)return;
    if(library.some(c=>c.name===name&&c.id!==id))return notify('已存在同名配置，请修改名称或选择更新');
    const item={id,name,scene:M.clone(scene)};
    save(update?library.map(c=>c.id===id?item:c):[...library,item],id);
    notify(update?'已更新配置':'配置已保存在本机');
  }
  $('addConfig').onclick=safely(()=>storeConfig(false));
  $('updateConfig').onclick=safely(()=>storeConfig(true));
  $('deleteConfig').onclick=safely(()=>{
    const c=selectedUser();
    if(c&&confirm('删除配置「'+c.name+'」？当前画面会保留。'))save(library.filter(x=>x!==c),'');
  });
  list();

  function download(url,name) {
    const a=document.createElement('a');
    a.href=url;a.download=name;document.body.append(a);a.click();a.remove();
  }
  const sceneJson=()=>JSON.stringify(O.exportScene(scene),null,2)+'\n';
  function saveText(content,format) {
    const json=format==='json';
    const blob=new Blob([content],{type:json?'application/json;charset=utf-8':'text/plain;charset=utf-8'});
    const url=URL.createObjectURL(blob);
    download(url,json?'OysterLightLab-3DLight.json':'OysterLightLab-'+format+'.txt');
    setTimeout(()=>URL.revokeObjectURL(url),5000);
  }
  function fillDialog() {
    for(const b of exporting.querySelectorAll('[data-tab]')) b.setAttribute('aria-pressed',b.dataset.tab===tab);
    const {chat,prompt}=D.describe(scene);
    const live=location.protocol==='http:';
    const info={
      chat:['AI 会话描述','仅包含当前灯与全局效果。复制后粘贴到 AI 会话。',chat],
      prompt:['完整灯光提示词','包括全部光源、环境、渲染和输出要求。文本仅在本机生成。',prompt],
      json:['Agent 场景 JSON','含完整灯位、设备参数、判断依据和绘光建议。保存后可重新导入。',sceneJson()],
      api:['程序接口',live?'当前页面与本机接口同步。':'当前为独立页面。运行 Start.cmd 可启用本机 HTTP 接口。',
        'window.Oyster3D.getScene()\nwindow.Oyster3D.command({ op: "preset", id: "preset_multi_classic_three_point" })\nwindow.Oyster3D.exportScene()\n\n'+
        (live?location.origin:'http://127.0.0.1:18463')+'\nGET  /api/scene\nPUT  /api/scene\nPOST /api/command\nGET  /api/describe\nGET  /api/export\nGET  /api/catalog\n\n详见项目内 README.md。']
    }[tab];
    $('dialogTitle').textContent=info[0];$('explain').textContent=info[1];$('result').value=info[2];
    $('dialogStatus').textContent='';
  }
  function openDialog(key){
    tab=key;fillDialog();
    if(!exporting.open)exporting.showModal();
  }
  $('connection').onclick=()=>openDialog('api');
  $('importPrompt').onclick=()=>openDialog('prompt');
  $('exportJson').onclick=safely(()=>{
    saveText(sceneJson(),'json');
    notify('已请求下载场景 JSON · '+scene.lights.length+' 盏灯');
  });
  exporting.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>openDialog(b.dataset.tab));
  $('dismiss').onclick=()=>exporting.close();
  $('download').onclick=()=>saveText($('result').value,tab);
  $('copy').onclick=async()=>{
    try {
      await navigator.clipboard.writeText($('result').value);
      $('dialogStatus').textContent='已复制到剪贴板';
    }catch{
      $('result').select();
      $('dialogStatus').textContent=document.execCommand('copy')?'已复制到剪贴板':'请按 Ctrl+C 复制选中的内容';
    }
  };
  $('saveImage').onclick=()=>download(stage.png(),'OysterLight-preview.png');
  $('readFile').onclick=()=>$('chooseFile').click();
  $('chooseFile').onchange=async e=>{
    const file=e.target.files[0];e.target.value='';
    if(!file)return;
    try{
      if(file.size>2e6)throw Error('JSON 文件过大');
      apply(O.importScene(JSON.parse(await file.text())));
      exporting.close();list();notify('已载入场景');
    }catch(error){$('dialogStatus').textContent='无法载入 · '+error.message;}
  };
  window.Oyster3D=Object.freeze({
    getScene:()=>M.clone(scene), setScene:value=>perform({op:'replace',scene:O.importScene(value)}),
    command:perform,describe:()=>D.describe(scene),exportScene:()=>O.exportScene(scene),
    catalog:()=>M.clone({...M.catalogue,...M.equipment,cinema:M.cinema.summary()}),
    inspect:(enabled=true)=>stage?.inspect(enabled),preview:()=>stage?.png(),handles:()=>stage?.controls()||[],resetView:()=>stage?.resetView()
  });
  render();
  if(location.protocol==='http:') {
    // Only the LightPaint tab that opened this window can receive a user-triggered handoff.
    const paintOrigin=location.hash==='#lightpaint'&&window.opener;
    if(paintOrigin){
      const handoff=e=>{
        if(e.source!==paintOrigin||!/^http:\/\/(127\.0\.0\.1|localhost):\d+$/.test(e.origin)||
          e.data!=='OysterLightLab/LightPaint/ready')return;
        window.removeEventListener('message',handoff);
        const peer=e.origin,button=$('toPaint');
        button.hidden=false;
        button.onclick=()=>{
          if(paintOrigin.closed)return notify('绘光面板已关闭，请先打开 LightPaint。');
          paintOrigin.postMessage({type:'OysterLightLab/3DLight/scene',scene:M.clone(scene)},peer);
          notify('已发送当前灯位，请回到绘光面板检查。');
          paintOrigin.focus();
        };
      };
      window.addEventListener('message',handoff);
      paintOrigin.postMessage('OysterLightLab/3DLight/ready','*');
      window.opener=null;
    }
    const link=$('connection');
    const id=crypto.randomUUID(), stream=new EventSource('/api/events');
    let revision=-1,pending=null,sending=false;
    function status(ok){
      link.dataset.link=ok?'live':'offline';link.querySelector('b').textContent=ok?'已连接':'重连中';
    }
    function receive(data) {
      status(true);
      if(data.revision<=revision)return;
      revision=data.revision;
      if(data.client===id)return;
      pending=null;
      apply(M.scene(data.scene),{history:revision>0,local:false});
    }
    stream.onmessage=e=>receive(JSON.parse(e.data));
    stream.onerror=()=>status(false);
    async function flush() {
      if(sending||!pending||revision<0)return;
      const value=pending; pending=null;sending=true;
      try{
        const res=await fetch('/api/scene',{method:'PUT',headers:{'Content-Type':'application/json',
          'X-Oyster-Client':id,'If-Match':String(revision)},body:JSON.stringify(value)});
        if(!res.ok && res.status!==409)throw Error('接口错误');
        const data=await res.json();
        if(res.status===409){pending=null;apply(M.scene(data.scene),{local:false});notify('场景已在另一端更新，已同步最新版本');}
        receive(data);
      }catch{status(false);}
      finally{sending=false;if(pending)schedule();}
    }
    // A hidden 3D tab can stop receiving animation frames when switching back to LightPaint.
    function schedule(){if(document.hidden)queueMicrotask(flush);else requestAnimationFrame(flush);}
    document.addEventListener('visibilitychange',()=>{if(document.hidden&&pending)flush();});
    push=next=>{pending=next;schedule();};
  }
})();
