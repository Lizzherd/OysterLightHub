(function(root) {
  'use strict';
  const M=root.OysterLight, C=M.catalogue, $=id=>document.getElementById(id);
  const text=(id,v)=>{ $(id).textContent=v; };
  const symbols={
    undo:'M9 4 3 10l6 6M3 10h12a5.5 5.5 0 0 1 0 11h-5',
    redo:'m15 4 6 6-6 6M21 10H9a5.5 5.5 0 0 0 0 11h5',
    reset:'M4 10a8.5 8.5 0 1 1 1 7M4 4v6h6',
    plus:'M12 5v14M5 12h14',minus:'M5 12h14',close:'M5 5 19 19M19 5 5 19',
    edit:'M4 16 16 4q1.3-1.3 2.6 0L20 5.4q1.3 1.3 0 2.6L8 20l-5 1ZM14 6l4 4',
    folder:'M3 5h6l2 2h10v12H3zM3 10h18',
    search:'M17 17l4 4M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0',
    magnify:'M17 17l5 5M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0M7 10.5h7m-3.5-3.5v7',
    help:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9a3 3 0 1 1 5 2.3c-1.3 1-2 1.1-2 2.9M12 17.5v.1',
    download:'M12 3v12m-5-5 5 5 5-5M4 15v4q0 2 2 2h12q2 0 2-2v-4',
    spark:'M11 4q1 8 9 9-8 1-9 9-1-8-9-9 8-1 9-9ZM19 1v6M16 4h6',
    tune:'M3 6h4m4 0h10M3 12h10m4 0h4M3 18h3m4 0h11M11 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0M17 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0M10 18a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
    layers:'M2 7 12 2 22 7 12 12ZM2 12l10 5 10-5M2 17l10 5 10-5',
    darken:'M12 2a10 10 0 1 0 0 20 10 10 0 1 0 0-20M12 2v20M16 6v12m3-9v6',
    cinematic:'M3 8h18v11H3zM3 8 2 4 20 1l1 4-18 3ZM7 4l3 3M13 3l3 3',
    lossless:'M12 2l8 3v6q0 7-8 11Q4 18 4 11V5ZM8 12l3 3 5-6',
    dispersion:'M2 20 12 3 22 20ZM2 14l8-2 10 1M10 12l11 4',
    weather:'M6 14A4 4 0 0 1 6 6a6 6 0 0 1 11 1 4 4 0 0 1 1 8M8 17l-2 4M13 16l-2 5M17 18l-1 3',
    ring:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0',
    lamp:'M8 17C8 14 5 13 5 9a7 7 0 1 1 14 0c0 4-3 5-3 8ZM9 20h6M11 23h2',
    flare:'M12 3C11 8 4 9 4 15a8 8 0 1 0 16 0C20 11 15 10 12 3ZM13 13c-1 2-4 3-4 6',
    spot:'M8 4h8v5H8zM9 12l-5 9M15 12l5 9M12 13v6',
    softbox:'M6 3h12l4 4v10l-4 4H6l-4-4V7ZM12 7v10M7 12h10',
    none:'M4.9 4.9 19.1 19.1 M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0',
    leaves:'M3 21 15 9 M5 19Q1 8 12 6Q18 5 19 2Q25 21 8 19',
    water:'M2 6q2-3 5 0t5 0t5 0t5 0M2 12q2-3 5 0t5 0t5 0t5 0M2 18q2-3 5 0t5 0t5 0t5 0',
    window1:'M4 3H20V21H4ZM4 9H20M4 15H20',
    window2:'M3 3H21V21H3ZM3 12H21M12 3V21',
    church:'M6 21V10Q6 5 12 2Q18 5 18 10V21ZM6 11H18M12 2V21',
    left:'M15 6 9 12 15 18',top:'M6 15 12 9 18 15',right:'M9 6 15 12 9 18',bottom:'M6 9 12 15 18 9',
    front:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
    back:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9l6 6M15 9l-6 6',
    sun:'M7 12a5 5 0 1 1 10 0 5 5 0 0 1-10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2',
    dawn:'M2 16h20M5 20h14M6 16a6 6 0 1 1 12 0M12 3v3M3 8l2 2M19 10l2-2',
    moon:'M19 17A9 9 0 0 1 9 3 9.5 9.5 0 1 0 20 16Z',
    fog:'M3 6h12M6 10h15M2 14h16M6 18h14',
    cloud:'M7 18Q-1 16 4 10Q5 9 7 9A6 6 0 0 1 19 10Q26 15 19 18Z',
    rain:'M5 4h14M4 9h16M8 13l-3 6M14 13l-3 7M20 13l-3 6',
    snow:'M12 1V23M3 7l18 10M3 17 21 7M9 3l3 3 3-3M9 21l3-3 3 3',
    sand:'M2 8h13q5-1 3-5M3 12h18M6 16h8q6 1 3 5M3 19h3',
    prism:'M2 20 12 3 22 20ZM1 13H13L22 11M13 13l9 3',
    halo:'M19 12a7 7 0 1 1-14 0 7 7 0 1 1 14 0M2 12H22',
    crystal:'M3 9 8 3H16L21 9 12 21ZM3 9H21M9 9l3 12 3-12',
    neon:'M5 20 12 4M11 20 18 4M17 20l4-10'
  };
  const groups={
    skylight:['环境光','类型'],fog:['场景雾效','雾效类型','雾颜色','密度','范围','高度'],
    cloud:['场景云层','云层类型','云颜色','云量','范围','高度'],
    weather:['场景雨雪沙','雨雪类型','雨雪沙颜色','粒量','风感','景深'],
    dispersion:['光的色散','色散类型',null,'强度','扩散','偏移角']
  };
  const flags={darken:'画面压暗',lossless:'无损模式'};
  const keys={fog:['density','range','height'],cloud:['amount','range','height'],weather:['amount','wind','depth'],dispersion:['amount','spread','angle']};
  function icon(name){return `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${symbols[name]}"/></svg>`;}
  function button(title,key,value,symbol,label='') {
    return `<button type="button" data-${key}="${value}" title="${title}" aria-label="${title}" aria-pressed="false">${icon(symbol)}${label}</button>`;
  }
  function numeric(id,label,min,max,step) {
    return `<div class="slider">
      <label class="caption" for="${id}">${label}</label>
      <div class="bar">
        <input id="${id}" type="range" min="${min}" max="${max}" step="${step}">
        <input id="${id}Input" type="number" aria-label="${label}数值" min="${min}" max="${max}" step="${step}">
      </div></div>`;
  }
  function presetGrid(k) {
    const names = {rain:'雨类型',snow:'雪类型',sand:'沙尘类型'};
    const list=Object.entries(C.effects[k]);
    const render=entries=>entries.map(([p,v])=>{
      const sky=p==='night_21'||p==='blue_hour'?'moon':p==='golden_hour'||p==='dawn_6'?'dawn':'sun';
      const symbol=k==='skylight'?sky:k==='dispersion'?p:v.kind||k;
      return button(v.label,k+'-preset',p,symbol,v.label);
    }).join('');
    if (k!=='weather')return `<div class="presets">${render(list)}</div>`;
    return Object.entries(names).map(([kind,n])=>
      `<div>${n}</div><div class="presets weather">${render(list.filter(([,v])=>v.kind===kind))}</div>`).join('');
  }
  function section(key,[name,title,color,...labels]) {
    const id=key+'Enabled';
    const controls=!title?'':`<div id="${key}Controls" class="expansion" hidden>
      <div>${title}</div>${presetGrid(key)}
      ${color?`<div class="row"><label for="${key}Color">${color}</label><output id="${key}Hex"></output></div><input id="${key}Color" type="color">`:''}
      ${labels.map((label,i)=>{
        const k=keys[key][i];
        return `<div><div class="row"><label for="${key}-${k}">${label}</label><output id="${key}-${k}Tag"></output></div>
          <input type="range" id="${key}-${k}" min="0" max="${k==='angle'?360:100}" step="1"></div>`;
      }).join('')}</div>`;
    const tip=title?'展开或关闭'+name:({darken:'导出时要求压暗整体曝光',lossless:'导出适于柔光混合的无纹理光照层描述，配合画面压暗可输出暗灰底明暗层'})[key];
    return `<section class="option"><label class="row" title="${tip}" for="${id}">
      ${icon(key==='skylight'?'sun':key)}<span class="${title?'switch-title':''}">${name}</span>${title?`<output id="${key}Summary"></output>`:''}
      <input id="${id}" role="switch" type="checkbox" aria-label="${name}" ${title?`aria-controls="${key}Controls"`:''}></label>${controls}</section>`;
  }

  function create(change) {
    const iconButtons={undo:'undo',redo:'redo',help:'help',fold:'top',close:'close',addLight:'plus',removeLight:'minus',addConfig:'plus',updateConfig:'edit',deleteConfig:'close',closeDetail:'close',dismiss:'close'};
    for(const [id,name] of Object.entries(iconButtons))$(id).innerHTML=icon(name);
    const prefixes={resetAll:'reset',importPrompt:'spark',exportJson:'download',inspect:'magnify'};
    for(const [id,name] of Object.entries(prefixes))$(id).insertAdjacentHTML('afterbegin',icon(name));
    document.querySelectorAll('[data-symbol]').forEach(n=>n.insertAdjacentHTML('afterbegin',icon(n.dataset.symbol)));
    $('help').onclick=()=>{
      const n=$('instructions');n.hidden=!n.hidden;
      $('help').setAttribute('aria-expanded',String(!n.hidden));
    };
    document.addEventListener('pointerdown',e=>{if(!e.target.closest('.stage-tools')&&!$('instructions').hidden)$('help').click();});
    document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('instructions').hidden)$('help').click();});
    const light=patch=>change({op:'light',patch});
    const effect=(key,patch)=>change({op:'effect',key,patch});
    const bind=(id,type,fn)=>$(id).addEventListener(type,e=>fn(e.target.value,e.target));
    const angleNames={left:'左',top:'顶',right:'右',front:'前',bottom:'底',back:'后'};
    const optgroups={};
    for(const [key,t] of Object.entries(C.types)) {
      if(!optgroups[t.group]) {
        const group=document.createElement('optgroup'); group.label=t.group;
        $('lightType').append(group);optgroups[t.group]=group;
      }
      optgroups[t.group].append(new Option(t.label,key));
    }
    for(const m of C.modes)$('renderMode').add(new Option(m,m));
    $('angles').innerHTML=numeric('h','水平角',0,360,1)+numeric('v','垂直角',0,360,1);
    $('rangeDistance').innerHTML=numeric('d','距离',3,12,0.1);
    $('textures').innerHTML=Object.entries(C.textures).map(([key,n])=>button(n+'纹理','texture',key,key)).join('');
    $('quick').innerHTML=Object.keys(C.quick).map(k=>button(angleNames[k],'quick-angle',k,k,angleNames[k])).join('');
    $('effects').innerHTML=Object.entries(groups).map(([k,l])=>section(k,l)).join('')+
      Object.entries(flags).map(([k,l])=>section(k,[l])).join('');
    let current;
    const edit=(id,key)=>{
      const input=$(id);
      input.addEventListener('focus',()=>input.select());
      input.addEventListener('keydown',e=>{
        if(e.key==='Escape')input.value=current.lights[current.selected][key];
        if(e.key==='Enter'||e.key==='Escape')input.blur();
      });
      input.addEventListener('change',()=>{
        const l=current.lights[current.selected];
        if(!l)return;
        light({[key]:Number.isFinite(input.valueAsNumber)?input.valueAsNumber:l[key]});
        input.value=key==='distance'?current.lights[current.selected][key].toFixed(1):current.lights[current.selected][key];
      });
    };
    const currentIntent=()=>current.lights[current.selected]?.relight;
    bind('relightMode','change',mode=>light({relight:{mode}}));
    bind('lightSubject','change',v=>{
      if(!currentIntent())return;
      const relight={...currentIntent()};
      if(v.trim())relight.subject=v.trim();else delete relight.subject;
      light({relight});
      $('lightSubject').value=currentIntent()?.subject||'';
    });
    bind('aimFixed','change',(_,el)=>{
      const relight={...currentIntent()};
      if(el.checked)relight.target={x:500,y:500};else delete relight.target;
      light({relight});
    });
    for(const axis of ['x','y']){
      const id='aim'+axis.toUpperCase();
      bind(id,'change',(_,el)=>{
        const r=currentIntent(),n=el.valueAsNumber;
        if(!r?.target)return;
        const v=Number.isFinite(n)?Math.round(M.clamp(n,0,100)*10):r.target[axis];
        light({relight:{...r,target:{...r.target,[axis]:v}}});
        el.value=v/10;
      });
    }
    bind('lightSelect','change',v=>change({op:'select',index:+v}));
    bind('addLight','click',()=>change({op:'add'}));
    bind('removeLight','click',()=>change({op:'remove'}));
    bind('resetAll','click',()=>change({op:'reset'}));
    bind('lightType','change',v=>light({lightType:v,lightColor:C.types[v].color,intensity:C.types[v].intensity,
      colorMode:current.lights[current.selected].colorMode,colorTemperature:M.nearestTemperature(C.types[v].color)}));
    bind('colorMode','click',()=>light({colorMode:current.lights[current.selected].colorMode==='color'?'temperature':'color'}));
    bind('colorPicker','input',v=>light({lightColor:v}));
    bind('colorTemp','input',v=>light({colorTemperature:+v}));
    bind('intensity','input',v=>light({intensity:+v}));
    edit('iTag','intensity');
    const sliders={h:'horizontalAngle',v:'verticalAngle',d:'distance'};
    for (const [id,k] of Object.entries(sliders)) {
      bind(id,'input',v=>light({[k]:+v})); edit(id+'Input',k);
    }
    const each=(selector,fn)=>document.querySelectorAll(selector).forEach(fn);
    each('[data-quick-angle]',b=>b.onclick=()=>change({op:'quick',key:b.dataset.quickAngle}));
    each('[data-texture]',b=>b.onclick=()=>light({texture:b.dataset.texture}));
    for(const k of M.effectKeys) {
      bind(k+'Enabled','change',(_,el)=>{
        effect(k,{enabled:el.checked});
        if(el.checked) {
          const area=$('scroller'), section=el.closest('.option');
          if(section.getBoundingClientRect().bottom>area.getBoundingClientRect().bottom)
            area.scrollTop+=section.getBoundingClientRect().top-area.getBoundingClientRect().top-8;
        }
      });
      each(`[data-${k}-preset]`,b=>b.onclick=()=>effect(k,{preset:b.getAttribute('data-'+k+'-preset'),enabled:true}));
      if($(k+'Color'))bind(k+'Color','input',v=>effect(k,{color:v}));
      for(const field of keys[k]||[])bind(k+'-'+field,'input',v=>effect(k,{[field]:+v}));
    }
    for(const k of Object.keys(flags))bind(k+'Enabled','change',(_,el)=>change({op:'patch',patch:{[k]:el.checked}}));
    bind('renderMode','change',v=>change({op:'patch',patch:{renderMode:v}}));
    $('viewport').onkeydown=e=>{
      const l=current.lights[current.selected];
      if(!l)return;
      const d=e.shiftKey?10:1;
      const deltas={ArrowUp:['verticalAngle',-d],ArrowDown:['verticalAngle',d],ArrowLeft:['horizontalAngle',-d],ArrowRight:['horizontalAngle',d],
        '+':['distance',d/10],'=':['distance',d/10],'-':['distance',-d/10]};
      if(!Object.hasOwn(deltas,e.key))return;
      e.preventDefault();
      const [k,n]=deltas[e.key];light({[k]:k==='distance'?M.round(l[k]+n):M.turn(l[k]+n)});
    };
    let priorList='';
    return function sync(s) {
      current=s;
      const selected=s.lights[s.selected], l=selected||M.light(), type=C.types[l.lightType];
      const g=M.geometry(l);
      const list=JSON.stringify(s.lights.map(o=>o.name));
      if(list!==priorList) {
        priorList=list;
        $('lightSelect').replaceChildren(...s.lights.map((o,i)=>new Option(o.name,String(i))));
        if(!selected)$('lightSelect').add(new Option('无光源','-1'));
      }
      $('lightSelect').value=s.selected;
      $('lightSelect').disabled=$('removeLight').disabled=$('controls').disabled=!selected;
      $('addLight').disabled=s.lights.length>=M.maxLights;
      text('lightCount',s.lights.length);
      const hud={currentLightName:l.name,typeName:type.name,dirName:g.directionZh,colorName:l.lightColor,
        intensityName:l.intensity+'%',posX:g.position.x.toFixed(2),posY:g.position.y.toFixed(2),posZ:g.position.z.toFixed(2),
        distanceName:l.distance.toFixed(2),angleXName:Math.round(l.horizontalAngle)+'°',angleYName:Math.round(l.verticalAngle)+'°'};
      if(type.name.length>15)hud.typeName=type.label.split(' ')[1];
      for(const [id,value] of Object.entries(hud)) text(id,selected?value:'—');
      const aim=l.relight?.target;
      $('relightMode').value=l.relight?.mode||'auto';
      $('relightBody').hidden=!l.relight;
      if(document.activeElement!==$('lightSubject'))$('lightSubject').value=l.relight?.subject||'';
      $('aimFixed').checked=!!aim;$('aimFields').hidden=!aim;
      if(aim)for(const axis of ['x','y']){
        const field=$('aim'+axis.toUpperCase());
        if(document.activeElement!==field)field.value=aim[axis]/10;
      }
      text('aimHelp',!l.intensity?'亮度为零，这盏灯不会参与绘光。':aim?
        '位置从照片左上角向右、向下计算。光向和光距仍用下方三维参数。':
        '即使原片没有这盏灯也按灯位造光。可在 AgPicasso 的照片上选点。');
      $('lightType').value=l.lightType;$('lightType').title=type.label;
      $('lightDot').style.background=selected?l.lightColor:'transparent';
      const temp=l.colorMode==='temperature';
      $('colorPicker').hidden=temp; $('temperatureRow').hidden=!temp;
      text('colorMode',temp?'色温':'颜色'); text('hexTag',l.lightColor); text('tempTag',l.colorTemperature+'K');
      $('colorPicker').value=l.lightColor; $('colorTemp').value=l.colorTemperature;
      $('intensity').value=l.intensity; $('iTag').value=l.intensity;
      for(const [id,k] of Object.entries(sliders)) {
        $(id).value=l[k]; $(id+'Input').value=id==='d'?l[k].toFixed(1):Math.round(l[k]);
      }
      each('[data-texture]',b=>b.setAttribute('aria-pressed',b.dataset.texture===l.texture));
      each('[data-quick-angle]',b=>{
        const q=C.quick[b.dataset.quickAngle], p=M.position({...q,distance:l.distance});
        b.setAttribute('aria-pressed',!!selected && Math.hypot(p.x-g.position.x,p.y-g.position.y,p.z-g.position.z)<0.001);
      });
      for(const k of M.effectKeys) {
        const item=s[k], enabled=item.enabled;
        $(k+'Enabled').checked=enabled; $(k+'Controls').hidden=!enabled;
        text(k+'Summary',enabled?C.effects[k][item.preset].label:'关闭');
        if(!enabled)continue;
        each(`[data-${k}-preset]`,b=>b.setAttribute('aria-pressed',b.getAttribute('data-'+k+'-preset')===item.preset));
        if(item.color){$(k+'Color').value=item.color;text(k+'Hex',item.color);}
        for(const field of keys[k]||[]){
          $(k+'-'+field).value=item[field];
          text(k+'-'+field+'Tag',item[field]+(field==='angle'?'°':'%'));
        }
      }
      for(const k of Object.keys(flags))$(k+'Enabled').checked=s[k];
      $('renderMode').value=s.renderMode;
    };
  }
  root.OysterControls={create,icon};
})(globalThis);
