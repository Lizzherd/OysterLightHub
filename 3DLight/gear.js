(function(root){
  'use strict';
  const M=root.OysterLight, O=root.OysterOptics, C=root.OysterCatalogSearch;
  const {types}=M.catalogue,{profiles,products,shapes}=M.equipment;
  const $=id=>document.getElementById(id);
  const text=(id,v)=>{$(id).textContent=v;};
  const el=(tag,cls,content)=>{
    const n=document.createElement(tag); if(cls)n.className=cls;
    if(content!==undefined)n.textContent=content;return n;
  };
  function picture(path,caption) {
    const img=el('img');root.OysterMedia.load(img,path);img.alt=caption;img.decoding='async';return img;
  }
  function button(label,handler,pressed) {
    const n=el('button',null,label);n.type='button';n.onclick=handler;
    if(pressed!==undefined)n.setAttribute('aria-pressed',pressed);
    return n;
  }
  const displayName=p=>p.modelName===p.id?p.id:p.modelName;
  const filterSize=(p,unit)=>{
    const d=O.dimensions(p);if(!d)return '';
    const cm=n=>M.round(n/unit,2);
    return d.diameterCm?'Ø '+cm(d.widthCm):cm(d.widthCm)+'×'+cm(d.heightCm);
  };
  const extras=p=>[
    p.angleDeg?p.angleDeg+'°':'',p.angleRange?p.angleRange.join('–')+'°':'',
    p.depthCm?'深 '+p.depthCm+' cm':'',p.cct?p.cct.join('–')+' K':''
  ].filter(Boolean);
  function create(change) {
    let scene,light,owner,active=-1,options=[],list;
    const menu=$('choices');
    const set=patch=>change({op:'light',patch});
    const unit=()=>+$('sizeUnit').value;
    function close(focus=false) {
      if(!owner)return;
      owner.setAttribute('aria-expanded','false');
      if(focus)owner.focus({preventScroll:true});
      owner=null;menu.hidden=true;
    }
    function highlight(index,scroll=false) {
      const n=options.length;if(!n)return;
      options[active]?.classList.remove('over');
      active=(index+n)%n;
      const option=options[active];option.classList.add('over');
      list.setAttribute('aria-activedescendant',option.id);
      if(scroll){
        const row=option.getBoundingClientRect(),area=list.getBoundingClientRect();
        if(row.top<area.top)list.scrollTop-=area.top-row.top+4;
        else if(row.bottom>area.bottom)list.scrollTop+=row.bottom-area.bottom+4;
      }
    }
    function clearOptions(){
      options=[];active=-1;list.replaceChildren();list.scrollTop=0;
      list.removeAttribute('aria-activedescendant');
    }
    function addItem(key,selected,handler) {
      const option=el('div','choice'),index=options.length;
      option.setAttribute('role','option');option.setAttribute('aria-selected',selected===key);
      option.id='opt-'+key;option.dataset.key=key;
      option.onpointermove=e=>{if(e.movementX||e.movementY)highlight(index);};
      option.onclick=()=>{close(true);handler();};
      list.append(option);options.push(option);
      return option;
    }
    function lampIcon(key){
      const symbols={daylight:'sun',soft_daylight:'cloud',moonlight:'moon',studio_key:'spot',studio_fill:'ring',rim_light:'spot',
        softbox:'softbox',spot_light:'spot',ring_light:'ring',tungsten:'lamp',fluorescent:'neon',candlelight:'flare',firelight:'flare',godray:'dawn',neon:'neon'};
      const n=el('i','type-icon '+key);n.innerHTML=root.OysterControls.icon(symbols[key]);return n;
    }
    function typeItems() {
      list=menu;clearOptions();
      let group='';
      for(const [key,type] of Object.entries(types)){
        if(group!==type.group){list.append(el('div','group-head',type.group));group=type.group;}
        const option=addItem(key,light.lightType,()=>{
          $('lightType').value=key;$('lightType').dispatchEvent(new Event('change'));
        });
        const dot=el('i','swatch');dot.style.background=type.color;
        const fixture=products[profiles[key].models[0]];
        const swatch=fixture?picture(fixture.seriesImage||fixture.image,fixture.id):lampIcon(key);
        const label=el('span','type-label',type.label.slice(type.label.indexOf(' ')+1));
        option.append(swatch,label,dot,el('small','default-brightness',type.intensity+'%'));
      }
      highlight(Object.keys(types).indexOf(light.lightType),true);
    }
    function productItems(){
      const {lightType,model}=light,p=products[model],available=C.available(lightType);
      let shape=p.shape||'',size='',inSearch=false;
      const head=el('div','picker-head'),titleBar=el('div','picker-title');
      const heading=el('h2',null,lightType==='softbox'?'柔光设备':lightType==='studio_fill'?'深抛设备':types[lightType].label.split(' ')[1]+' · 设备');
      const count=el('span'),exit=button('×',()=>close(true));exit.className='square';exit.setAttribute('aria-label','收起设备选择');
      const mark=document.querySelector('#lightsDrawer .orbit-brand');
      if(mark)heading.prepend(mark.cloneNode(true));
      titleBar.append(heading,count,exit);
      const search=el('input');search.type='search';search.maxLength=120;search.id='gearSearch';
      search.placeholder=available.length>1?'搜索尺寸或型号，如 30×120、P90L':'搜索型号、品牌或规格';
      search.setAttribute('aria-label','搜索设备');search.autocomplete='off';
      const tabs=el('div','shape-tabs'),sizes=el('div','picker-sizes'),row=el('div','picker-sub');
      const summary=el('strong'),total=el('span');row.append(summary,total);
      head.append(titleBar,search,tabs,sizes,row);
      list=el('div','choices-body');list.id='modelList';list.setAttribute('role','listbox');
      list.setAttribute('aria-label','可选设备');list.tabIndex=0;
      menu.append(head,list);
      const many=available.length>1;
      tabs.hidden=!many;
      search.hidden=profiles[lightType].models.length<=6;
      count.textContent=(many?available.length+' 类 · ':'')+profiles[lightType].models.length+' 款';
      function refresh(scrollToSelection=false){
        const query=search.value.trim(),category=inSearch?'':shape;
        const ids=C.find({lightType,shape:category,query});
        const groups=C.sizes(ids);
        tabs.replaceChildren();
        if(many) {
          for(const key of ['' ,...available]){
            const b=button(key?shapes[key].label:'全部',()=>{
              shape=key;size='';search.value='';inSearch=false;refresh();
            },category===key);
            b.dataset.shape=key;b.title=key?shapes[key].name:'全部设备';tabs.append(b);
          }
        }
        const showSizes=!!category&&groups.length>1&&!query&&lightType!=='studio_key';
        sizes.replaceChildren();sizes.hidden=!showSizes;
        if(showSizes){
          for(const group of groups){
            const b=button(group.size,()=>{size=size===group.size?'':group.size;refresh();},size===group.size);
            b.dataset.size=group.size;b.title=group.size+' cm，有 '+group.models.length+' 款';sizes.append(b);
          }
        }
        const filtered=size?ids.filter(k=>C.sizeKey(products[k])===size):ids;
        summary.textContent=query?'搜索结果':category?shapes[category].name:'全部设备';
        total.textContent=(showSizes?(size?size+' cm':groups.length+' 种尺寸 · cm')+'  /  ':'')+filtered.length+' 款';
        clearOptions();
        if(!filtered.length){
          list.append(el('p','empty','没有找到匹配的成品。可在下方的尺寸栏直接输入任意宽高或直径。'));
          if(!available.length)list.firstChild.textContent='没有匹配的型号，请换一个搜索词。';
        }
        for(const key of filtered){
          const item=products[key],dim=O.dimensions(item);
          const option=addItem(key,model,()=>{if(key!==model)set({model:key});else if(dim)set({sizeCm:item.sizeCm,...(item.heightCm?{heightCm:item.heightCm}:{})});});
          const cap=el('div','spec-option'),name=el('b',null,displayName(item));
          const info=[item.manufacturer,item.variant,...extras(item)];
          cap.append(name,el('small',null,info.join(' · ')));
          const side=el('div','spec-size');
          const label=dim?.label||(item.lengthCm?item.lengthCm+' cm':item.angleDeg?item.angleDeg+'°':item.angleRange?item.angleRange.join('–')+'°':key===model?'已选':'');
          side.append(el('strong',null,label));
          if(!category&&item.shape)side.append(el('small',null,shapes[item.shape].label));
          const thumb=picture(item.image,item.imageCaption);thumb.loading='lazy';
          option.append(thumb,cap,side);
          option.title=item.specification;
        }
        const selected=filtered.indexOf(model);
        if(selected>=0)highlight(selected,scrollToSelection);
        else if(filtered.length)highlight(0);
      }
      search.oninput=()=>{size='';inSearch=!!search.value.trim();refresh();};
      refresh(true);
      return search;
    }
    function open(btn,gear) {
      if(owner===btn){close(true);return;}
      close();owner=btn;menu.replaceChildren();
      btn.setAttribute('aria-expanded','true');btn.setAttribute('aria-controls','choices');
      menu.setAttribute('role',gear?'dialog':'listbox');
      menu.setAttribute('aria-label',gear?'设备与尺寸':'光源类型');
      menu.classList.toggle('gear-list',gear);
      menu.hidden=false;menu.removeAttribute('style');
      const box=btn.getBoundingClientRect();
      const wide=gear&&C.available(light.lightType).length>1;
      const width=Math.min(innerWidth-16,Math.max(gear?(wide?400:360):302,box.width));
      menu.style.width=width+'px';
      menu.style.maxHeight=(!gear?innerHeight-18:Math.min(innerHeight-24,wide?680:584))+'px';
      const input=gear?productItems():typeItems();
      const height=menu.offsetHeight;
      const beside=(gear||box.bottom+height+12>innerHeight)&&box.left>=width+24;
      const left=beside?box.left-width-16:box.right-width;
      const top=beside?M.clamp(box.top-32,10,innerHeight-height-10):
        box.bottom+height+12<=innerHeight?box.bottom+5:box.top>height+10?box.top-height-5:Math.max(8,innerHeight-8-height);
      menu.style.left=M.clamp(left,8,innerWidth-width-8)+'px';
      menu.style.top=top+'px';
      (gear&&!input.hidden?input:menu).focus({preventScroll:true});
      if(active>=0){
        highlight(active,true);
        // Keep the selected row fully visible and give the next item some space.
        if(gear&&list.scrollTop>0){
          const row=options[active].getBoundingClientRect(),pane=list.getBoundingClientRect();
          if(pane.height>row.height*2.5)list.scrollTop+=row.top-pane.top-Math.floor((pane.height/row.height-1)/2)*row.height-6;
        }
      }
    }
    $('typeButton').onclick=()=>open($('typeButton'),false);
    $('productButton').onclick=()=>open($('productButton'),true);
    menu.onkeydown=e=>{
      if(e.isComposing)return;
      const key=e.key,typing=e.target.type==='search';
      if(key==='Escape')close(true);
      else if(key==='Tab'){if(list===menu)close();return;}
      else if(e.target.matches('button'))return;
      else if(key==='Enter'||(key===' '&&!typing))options[active]?.click();
      else if(key==='ArrowDown')highlight(active+1,true);
      else if(key==='ArrowUp')highlight(active-1,true);
      else if(!typing&&key==='Home')highlight(0,true);
      else if(!typing&&key==='End')highlight(options.length-1,true);
      else return;
      e.preventDefault();
    };
    document.addEventListener('pointerdown',e=>{if(!menu.contains(e.target)&&!owner?.contains(e.target))close();});
    document.addEventListener('focusin',e=>{if(!menu.contains(e.target)&&e.target!==owner)close();});
    $('scroller').addEventListener('scroll',()=>close());
    window.addEventListener('resize',()=>close());
    function details(){
      if(!light)return;
      const a=O.analyze(light,scene),p=products[light.model],q=a.lightQuality;
      const shape=shapes[p?.shape];
      text('specName',(shape?.name||types[light.lightType].label)+(p?' · '+displayName(p):''));
      const images=$('specImages');images.replaceChildren();images.hidden=!p;
      if(p) {
        if(p.seriesImage)images.append(picture(p.seriesImage,'调焦抛物罩系列'));
        images.append(picture(p.image,p.id));
      }
      text('specCaption',p?(p.imageCaption.startsWith(p.manufacturer)?'':p.manufacturer+' · ')+p.imageCaption+(a.equipment.customSize?'（自定义尺寸，仅作外观参考）':''):'自然光');
      const block=$('specText');block.replaceChildren();
      const row=(title,body)=>{block.append(el('strong',null,title),el('p',null,body));};
      if(p)row('参考规格',p.specification);
      if(a.setupDescription)row('当前设定',a.setupDescription);
      row('光照特点',a.characteristic);
      row('光质估计',(q.summary||q.classification)+'。'+q.reason);
      row('覆盖范围',a.coverage.description);
      row('投影边缘',a.shadowGuidance);
      row('高光反射',a.reflectionGuidance);
      if(a.warnings.length)row('注意',a.warnings.join(''));
      row('计算依据','按主体所见光源的视角判断，12° 为本工具的软硬分界。半影和未标称的光束角仅用于布光估计。');
      const links=$('refs');links.replaceChildren();
      const urls=Array.from(new Set([...(p?.sourceUrls||[]),...a.referenceUrls]));
      urls.forEach((url,i)=>{
        const link=el('a',null,(i<(p?.sourceUrls.length||0)?'规格':'光学')+' · '+new URL(url).hostname.replace(/^www\./,'')+' ↗');
        link.href=url;link.title=url;link.target='_blank';link.rel='noreferrer noopener';links.append(link);
      });
      if(!$('detail').open)$('detail').showModal();
      $('detail').scrollTop=0;
    }
    $('photo').onclick=$('readSpecs').onclick=$('qualityBadge').onclick=details;
    $('closeDetail').onclick=()=>$('detail').close();
    $('restoreSize').onclick=()=>{
      const p=products[light.model];set({sizeCm:p.sizeCm??p.estimateSize,...(p.heightCm?{heightCm:p.heightCm}:{})});
    };
    $('focus').onchange=e=>set({focus:e.target.value});
    $('beamAngle').oninput=e=>set({beamAngle:+e.target.value});
    $('diffusion').onchange=e=>set({diffusion:e.target.value});
    $('grid').onclick=()=>set({grid:!light.grid});
    $('turnBox').onclick=()=>set({rotationDeg:light.rotationDeg+90});
    $('fillPercent').oninput=e=>set({fillPercent:+e.target.value});
    $('sizeUnit').onchange=()=>update(scene);
    for(const id of ['sizeCm','heightCm','unitScale','rotationDeg']) {
      const n=$(id);
      n.onfocus=()=>n.select();
      n.onkeydown=e=>{if(e.key==='Enter')n.blur();};
      n.onchange=()=>{
        const v=n.valueAsNumber;
        if(Number.isFinite(v)) {
          if(id==='unitScale')change({op:'patch',patch:{metersPerUnit:M.round(M.clamp(v,.01,10),2)}});
          else if(id==='rotationDeg')set({rotationDeg:v});
          else set({[id]:M.round(M.clamp(v*unit(),...M.sizeLimits),2)});
        }
        update(scene);
      };
    }
    let shortcutKey='';
    function renderSizes(p,actual) {
      const key=[light.lightType,p.id,unit(),actual.label].join('|');
      if(shortcutKey===key)return;
      shortcutKey=key;
      const tray=$('sizes');tray.replaceChildren();
      const ids=C.find({lightType:light.lightType,shape:p.shape});
      const sets=C.sizes(ids);
      if(sets.length<=1)return;
      for(const group of sets){
        const candidates=group.models.map(id=>products[id]);
        const target=candidates.find(o=>o.id===p.id)||candidates.find(o=>o.variant===p.variant&&o.manufacturer===p.manufacturer)||
          candidates.find(o=>o.manufacturer===p.manufacturer&&!!o.grid===!!p.grid)||candidates[0];
        const equal=actual.label===O.dimensions(target).label;
        let label=filterSize(target,unit());
        if(shapes[p.shape]?.measurement==='side')label=String(M.round(target.sizeCm/unit(),2));
        const b=button(label,()=>set({model:target.id,sizeCm:target.sizeCm,...(target.heightCm?{heightCm:target.heightCm}:{})}),equal&&p.id===target.id);
        b.dataset.model=target.id;b.title=target.manufacturer+' '+displayName(target)+' · '+C.sizeLabel(target);
        tray.append(b);
      }
      tray.classList.toggle('pairs',!!p.heightCm||unit()!==1);
    }
    function update(s) {
      if(owner)close();
      scene=s;light=s.lights[s.selected];
      const model=light?.model;
      $('gear').hidden=!model;
      $('qualityBadge').hidden=!light;
      const typeButton=$('typeButton');
      typeButton.replaceChildren();
      if(light){
        const label=types[light.lightType].label;
        const clean=label.slice(label.indexOf(' ')+1);
        const localized=light.lightType==='softbox'?'柔光箱 / 伞 / 屏':clean.split(' (')[0];
        typeButton.append(lampIcon(light.lightType),el('span',null,localized),el('small',null,types[light.lightType].name));
      }else text('typeButton','无光源');
      if(!light){if($('detail').open)$('detail').close();return;}
      const info=O.analyze(light,s),q=info.lightQuality,c=info.coverage;
      if($('detail').open)details();
      const mixed=q.anisotropic&&q.classification!==q.longAxisClassification;
      text('qualityBadge',(mixed?'分轴光质':q.classification)+' · 光照说明 ↗');
      if(!model)return;
      const p=products[model],shape=shapes[p.shape],f=M.features(p),actual=info.equipment.activeDimensions;
      if(shape)text('typeName',shape.name);
      text('productLabel',shape?.name||'设备与规格');
      text('productButton',actual?p.manufacturer+' · '+displayName(p):displayName(p)+' · '+p.variant);
      $('productButton').title=p.manufacturer+' '+displayName(p)+' · '+p.variant;
      text('shortQuality',mixed?'宽'+q.widthAxis.classification+' · 高'+q.heightAxis.classification:
        q.classification+(q.apparentAngleDeg!==null?' · '+M.round(q.apparentAngleDeg,1)+'° 视角':''));
      $('shortQuality').title=q.reason;
      text('shortCoverage',c.normalPlaneWidthM?'光锥约 '+M.round(c.normalPlaneWidthM)+' m':p.shape==='lantern'?(c.beamAngleDeg||'广角')+(c.beamAngleDeg?'°':'')+' 环绕':p.lengthCm?'管长 '+p.lengthCm+' cm':'局部照明');
      $('shortCoverage').title=c.description;
      text('shortDistance','光距 '+M.round(light.distance*s.metersPerUnit)+' m');
      const img=$('productImage'),url=p.seriesImage||p.image;
      root.OysterMedia.load(img,url);
      img.alt=p.manufacturer+' '+p.modelName;img.title=p.imageCaption;
      $('sizeRow').hidden=!actual;
      $('focusRow').hidden=!f.focus;
      $('beamRow').hidden=!p.angleRange;
      $('diffusionRow').hidden=!f.diffusion&&!f.grid;
      $('diffusion').hidden=$('diffusionRow').firstElementChild.hidden=!f.diffusion;
      $('grid').hidden=!f.grid;$('grid').setAttribute('aria-pressed',!!light.grid);
      if(f.diffusion)$('diffusion').value=light.diffusion;
      $('rotationRow').hidden=!f.rotate;
      if(f.rotate)$('rotationDeg').value=light.rotationDeg;
      $('fillRow').hidden=!f.surface;
      if(f.surface){
        $('fillPercent').value=light.fillPercent;text('fillValue',light.fillPercent+'%');
      }
      if(actual) {
        for(const id of ['sizeCm','heightCm']){
          const input=$(id);input.min=M.sizeLimits[0]/unit();input.max=M.sizeLimits[1]/unit();
          if(light[id]!==undefined)input.value=M.round(light[id]/unit(),3);
        }
        $('heightCm').hidden=$('times').hidden=!f.pair;
        text('sizeLabel',f.pair?'宽 × 高':f.sizing==='side'?'边长':'直径');
        $('restoreSize').disabled=!info.equipment.customSize;
        text('sizeKind',info.equipment.customSize?'自定义':p.sizeCm?'参考尺寸':'估计口径');
        $('sizeKind').classList.toggle('custom',info.equipment.customSize);
        renderSizes(p,actual);
      }
      if(light.focus)$('focus').value=light.focus;
      if(p.angleRange) {
        const [min,max]=p.angleRange;
        Object.assign($('beamAngle'),{min,max,value:light.beamAngle});text('beamValue',light.beamAngle+'°');
      }
      $('unitScale').value=s.metersPerUnit;
    }
    return update;
  }
  root.OysterGear={create};
})(globalThis);
