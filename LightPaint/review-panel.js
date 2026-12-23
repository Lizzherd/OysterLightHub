// Optional experience controls. No local file is imported implicitly from a scene or plan.
'use strict';
window.OysterReviewPanel=function({call,download,context}){
  const P=window.OysterPaint,R=window.OysterReview,$=id=>document.getElementById(id);
  const dialog=$('lab'),body=$('labBody');
  let current=null,study=null,surface=null,design=null,source=null,feedback='',choice='auto',tab='check',busy=false;
  function tag(t,s='',cls=''){const n=document.createElement(t);n.textContent=s;if(cls)n.className=cls;return n;}
  function button(text,fn,cls=''){const b=tag('button',text,cls);b.type='button';b.onclick=fn;return b;}
  function pack(cls,...children){const b=tag('div','',cls);b.append(...children);return b;}
  function note(text){$('labMessage').textContent=text||'';$('labMessage').hidden=!text;}
  function info(s){return tag('p',s,'labNote');}
  function flags(list){return list.map(k=>R.guides[k]?.[0]).filter(Boolean).join('、');}
  const signed=n=>(n>0?'+':'')+n.toFixed(1);
  const numeric=a=>a?.length?a.join('–'):'—';
  function choose(id,value,auto){
    const e=tag('select');e.id=id;e.setAttribute('aria-label','应用场景');
    if(auto)e.add(new Option('自动判断','auto'));
    for(const [k,v] of Object.entries(R.scopes))e.add(new Option(v,k));
    e.value=value;return e;
  }
  function versionText(v){
    return Object.entries(v||{}).filter(([,a])=>Array.isArray(a)&&a.length)
      .map(([name,versions])=>name+' v'+versions.join(' / v')).join('　');
  }
  function status(){
    const guide=$('modelGuide');
    guide.hidden=!study&&!surface;
    guide.title=study||surface?'本轮已参考 Yggdrasil '+(versionText({...study?.versions,...surface?.versions})||
      [study&&'人像 v'+study.version,surface&&'背景与材质 v'+surface.version].filter(Boolean).join('、'))+'。点「复盘与经验」查看依据。':'';
    const c=current?.reading?.flags?.length||0,b=$('reviewStatus');
    b.textContent=feedback.trim()?'已附反馈':current?(c?c+' 项待复核':'已检查 · '+current.reading.values.length+' 个取样点'):'每轮检查';
    b.classList.toggle('caution',c>0);
  }
  function reset(){feedback='';current=null;study=null;surface=null;design=null;choice='auto';status();}
  function request(){return {scope:choice,previousTrial:current?.id||null,feedback:feedback.trim()};}
  function receive(result){current=result.trial;study=result.portraitStudy;surface=result.surfaceStudy;design=result.design;feedback='';status();}
  function inspect(){
    const {plan,img,masks,gain,clip,proof,native}=context();
    if(!plan.layers.length)return null;
    const pixels=proof||P.composite(img,plan.layers,masks,gain,clip);
    return {pixels,proof:!!proof,report:proof&&native?native:R.evaluate(img,pixels,plan.probes)};
  }
  function applyNotes(){
    const list=inspect()?.report.flags||[];
    const {img,plan,scene,masks,gain,clip,draft}=context();
    const issue=!draft&&scene&&R.lampWarning(R.relightChecks(img,scene,plan,masks,gain,clip));
    const notes=list.length?['建议复核 · '+flags(list)+'。仍可按当前预览写入。']:[];
    if(issue)notes.push(issue+'。请核对造光范围。');
    return notes;
  }
  function stage(pixels,report){
    const {img,plan}=context(),canvas=tag('canvas'),c=canvas.getContext('2d');
    const preview=tag('canvas');preview.width=canvas.width=img.width;preview.height=canvas.height=img.height;
    preview.getContext('2d').putImageData(new ImageData(pixels,img.width,img.height),0,0);
    const t=tag('table'),head=tag('tr');
    for(const s of ['取样位置','原片','当前','变化'])head.append(tag('th',s));
    t.append(head);
    const rows=[],dots=P.validProbes(plan.probes),unit=Math.min(img.width,img.height)/1000;
    function select(index){
      c.drawImage(preview,0,0);
      rows.forEach((row,i)=>{row.classList.toggle('chosen',i===index);});
      const p=dots.find(s=>s.role===report.values[index]?.role);if(!p)return;
      const x=p.x*img.width/1000,y=p.y*img.height/1000,r=Math.max(2,p.radius*unit);
      for(const [stroke,width,rad] of [['#092445',5,r+9],['#fff',3,r+9],['#53ecff',2,r]]){
        c.beginPath();c.arc(x,y,rad,0,Math.PI*2);c.strokeStyle=stroke;c.lineWidth=width;c.stroke();
      }
    }
    report.values.forEach((a,i)=>{
      const row=tag('tr'),cell=tag('td');
      cell.append(button(a.person?'人物 '+a.person+(a.role==='neck'?' 颈侧':' 面颊'):P.roles[a.role],()=>select(i)));row.append(cell);
      for(const s of [a.before.toFixed(1),a.after.toFixed(1),signed(a.delta)])row.append(tag('td',s));
      rows.push(row);row.onclick=()=>select(i);t.append(row);
    });
    select(0);
    canvas.setAttribute('aria-label','当前效果与取样位置');
    return pack('labPreview',pack('labImage',canvas,info('点表中位置核对圆圈。读数为亮度级，范围 0–255。取样点可能偏移，需目测确认。')),t);
  }
  function branch(key,stack=false){
    const b=source.study.branches.find(item=>item.key===key);
    const icon=tag('img');
    icon.src='/assets/yggdrasil/'+b.icon;icon.alt='';
    icon.width=icon.height=stack?36:25;
    const name=tag('b',b.name);
    name.lang='en';
    const caption=tag('span');
    caption.append(name,tag('span',(stack?'':' · ')+b.label));
    if(stack){
      const s=source.study;
      const v={field:s.odinVersion,light:s.sifVersion,background:s.surfaces?.conditionalVersion,materials:s.surfaces?.materialVersion}[key];
      if(v)caption.append(tag('small','v'+v));
    }
    const mark=tag('span','','labBranch');
    mark.title=b.desc;
    mark.append(icon,caption);
    return mark;
  }
  function studyDetails(){
    const card=tag('details','','labCard');card.id='portraitReading';
    const heading=tag('summary'),mark=document.createElement('img');
    mark.src='/assets/yggdrasil.svg';mark.width=24;mark.height=24;mark.alt='';
    heading.append(mark,document.createTextNode('Yggdrasil · '+(versionText(study.versions)||'人像光感参考 · v'+study.version)));
    card.append(heading,info(study.interpretation));
    if(design?.observations?.length){
      card.append(tag('strong','本轮发给 Astra 的造光参考'));
      for(const cue of design.observations){
        const label=study.bands.find(b=>b.key===cue.metric)?.label;
        if(label)card.append(info(label+' '+cue.observed+'，样本范围 '+numeric(cue.reference)+'。'+cue.prompt+'。'));
      }
      card.append(info('这些读数提示哪些位置值得检查。实际采用的光向与处理请看「方案说明」。'));
    }
    for(const text of study.notes)card.append(info(text));
    if(study.practice?.length){
      card.append(tag('strong','按灯位和文字匹配的摄影经验'));
      for(const text of study.practice)card.append(info(text));
    }
    const table=tag('table'),head=tag('tr');
    const field=tag('th');field.append(branch('field'));
    head.append(field,tag('th','原片读数'),tag('th','样本范围'));
    table.append(head);
    for(const b of study.bands){
      const row=tag('tr');
      for(const cell of [b.label,b.observed,numeric(b.reference)])row.append(tag('td',cell));
      table.append(row);
    }
    card.append(table);
    if(study.faceReferences?.length){
      const faces=tag('table'),title=tag('tr');
      const face=tag('th');face.append(branch('light'));
      title.append(face,tag('th','样本来源'),tag('th','典型范围'));
      faces.append(title);
      for(const b of study.faceReferences){
        const row=tag('tr');
        for(const cell of [b.label,b.basis,numeric(b.reference)])row.append(tag('td',cell));
        faces.append(row);
      }
      card.append(info('下面只显示摄影样本的统计结果。当前照片的取样位置请在预览里核对。'),faces);
    }else card.append(info('双颊亮度差 '+numeric(study.cheekDifference)+'　头侧亮度范围 '+numeric(study.edgeRange)+'。以上为样本统计。'));
    return card;
  }
  function surfaceDetails(){
    const card=tag('details','','labCard');card.id='surfaceReading';
    const heading=tag('summary'),mark=tag('img');
    mark.src='/assets/yggdrasil.svg';mark.width=24;mark.height=24;mark.alt='';
    heading.append(mark,document.createTextNode('Yggdrasil · '+(versionText(surface.versions)||'背景与材质 · v'+surface.version)));
    card.append(heading,info(surface.interpretation));
    const span=a=>a?Math.round(a[0])+' 至 '+Math.round(a[2]):'—';
    function readings(key,title,rows,labels,record){
      if(!rows.length)return;
      card.append(pack('labReadingTitle',branch(key),tag('span',title,'labNote')));
      const table=tag('table'),head=tag('tr');
      for(const label of labels)head.append(tag('th',label));
      table.append(head);
      for(const row of rows){
        const tr=tag('tr');
        for(const value of record(row))tr.append(tag('td',value));
        table.append(tr);
      }
      card.append(table);
    }
    readings('background','中间 50% 范围',surface.background,['区域','依据','相对明度差','亮部跨度'],
      r=>['#'+r.id+' '+r.name,r.basis,span(r.bands.relativeLuma),span(r.bands.highlightSpan)]);
    readings('materials','同机位多光位参考',surface.materials,['区域','材质','跨光位变化','亮部跨度'],
      r=>['#'+r.id+' '+r.name,r.material+' · '+(r.directions||25)+' 光位',span(r.bands.directionRange),span(r.bands.highlightSpan)]);
    for(const note of surface.notes)card.append(info(note));
    return card;
  }
  function showCheck(){
    const {img,plan,message,scene,applied,paintMode,masks,gain,clip,draft,ap}=context();
    const scope=choose('reviewScope',choice,true);scope.onchange=()=>{choice=scope.value;show('check');};
    const subject=R.subjectFor(choice,paintMode,ap?.enabled?img?.apollo?.nodes:[],ap?.edits);
    const picked=R.scopeFor(subject,message||P.defaultRequest(paintMode,scene),scene,draft?[]:plan.probes);
    const rules=R.select(source.profile,picked,null,paintMode);
    const top=pack('labLine',tag('strong','下轮参考'),scope,info(source.profile.enabled?
      (rules.principles.length+rules.lessons.length+rules.patterns.length)+' 条规则 · '+R.scopes[picked]:'已暂停使用经验'));
    body.append(top);
    if(scene&&!draft&&img&&plan.layers.length){
      const checks=R.relightChecks(img,scene,plan,masks,gain,clip);
      if(checks.length){
        const card=pack('labCard',tag('strong','指定造光 · '+P.modeNames[paintMode]));
        for(const c of checks){
          const issue=R.lampWarning([c]);
          card.append(info(issue||'光源 '+c.source+' · '+c.layers+' 层'+(c.shared?'（含共用图层）':'')+
            (c.target?' · 落点附近亮度 '+signed(c.delta)+' · 最大通道变化均值 '+c.meanChannelShift:
              ' · 影响 '+c.changedPixels.toLocaleString()+' 个预览像素')));
        }
        card.append(info('在快速预览上单独开关关联层，受光点取样半径为照片短边的 1%。共用层的影响包含其他灯。此处只检查有无变化，方向和遮挡仍需看图。'));
        body.append(card);
      }
    }
    const removed=current?.reading?.tests?.emptyMask;
    if(removed)body.append(pack('labAlert',tag('strong','已跳过 '+removed+' 个空蒙版'),info(R.guides.emptyMask[1])));
    if(study)body.append(studyDetails());
    else if(source.profile.enabled&&source.profile.study&&picked==='portrait')body.append(info('下轮将尝试匹配本地人像光感模型。超出样本范围或包含透明像素时跳过。'));
    if(surface)body.append(surfaceDetails());
    const active=img&&inspect();
    if(active){
      const {report:r,pixels}=active;
      body.append(info(r.grid?'Photoshop 原尺寸测量 · '+r.grid.width+' × '+r.grid.height+' · 8 位。下图为缩放概览。':
        active.proof?'本次读数来自 Photoshop 全图校样的合成概览。':'本次读数来自快速预览，调整层和混合模式为近似值。'));
      const stats=pack('labStats');
      for(const [k,v] of [['提亮区域',r.brighter+'%'],['压暗区域',r.darker+'%'],['新增亮端饱和',r.newClips.toLocaleString()]]){
        stats.append(pack('',tag('b',v),tag('span',k)));
      }
      body.append(stats);
      if(r.newChannelFloors)body.append(info('新增暗端归零 '+r.newChannelFloors.toLocaleString()+' 像素 · 占比 '+r.tests.channelFloor+'%（至少一个颜色通道从非零降到零）'));
      if(r.newNearWhites)body.append(info('新增近白 '+r.newNearWhites.toLocaleString()+' 像素 · 占比 '+r.tests.nearwhite+'%（红、绿、蓝均达到 250）'));
      if(r.flags.length)for(const code of r.flags)body.append(pack('labAlert',tag('strong',R.guides[code][0]),info(R.guides[code][1])));
      else body.append(info('当前测量没有触发提醒。还要检查光向、遮挡边界、材质和整体观感。'));
      if(r.values.length)body.append(stage(pixels,r));
      else body.append(info('此方案没有区域取样点，仅统计整幅画面。'));
      const a=R.parameters(plan);
      const widths=[a.feather.length?'整图羽化 '+numeric(a.feather)+'‰':'',
        a.localFeather.length?'局部羽化 '+numeric(a.localFeather)+'‰':''].filter(Boolean);
      body.append(info([a.layers+' 个可见层',a.strokes+' 笔绘制',a.erasers+' 笔擦除',
        a.flow.length?'流量 '+numeric(a.flow)+'%':'',...widths].filter(Boolean).join(' · ')));
      const methods=Object.entries(a.methods).map(([key,n])=>
        (P.adjustments.kinds[key]?.name||(key==='curves'?'曲线':'填充'))+' × '+n);
      if(a.gradients)methods.push('渐变蒙版 × '+a.gradients);
      if(a.colors)methods.push('颜色限制 × '+a.colors);
      if(methods.length)body.append(info(methods.join(' · ')));
      if(current?.previous)body.append(info(resultText(current)));
    }else body.append(info('生成后将检查高光、暗部和有效覆盖。模型标出取样点时还能核对局部。'));
    const f=tag('textarea');f.id='nextFeedback';f.maxLength=480;f.rows=2;f.value=feedback;f.disabled=applied;
    f.placeholder='例如，金属边过亮，保留暗槽，减少连续的白色描边。';
    f.oninput=()=>{feedback=f.value;status();};
    const label=tag('label','下轮反馈');label.htmlFor=f.id;
    body.append(label,f,info('仅在下次生成时发送反馈。模式、照片、灯位、标注和指令等条件一致时，自动带入上轮风险，沿用同一组取样位置。'),
      pack('labActions',button('记为经验',()=>edit(-1,picked),'secondary'),button('返回画布',()=>dialog.close(),'primary')));
  }
  function resultText(t){
    const s=t.comparison;
    return ['同条件复测',s.resolved.length?'已改善 · '+flags(s.resolved):'',s.persisted.length?'仍存在 · '+flags(s.persisted):'',
      s.added.length?'新出现 · '+flags(s.added):'',s.unverified.length?'缺少读数 · '+flags(s.unverified):''].filter(Boolean).join('　');
  }
  function when(t){return new Date(t.time).toLocaleString('zh-CN',{hour12:false});}
  function showHistory(){
    body.append(tag('h3','最近的测试'),info('这里显示最近 24 轮生成时的读数。之后的手动调整可在「本轮检查」查看。完整记录保存在本机。'));
    if(!source.trials.length)body.append(info('尚无记录。生成一次新方案后会出现在这里。'));
    for(const t of source.trials.slice().reverse()){
      if(!t||!Object.hasOwn(R.scopes,t.scope))continue;
      const card=pack('labCard',tag('strong',R.scopes[t.scope]+(Object.hasOwn(P.modeNames,t.paintMode)?' · '+P.modeNames[t.paintMode]:'')+'　'+when(t)));
      if(t.status==='failed'){card.append(info('未生成方案，没有像素读数。'));body.append(card);continue;}
      const m=t.parameters,r=t.reading;if(!m||!r||!Array.isArray(r.flags))continue;
      card.append(info((t.lighting?.length||0)+' 盏灯 · '+m.layers+' 层 · 流量 '+numeric(m.flow)+'% · 羽化 '+numeric(m.feather)+' ‰'),
        tag('p',r.flags.length?'需复核 · '+flags(r.flags):'实测未触发提醒'),
        info('提亮 '+r.brighter+'%　压暗 '+r.darker+'%　新增通道触顶 '+r.newClips+'　归零 '+(r.newChannelFloors??'未记录')+' 像素'));
      if(t.previous)card.append(info(resultText(t)));
      const details=tag('details');details.append(tag('summary','测量与改进建议'));
      for(const a of r.values||[])details.append(info((a.person?'人物 '+a.person+(a.role==='neck'?' 颈侧':' 面颊'):P.roles[a.role])+'　'+a.before+' → '+a.after+'　'+signed(a.delta)));
      for(const k of r.flags)if(R.guides[k])details.append(info(R.guides[k][1]));
      if(r.tests?.emptyMask)details.append(info('自动跳过 '+r.tests.emptyMask+' 个空蒙版。'));
      const versions=versionText(t.guidance?.versions);
      if(versions)details.append(info('已使用 Yggdrasil · '+versions+'。'));
      if(!versions&&t.guidance?.surfaces)details.append(info('已使用 Yggdrasil 背景与材质 v'+t.guidance.surfaces+'。'));
      if(!versions&&t.guidance?.portrait)details.append(info('已使用 Yggdrasil 人像光感模型 v'+t.guidance.portrait+'。'));
      if(r.newNearWhites)details.append(info('新增近白 '+r.newNearWhites.toLocaleString()+' 像素。'));
      details.append(info('本轮引用 '+(t.guidance?.lessons||0)+' 条个人经验。'+(t.feedback?'含单次反馈。':'')));
      card.append(details);body.append(card);
    }
    body.append(info(source.log||'当前为临时测试环境'));
  }
  async function save(change,text='已保存到本机。'){
    if(busy)return;
    const next=structuredClone(source.profile);
    busy=true;body.inert=true;
    try{
      change(next);source=await call('experience/save',{profile:R.validate(next),revision:source.revision});
      show('library');note(text);
    }catch(e){note(e.message);for(const check of body.querySelectorAll('input[type=checkbox]'))check.checked=check.defaultChecked;}
    finally{busy=false;body.inert=false;}
  }
  function check(label,value,change,id=''){
    const e=tag('input');e.type='checkbox';e.checked=e.defaultChecked=value;if(id)e.id=id;
    e.onchange=()=>save(data=>change(data,e.checked));
    const l=tag('label','','labToggle');l.append(e,tag('span',label));return l;
  }
  function edit(i,initial='general'){
    const entry=source.profile.lessons[i],s=choose('lessonScope',entry?.scope||initial,false);
    const form=tag('form');form.id='lessonForm';body.replaceChildren();note('');
    form.append(pack('labLine',tag('strong',entry?'编辑经验':'添加已验证的经验'),s));
    const fields=[
      ['problem','问题与适用条件',120,'例如，背光白纱细节被吃掉'],
      ['action','下次怎样画',360,'例如，把高亮区从轮廓光蒙版里扣掉。'],
      ['evidence','验证结果 · 本机留存',220,'例如，同一原图复测，白纱纹理恢复，衣袖反射保持。']
    ],inputs={};
    for(const [k,label,max,hint] of fields){
      const f=tag('textarea'),l=tag('label',label);f.id='lesson-'+k;l.htmlFor=f.id;
      f.required=true;f.rows=k==='action'?3:2;f.placeholder=hint;f.maxLength=max;f.value=entry?.[k]||'';
      inputs[k]=f;form.append(l,f);
    }
    form.append(info('问题与改法会在匹配的生成请求中提供给 Astra。不要填写私人信息、文件路径或账号。'));
    const ok=button('保存经验',null,'primary');ok.type='submit';ok.id='saveLesson';
    form.append(pack('labActions',button('取消',()=>show('library')),ok));
    form.onsubmit=e=>{
      e.preventDefault();const l={scope:s.value,enabled:entry?.enabled??true};
      for(const k of Object.keys(inputs))l[k]=inputs[k].value.trim();
      if(!l.action||!l.problem||!l.evidence)return note('请先填全问题、改法和复测结果。');
      save(d=>{if(entry)d.lessons.splice(i,1);d.lessons.unshift(l);});
    };
    body.append(form);dialog.scrollTop=0;
  }
  function confirmAction(title,summary,fn,action){
    body.replaceChildren(tag('h3',title),info(summary),pack('labActions',button('取消',()=>show('library')),button(action,fn,'primary')));
    dialog.scrollTop=0;note('');
  }
  function showLibrary(){
    const p=source.profile;
    const exportButton=button('导出经验',()=>download({name:'OysterLightLab-Experience.json',
      blob:new Blob([JSON.stringify(p,null,2)],{type:'application/json'})}),'secondary');
    exportButton.id='exportExperience';
    const imp=button('导入经验',()=>{$('experienceFile').value='';$('experienceFile').click();},'secondary');
    imp.id='importExperience';
    const add=button('添加经验',()=>edit(-1),'primary');add.id='addLesson';
    body.append(pack('labActions',exportButton,imp,add),
      info('换机时导入导出的 JSON 即可。它包含设置、个人经验与复测计数。图片、逐轮记录和账号信息留在原机。'),
      pack('labCard',check('生成时参考经验',p.enabled,(d,v)=>d.enabled=v,'useExperience'),
        check('本机记录每轮指标与复测结果',p.record,(d,v)=>d.record=v,'logTrials'),
        info('记录不含相片、文件名、原始指令、单次反馈或取样坐标。关闭记录后不会累积新的复测计数。')));
    const builtin=tag('details','', 'labCard');
    builtin.append(tag('summary','项目经验 · 低调人像的自然补光'),info(R.portrait),
      check('使用这条项目经验',p.builtin,(d,v)=>d.builtin=v,'builtinPortrait'));
    body.append(builtin);
    if(source.study)body.append(pack('labCard',
      check('使用 Yggdrasil 光感参考',p.study,(d,v)=>d.study=v,'studyPortrait'),
      pack('labBranches',...source.study.branches.map(b=>branch(b.key,true))),
      info('人像主集拟合 '+source.study.frames.toLocaleString()+' 张，其中 '+source.study.faces.toLocaleString()+' 张有面部测量，另用 '+(source.study.supplement||0)+' 张艺术人像补充面部。'),
      info('有 Apollo 标注时还可匹配 '+source.study.surfaces.background+' 类背景物体与 '+source.study.surfaces.materials+' 类室内材质。'+
        (source.study.surfaces.landscape?'本机另有 '+source.study.surfaces.landscape+' 类风景参考。':'')+'导出经验会保留此开关。')));
    body.append(tag('h3','个人经验 · '+p.lessons.length));
    if(!p.lessons.length)body.append(info('有新的观察和验证结果时，点「添加经验」。每轮优先使用相同场景的近期经验，最多六条。'));
    p.lessons.forEach((l,i)=>{
      const row=pack('labCard',check(R.scopes[l.scope]+' · '+l.problem,l.enabled,(d,v)=>d.lessons[i].enabled=v),
        tag('p',l.action),info('验证 · '+l.evidence));
      row.append(pack('labActions',button('编辑',()=>edit(i)),button('移除',()=>confirmAction('移除这条经验？',l.problem,
        ()=>save(d=>d.lessons.splice(i,1)),'移除'))));body.append(row);
    });
    body.append(tag('h3','自动复测 · '+p.patterns.length),info('复测风险消失且没有新增或残留风险时记录一次改善。改善次数超过未改善次数才会用于同场景。读数只提供线索，仍需检查视觉效果。'));
    p.patterns.forEach((item,i)=>{
      const g=R.guides[item.code];
      body.append(pack('labCard',check(R.scopes[item.scope]+' · '+g[0],item.enabled,(d,v)=>d.patterns[i].enabled=v),
        info('改善 '+item.passed+' 次 · 未改善 '+item.failed+' 次 · '+(R.activePattern(item)?'可用':'未启用')),
        tag('p',g[1])));
    });
    body.append(tag('h3','本机保存位置'),info(source.file||'当前为临时测试环境'));
  }
  $('experienceFile').onchange=async()=>{
    try{
      const f=$('experienceFile').files?.[0];if(!f)return;
      if(f.size>1000000)throw Error('请导入小于 1 MB 的经验 JSON。');
      const incoming=R.validate(JSON.parse(await f.text()));
      confirmAction('核对后替换当前经验库','将替换本机的个人经验、自动复测计数和开关。保留原测试记录。建议先导出备份。仅导入来源可信的文件。',
        ()=>save(d=>Object.assign(d,incoming),'已导入，将在下次生成时使用。'),'确认导入');
      const fragment=document.createDocumentFragment();
      fragment.append(info('使用经验 '+(incoming.enabled?'开':'关')+' · 记录测试 '+(incoming.record?'开':'关')+
        ' · 个人经验 '+incoming.lessons.length+' 条 · 复测计数 '+incoming.patterns.length+' 项'));
      for(const item of incoming.lessons)fragment.append(pack('labCard',tag('strong',R.scopes[item.scope]+' · '+item.problem),tag('p',item.action),info(item.evidence)));
      body.insertBefore(fragment,body.lastChild);
    }catch{note('文件不符合经验格式，本机内容未改变。请选用「导出经验」得到的 JSON。');}
  };
  function show(next){
    tab=next;body.replaceChildren();note('');dialog.scrollTop=0;
    for(const b of $('labTabs').children)b.setAttribute('aria-pressed',String(b.dataset.panel===tab));
    if(!source)return;
    if(tab==='history')showHistory();else if(tab==='library')showLibrary();else showCheck();
  }
  for(const b of $('labTabs').children)b.onclick=()=>{if(!busy)show(b.dataset.panel);};
  $('closeLab').onclick=()=>dialog.close();
  $('openReview').onclick=async()=>{
    if(busy||dialog.open)return;
    source=null;show('check');dialog.showModal();busy=true;
    try{source=await call('experience',{});show('check');}
    catch(e){note(e.message);}
    finally{busy=false;}
  };
  return {receive,reset,request,applyNotes};
};
