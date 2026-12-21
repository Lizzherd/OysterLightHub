(function(root){
  'use strict';
  const M=root.OysterLight,C=M.cinema,$=id=>document.getElementById(id);
  const paths={
    '自然天光':'M2 17h20M5 21h14M6.5 17a5.5 5.5 0 0 1 11 0M12 3v4M3 8l2.5 2.5M21 8l-2.5 2.5',
    '人像布光':'M8 21H5c0-4 2-6 7-6s7 2 7 6h-3M16 8.5a4 4 0 1 1-8 0 4 4 0 1 1 8 0M19 2v5M16.5 4.5h5',
    '室内实景光':'M7 4h10l4 10H3ZM12 14v7M8 21h8M18 14v4',
    '城市夜光':'M3 21V9h6v12M9 21V4h7v17M16 12h5v9M2 21h20M12 8h1M12 12h1M12 16h1M6 13v2M20 3l2 2-2 2-2-2z',
    '光影造型':'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 3v18m0-5 8-8m-8 4 6-6m-6 2 4-4m-4 16 9-9m-5 9 4-4',
    '空气与水光':'M5 12a4 4 0 0 1 1-7.9A5 5 0 0 1 15 6a3.5 3.5 0 1 1 3 6H8M2 16q2 2 5 0t5 0 5 0 5 0M2 20q2 2 5 0t5 0 5 0 5 0',
    '特殊光源':'M10 5q1 7 8 8-7 1-8 8-1-7-8-8 7-1 8-8ZM19 2v6m-3-3h6M19 17v5m-2.5-2.5h5'
  };
  function el(tag,cls,txt){
    const n=document.createElement(tag);
    if(cls)n.className=cls;
    if(txt!==undefined)n.textContent=txt;
    return n;
  }
  function button(title){
    const b=el('button');b.type='button';b.title=title;b.setAttribute('aria-label',title);return b;
  }
  function link(title,url){
    const a=el('a',null,title+' ↗');a.href=url;a.target='_blank';a.rel='noreferrer noopener';return a;
  }
  function photo(s,img,lazy=true){
    const n=el('img');n.alt='《'+img.film+'》 · '+img.observe;
    if(lazy)n.loading='lazy';
    n.decoding='async';root.OysterMedia.load(n,s.folder+img.file,img.previewColors);return n;
  }
  function create(change){
    const area=$('scroller'),film=$('cinemaDrawer'),search=$('filmSearch'),box=$('filmChosen');
    const modal=$('filmDetail'),groups=new Map(),rows=new Map();
    let current=C.none,activeGroup='',slide=0;
    const gBottom=node=>node.getBoundingClientRect().bottom;
    function bringToTop(node,margin=4){
      if(!area.contains(node)||!node.offsetHeight)return;
      area.scrollTop+=node.getBoundingClientRect().top-area.getBoundingClientRect().top-margin;
    }
    for(const b of document.querySelectorAll('.drawer-toggle')){
      const body=$(b.getAttribute('aria-controls'));
      b.onclick=()=>{
        const show=body.hidden;
        body.hidden=!show;b.setAttribute('aria-expanded',String(show));
        if(show&&area.contains(b)&&body.getBoundingClientRect().bottom>area.getBoundingClientRect().bottom)
          bringToTop(b.closest('.drawer'));
      };
    }
    function showAnalysis(item) {
      const lighting=item.lighting, quality=lighting.lightQuality;
      const text=$('filmText');
      const row=(parent,label,description)=>{
        const p=el('p');p.append(el('b',null,label),document.createTextNode(description));parent.append(p);
      };
      text.replaceChildren();
      row(text,'光色',lighting.colorTemperature);
      row(text,'方向',lighting.direction);
      if(quality)row(text,'光质',quality.classification+' · '+quality.apparentSource);
      row(text,'阴影',lighting.shadow);
      if(quality){
        const details=el('details','film-analysis');
        const summary=el('summary',null,'查看 JSON 中的绘光细节');
        details.append(summary);
        for(const [key,label] of [['keyToFill','主辅光'],['falloff','衰减'],['occlusion','遮挡'],['surfaceResponse','材质'],['highlightRollOff','高光'],['reflectionsAndLimits','边界'],['visualCheck','复核']]){
          row(details,label,lighting[key]);
        }
        text.append(details);
      }else row(text,'边界',lighting.reflectionsAndLimits);
      text.append(el('div',null,'只参考照明。以手动灯光参数为准，保留原片内容、材质和固有色。'));
    }
    function showSlide(index){
      const item=C.find(current);if(!item)return;
      const refs=item.references;
      slide=(index+refs.length)%refs.length;
      const ref=refs[slide];
      const fallback=()=>{$('filmNote').textContent='本地缺少剧照，目前显示光色示意。可打开下方来源查看。';};
      root.OysterMedia.load($('filmFull'),item.folder+ref.file,ref.previewColors,fallback);
      $('filmFull').alt=ref.film+' · '+ref.observe;
      $('filmDetailTitle').textContent=item.name+' · 光感参考';
      $('filmTitle').textContent='《'+ref.film+'》 '+ref.year;
      $('filmIndex').textContent=(slide+1)+' / '+refs.length;
      $('filmNote').textContent='观察'+ref.observe+'。';
      if($('filmFull').dataset.fallback)fallback();
      $('filmThumbs').replaceChildren(...refs.map((r,i)=>{
        const b=button(r.film+' · '+r.observe);b.append(photo(item,r,false));b.setAttribute('aria-pressed',i===slide);
        b.onclick=()=>{showSlide(i);$('filmThumbs').children[i].focus({preventScroll:true});};return b;
      }));
      if(!modal.open||$('filmText').dataset.style!==item.name){
        showAnalysis(item);
        $('filmText').dataset.style=item.name;
      }
      const links=$('filmLinks');links.replaceChildren(link('电影画面 · FilmGrab',ref.gallery),link('摄影资料',item.reading));
      if(ref.awardUrl)links.append(link(ref.academyCinematography+' 奥斯卡摄影奖',ref.awardUrl));
      if(!modal.open){modal.showModal();modal.scrollTop=0;}
    }
    $('closeFilm').onclick=()=>modal.close();
    modal.addEventListener('keydown',e=>{
      if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();showSlide(slide+(e.key==='ArrowLeft'?-1:1));}
    });
    function selected(){
      const s=C.find(current);
      box.hidden=!s;box.replaceChildren();
      if(modal.open){if(s)showSlide(0);else modal.close();}
      $('filmSummary').textContent=s?s.name:'无';
      if(!s)return;
      const h=el('div','row');
      const read=button('查看四张电影参考图和照明说明');
      read.textContent='查看光感 ↗';read.onclick=()=>showSlide(0);
      h.append(el('b',null,s.name),read);
      const strip=el('div','film-preview');
      s.references.forEach((r,i)=>{
        const b=button('《'+r.film+'》 · '+r.observe);
        b.append(photo(s,r,false));b.onclick=()=>showSlide(i);strip.append(b);
      });
      box.append(h,strip,el('p',null,s.lighting.colorTemperature));
    }
    const normalized=str=>str.normalize('NFKC').toLowerCase().replace(/[\s·《》:：.]/g,'');
    function populate(g){
      if(g.list.childElementCount)return;
      for(const item of g.items){
        const ref=item.references[0],label=el('label','film-option');
        const info=el('span');
        info.append(el('b',null,item.name),el('small',null,'《'+ref.film+'》'));
        const radio=el('input');radio.type='radio';radio.name='filmStyle';radio.value=item.name;
        radio.checked=current===item.name;
        radio.setAttribute('aria-label',item.name+' · '+ref.film);
        label.title=item.name+' · '+ref.film+'\n'+item.lighting.direction;
        label.append(photo(item,ref),info,radio);g.list.append(label);
        rows.set(item.name,{radio,label,match:normalized([item.name,item.group,...item.references.flatMap(r=>[r.film,r.originalTitle]),...Object.values(item.lighting).flatMap(v=>typeof v==='string'?[v]:Object.values(v)),...item.references.map(r=>r.observe)].join('|'))});
      }
    }
    function filter(){
      const q=normalized(search.value);let matches=0;
      for(const [k,g] of groups){
        const show=q!==''||activeGroup===k;
        if(show)populate(g);
        let count=g.items.length;
        if(g.list.childElementCount){
          count=0;
          for(const item of g.items){
            const row=rows.get(item.name);
            row.label.hidden=!!q&&!row.match.includes(q);
            if(!row.label.hidden)count++;
          }
        }
        g.shell.hidden=!count;matches+=count;
        g.list.hidden=!show;
        g.toggle.setAttribute('aria-expanded',String(show));
        const has=g.items.some(s=>s.name===current);
        g.shell.classList.toggle('picked',has);
        g.count.textContent=has&&!q?current+' · '+count:String(count);
        if(show){
          g.list.scrollTop=0;
          if(has&&!q){
            const row=rows.get(current).label;
            g.list.scrollTop=Math.max(0,row.offsetTop-g.list.clientHeight/2+row.offsetHeight/2);
          }
        }
      }
      $('filmEmpty').hidden=!!matches;
    }
    for(const [i,key] of C.groups.entries()){
      const shell=el('section','film-group'),toggle=el('button','film-toggle'),count=el('span','film-count');
      const items=C.styles.filter(row=>row.group===key),list=el('div','film-list');
      list.id='filmGroup'+i;list.hidden=true;
      toggle.type='button';toggle.setAttribute('aria-expanded','false');toggle.setAttribute('aria-controls',list.id);
      toggle.dataset.group=key;
      const logo=el('i','film-logo icon-'+i);
      logo.innerHTML=`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
      toggle.append(logo,el('span',null,key),count);
      toggle.onclick=()=>{
        if(search.value)search.value='';
        activeGroup=activeGroup===key?'':key;
        filter();
        if(activeGroup&&gBottom(shell)>gBottom(area))bringToTop(shell,5);
      };
      shell.append(toggle,list);$('filmGroups').append(shell);
      groups.set(key,{shell,toggle,list,count,items});
    }
    search.oninput=()=>{activeGroup='';filter();};
    search.onkeydown=e=>{
      if(e.key==='Escape'){search.value='';filter();search.blur();}
    };
    const none=document.querySelector('.film-none input');
    $('filmOptions').addEventListener('change',e=>{
      if(e.target.name!=='filmStyle'||!e.target.checked)return;
      const name=e.target.value;
      const fromSearch=!!search.value;
      if(fromSearch){search.value='';activeGroup=C.find(name)?.group??'';}
      change({op:'patch',patch:{cinematicStyle:name}});
      if(fromSearch)filter();
      bringToTop(film);
    });
    search.placeholder='搜索 '+C.styles.length+' 种光感或片名';
    filter();selected();
    return function update(s){
      $('lightSummary').textContent=s.lights.length+' 盏';
      const n=M.effectKeys.filter(k=>s[k].enabled).length+Number(s.darken)+Number(s.lossless)+Number(s.renderMode!=='无');
      $('effectSummary').textContent=n?'已开启 '+n+' 项':'未开启';
      if(current===s.cinematicStyle)return;
      current=s.cinematicStyle;
      if(current===C.none)none.checked=true;
      else{
        const g=groups.get(C.find(current).group);
        populate(g);rows.get(current).radio.checked=true;
      }
      selected();filter();
    };
  }
  root.OysterDrawers={create};
})(globalThis);
