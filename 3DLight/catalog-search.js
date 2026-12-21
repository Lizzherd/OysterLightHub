// The picker, HTTP and MCP expose the same shapes, dimensions and stable model IDs.
(function(root,factory){
  if(typeof module==='object')module.exports=factory(require('./light'),require('./optics'));
  else root.OysterCatalogSearch=factory(root.OysterLight,root.OysterOptics);
})(globalThis,function(M,O){
  'use strict';
  const {products,profiles,shapes}=M.equipment;
  const groupNames={Godox:'神牛',broncolor:'布朗',Elinchrom:'爱玲珑'};
  const brand=p=>groupNames[p.manufacturer]||p.manufacturer;
  const normalize=s=>s.normalize('NFKC').toLowerCase().replace(/[＊*×✕]/g,'x')
    .replace(/厘米|cm|φ|ø|直径|[—_\- ]/g,'');
  const sizeKey=p=>p.sizeCm?(p.heightCm?p.sizeCm+'×'+p.heightCm:shapes[p.shape]?.measurement==='side'?p.sizeCm+'×'+p.sizeCm:String(p.sizeCm)):'';
  const sizeLabel=p=>O.dimensions(p)?.label || (p.angleRange?p.angleRange.join('–')+'°':p.angleDeg?p.angleDeg+'°':
    p.lengthCm?p.lengthCm+' cm':p.cct?p.cct.join('–')+' K':p.variant);
  const names=Object.keys(shapes);
  function validProfile(key) {
    if(!Object.hasOwn(profiles,key))throw new TypeError('光源类型无效');
    return profiles[key];
  }
  function available(lightType) {
    const ids=validProfile(lightType).models;
    const unique=Array.from(new Set(ids.map(id=>products[id].shape).filter(Boolean)));
    return unique.sort((a,b)=>lightType==='studio_fill'?(a==='focus'?-1:b==='focus'?1:names.indexOf(a)-names.indexOf(b)):names.indexOf(a)-names.indexOf(b));
  }
  function sortSize(a,b) {
    const p=products[a],q=products[b];
    return (p.sizeCm??1e5)-(q.sizeCm??1e5)||(p.heightCm??0)-(q.heightCm??0);
  }
  function indexText(p) {
    const native=sizeKey(p), flipped=p.heightCm?p.heightCm+'×'+p.sizeCm:'';
    return normalize([p.id,p.modelName,p.manufacturer,brand(p),p.variant,shapes[p.shape]?.name??'',p.grid?'格栅蜂巢':'',
      native,flipped,sizeLabel(p),p.angleDeg??'',p.angleRange?.join('~')??'',p.lengthCm??''].join('|'));
  }
  const index=Object.fromEntries(Object.entries(products).map(([id,p])=>[id,indexText(p)]));
  function find({lightType,shape='',query='',size=''}={}) {
    const all=lightType?validProfile(lightType).models:Object.keys(products);
    if(shape&&!Object.hasOwn(shapes,shape))throw new TypeError('设备形状无效');
    if(typeof query!=='string'||query.length>120)throw new TypeError('搜索词长度需要在 120 字符以内');
    const filters=normalize(query.trim().replace(/\s*([xX×*])\s*/g,'x').replace(/\s+/g,'|')).split('|').filter(Boolean);
    const ids=all.filter(id=>{
      const p=products[id];
      return (!shape||shape===p.shape)&&(!size||normalize(sizeKey(p))===normalize(String(size)))&&filters.every(q=>index[id].includes(q));
    });
    if(shape)ids.sort(sortSize);
    return ids;
  }
  function sizes(ids) {
    const groups=new Map();
    for(const id of ids.slice().sort(sortSize)){
      const k=sizeKey(products[id]);
      if(!k)continue;
      if(!groups.has(k))groups.set(k,[]);
      groups.get(k).push(id);
    }
    return Array.from(groups,([size,models])=>({size,models}));
  }
  function summary(ids) {
    return ids.map(id=>{
      const p=products[id];
      return {id,modelName:p.modelName,shape:p.shape,manufacturer:p.manufacturer,variant:p.variant,
        dimensions:O.dimensions(p),angleDeg:p.angleDeg,angleRange:p.angleRange,lengthCm:p.lengthCm};
    });
  }
  function categories(lightType) {
    return available(lightType).map(shape=>{
      const ids=find({lightType,shape}),info=shapes[shape];
      return {shape,name:info.name,measurement:info.measurement,modelCount:ids.length,
        sizesCm:sizes(ids).map(group=>group.size)};
    });
  }
  return {brand,available,sizeKey,sizeLabel,find,sizes,summary,categories};
});
