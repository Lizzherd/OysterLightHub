'use strict';

// Apollo's editable names and materials do not mutate the original atlas.
// Use a private node list for local measurements. Never rewrite the masks,
// the unedited view, the scene guidance or the geometry used by the model.
function forPortrait(img,summary,request){
  const map=img?.apollo;
  if(!summary||!map?.sifFace||!map.data||!Array.isArray(map.nodes))return img;
  const geometryOnly=()=>({...img,apollo:{sifFace:map.sifFace}});
  if(request?.signature&&request.signature!==map.signature)return geometryOnly();
  const raw=request?.edits||{};
  const changes=new Map();
  if(Array.isArray(summary.regions))for(const r of summary.regions){
    if(!r?.corrected)continue;
    if(!Number.isInteger(r.id)||changes.has(r.id))return geometryOnly();
    changes.set(r.id,r);
  }
  // Summaries are truncated to 96 regions. Additional edits can still be
  // reconciled with the original atlas when the source signature matches.
  for(const key of Object.keys(raw)){
    if(!raw[key]||changes.has(Number(key)))continue;
    if(!request.signature||!/^\d+$/.test(key)||String(Number(key))!==key)return geometryOnly();
    changes.set(Number(key),null);
  }
  if(!changes.size)return img;
  const nodes=map.nodes.slice();
  for(const [id,r] of changes){
    const n=nodes[id-1],edit=raw[id];
    if(!n||n.id!==id)return geometryOnly();
    const same=k=>r[k]===undefined||JSON.stringify(n[k])===JSON.stringify(r[k]);
    const mismatch=r&&(!same('kind')||!same('parent')||!same('box')||!same('anchor'));
    const value=r?.name??edit?.name??n.name??n.label;
    const name=typeof value==='string'?value.trim():'';
    const label=name===n.name?n.label:name;
    let material;
    if(Number.isInteger(edit?.material)){
      if(Array.isArray(map.materials))material=map.materials.find(m=>m?.id===edit.material)?.key;
      if(edit.material===0)material='unknown';
    }else if(!edit&&r?.material?.length===1)material=r.material[0];
    // A custom display name can be meaningful to the artist but isn't a
    // reliable new semantic category. Accept exact supported labels only.
    const role=n.kind==='part'&&(['面部','鼻子'].includes(label)?'skin':label==='头发'?'hair':null);
    const unclearMaterial=Number.isInteger(edit?.material)&&!material;
    const contradiction=material&&material!=='unknown'&&
      (role?material!==role:['scene','surface'].includes(n.kind)&&['skin','hair'].includes(material));
    const unknown=(n.kind==='person'&&label!=='人物')||(n.kind==='surface'&&label!==n.label);
    const skip=!!(mismatch||unclearMaterial||contradiction||unknown);
    nodes[id-1]={...n,label:skip?'':label,needsReview:skip||!!(r?.review??n.needsReview),
      ...(skip&&n.kind==='surface'?{kind:'detail'}:{})};
  }
  return {...img,apollo:{...map,nodes}};
}

module.exports={forPortrait};
