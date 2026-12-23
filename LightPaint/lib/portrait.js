'use strict';
// Local inference only. The model contains numeric trees and aggregates, never reference pixels.
const weights=require('../assets/portrait-model.json');
const branches=require('../assets/yggdrasil-branches.json');
const Odin=require('./odin'),Sif=require('./sif');
if(weights.format!=='OysterLightLab/PortraitLight/1')throw Error('人像光感模型版本不兼容。');
const grid=48;
function q(a,n){
  const s=a.slice().sort((x,y)=>x-y);
  return s[Math.floor((s.length-1)*n/100)];
}
function observe({width,height,data}){
  if(Math.min(width,height)<grid)return null;
  const all=[],center=[],border=[],top=[],bottom=[],left=[],right=[],red=[],sat=[],diff=[];
  for(let y=0;y<grid;y++)for(let x=0;x<grid;x++){
    const i=4*(Math.floor((2*y+1)*height/(grid*2))*width+Math.floor((2*x+1)*width/(grid*2)));
    if(data[i+3]!==255)return null;
    const r=data[i],g=data[i+1],b=data[i+2],v=Math.floor(.2126*r+.7152*g+.0722*b+.5);
    if(x)diff.push(Math.abs(v-all.at(-1)));
    if(y)diff.push(Math.abs(v-all[all.length-grid]));
    all.push(v);red.push(r-b);sat.push(Math.max(r,g,b)-Math.min(r,g,b));
    if(x>=12&&x<36&&y>=12&&y<36)center.push(v);
    if(x<8||x>=40||y<8||y>=40)border.push(v);
    if(y<16)top.push(v);
    if(y>=32)bottom.push(v);
    if(x<16)left.push(v);
    if(x>=32)right.push(v);
  }
  const scene=[...[5,25,50,75,95,99].map(n=>q(all,n)),q(center,50),q(border,50),
    q(top,50)-q(bottom,50),Math.abs(q(left,50)-q(right,50)),q(red,50),q(sat,50),q(sat,90),q(red,90)-q(red,10)];
  const hi=q(all,80),lo=q(all,20);
  const field=[q(all,99.5)-q(all,90),Math.round(all.filter(a=>a>=240).length*100000/all.length)/1000,
    q(red.filter((_,i)=>all[i]>=hi),50)-q(red.filter((_,i)=>all[i]<=lo),50),
    q(sat.filter((_,i)=>all[i]<=lo),50),Math.abs(q(left,90)-q(right,90)),q(top,90)-q(bottom,90),q(diff,80)];
  return {scene,field};
}
function leaf(tree,scene){
  let n=tree[0];
  while(Array.isArray(n)&&n.length===4)n=tree[scene[n[0]]<=n[1]?n[2]:n[3]];
  return n;
}
function predict(branch,scene){
  if(scene.length!==weights.features.length||!scene.every(Number.isFinite))
    throw Error('光感模型需要完整的画面测量值。');
  if(branch.kind==='histogram'){
    return Object.fromEntries(branch.targets.map((name,i)=>{
      if(!branch.conditional.includes(name))return [name,branch.baseline[i].slice()];
      const [min,max]=branch.limits[i];
      const [lo,mid,hi]=branch.models[i].map(({base,trees})=>
        Math.min(max,Math.max(min,base+trees.reduce((sum,tree)=>sum+leaf(tree,scene),0))));
      // Independently estimated quantiles can cross. Preserve the selected median.
      return [name,[Math.min(lo,mid),mid,Math.max(hi,mid)]];
    }));
  }
  const sums=Array(branch.targets.length*3).fill(0);
  for(const tree of branch.trees){
    leaf(tree,scene).forEach((v,j)=>sums[j]+=v);
  }
  return Object.fromEntries(branch.targets.map((name,i)=>[name,
    branch.conditional.includes(name)?sums.slice(i*3,i*3+3).map(v=>v/branch.trees.length):branch.baseline[i].slice()]));
}
const summary={name:'Yggdrasil',odinVersion:Odin.summary.version,sifVersion:Sif.version,modules:branches.filter(b=>b.key==='field'||b.key==='light').map(b=>b.name),version:weights.version,frames:weights.field.count,faces:weights.light.count,supplement:weights.light.supplementCount||0};
// Observational examples supply conditional checks, never inferred physical parameters.
// Match only the requested setting and active lamps. Keep all reference text and pixels local.
function practice(message,rig){
  const lamps=(rig?.lights||[]).filter(l=>l.active!==false&&l.intensity!==0);
  const cue=[message,...lamps.flatMap(l=>[l.name,l.relight?.subject])].join(' ');
  const out=[];
  if(/逆光|轮廓|侧后|发梢|发丝|rim light|backlit/i.test(cue)||
      lamps.some(l=>l.horizontalAngle>100&&l.horizontalAngle<260))
    out.push('侧后光先找头发、织物或金属上朝向光源的窄面。用鼻影、刘海和道具核对遮挡，边光在实体后断开。脸暗时另查是否有反射面，避免沿整个轮廓描白。');
  if(/夜景|霓虹|街灯|城市夜|夜拍|夜色|neon|streetlight/i.test(cue))
    out.push('夜景区分画面内灯具、照亮边缘的光与面部补光。先保住灯具周围的色彩衰减，补光只托眼下和颈侧暗面，检查环境色能否留在未照到的一侧。');
  if(/阴天|林间|树林|树荫|草地|外景|户外|overcast|forest/i.test(cue))
    out.push('户外先看天空给出的漫射底光，观察草地和树叶的反射。若另有带色逆光，将暖色限制在能被它照到的发丝或衣缘。保留触地阴影和树荫结构。');
  if(/白棚|浅色背景|高调人像|白背景|high.key|white studio/i.test(cue))
    out.push('白棚先检查浅衣与背景的边界，在衣褶和下颌下保留明度差。主光稍高时，弱补光只降低阴影反差。分开处理背景曝光与皮肤亮度。');
  if(/薄雾|烟雾|雾气|烟幕|fog|haze/i.test(cue)||rig?.fog?.enabled)
    out.push('体积光要沿光路衰减，经过实物时中断。单独处理后景雾层、发缘透光与金属反射，避免让雾的亮度覆盖面颊、瞳孔和近景黑位。');
  return out.slice(0,3);
}
function guidance(img,message='',rig=null,useGeometry=true){
  const measured=observe(img);
  if(!measured)return null;
  const {scene,field}=measured;
  if(scene[4]-scene[0]<25||scene.filter((v,i)=>v<weights.bounds[0][i]||v>weights.bounds[1][i]).length>4)return null;
  const ref=predict(weights.field,scene),light=predict(weights.light,scene);
  const observed=Object.fromEntries(weights.field.targets.map((key,i)=>[key,field[i]]));
  const notes=[];
  if(observed.brightPercent>Math.max(.2,ref.brightPercent[1])||scene[5]>=244)
    notes.push('已有高亮。沿白纱、金属、浅发等保留原有分缝，增亮蒙版先衰减高亮区。检查三通道同时逼近 250 的面积。');
  if(observed.localContrast>ref.localContrast[2])
    notes.push('画面内已有丰富的明暗交界。主光沿转折柔铺，有光源依据才局部添轮廓，避免全边提亮。');
  else if(observed.localContrast<ref.localContrast[0])
    notes.push('局部明暗变化较小。用一个主要方向建立层次，接触处留暗，前景与背景分别处理。雾景保留空气感。');
  if(Math.abs(observed.warmSplit)>=18||scene[13]>=65)
    notes.push('已有明显冷暖分区。对照实际光源保留有色阴影和相邻物体的反射，肤色不跟随背景整体染色。');
  else if(ref.shadowChroma[1]>=14)
    notes.push('阴影通常带环境色。先从附近背景取微弱反光，避免用纯白统一拉亮发丝、皮肤和衣物。');
  if(observed.sideHighlights>ref.sideHighlights[2]||Math.abs(observed.verticalHighlights)>55)
    notes.push('亮部集中在一侧或一端。沿已有亮暗分区核对遮挡，用小范围反光分离暗侧，不要对称补平。');
  const stat=weights.sideEvidence?.directionAgreement;
  if(stat?.measured>=100&&stat.true<=stat.measured*.9)
    notes.push('训练集中 '+stat.measured+' 张左右差异明显的照片里，有 '+(stat.measured-stat.true)+' 张的亮颊和较亮的头侧区域分居两边。头侧可能包含背景、头发或道具。先看鼻影、眼窝和投影方向，再与灯位核对。');
  notes.push('用双颊明暗差检查立体感。眼窝和刘海影随主光衰减，颈侧接续回光，优先让发缘或衣料切面与背景分开。');
  const range=(v,d=0)=>[v[0],v[2]].map(x=>Number(x.toFixed(d)));
  const bands=[
    ['极亮区域亮度跨度 P99.5 − P90','highlightSpan'],
    ['亮部面积占比 %（亮度 ≥ 240）','brightPercent',2],['亮部与暗部的红蓝差变化','warmSplit'],
    ['暗部通道极差','shadowChroma'],['左右亮部差值','sideHighlights'],
    ['上部与下部亮度 P90 之差','verticalHighlights'],['相邻网格亮度差 P80','localContrast']
  ].map(([label,key,d=0])=>({key,label,observed:observed[key],reference:range(ref[key],d)}));
  const faceReferences=[
    ['双颊亮度差的绝对值','cheekGap'],['头侧亮部与两侧亮度中值的差','edgeRange'],
    ['面颊与头侧的相对冷暖差（R−B）','faceWarmth'],['面颊与头侧的相对明度差','faceSeparation'],
    ['亮侧面颊到 255 的余量','cheekReserve']
  ].map(([label,key])=>({label,reference:range(light[key]),basis:weights.light.conditional.includes(key)?'相似画面':'全部训练人像'}));
  const general={...summary,notes,bands,faceReferences,practice:practice(message,rig),
    cheekDifference:range(light.cheekGap),edgeRange:range(light.edgeRange),
    interpretation:'区间是样本分布的中间一半估计。只有 observed 是当前图的全图测量。面部数据只作弱参考，没有测量当前人脸。亮度按 0–255 显示值，差值可带符号，百分比另标。结合遮挡、肤色、真实受光和灯位判断，切勿为了匹配区间改变人物曝光。'};
  const out=useGeometry&&img.apollo?.sifFace?Sif.inspect(img,img.apollo.sifFace,general)||general:general;
  const odin=Odin.inspect(img);
  if(odin){
    out.odin=odin;
    // Population ranges remain broad. A dense-vs-sparse discrepancy is
    // a sampling caveat, never a diagnosis that exposure is wrong.
    const d=odin.bands.brightPercent;
    if(observed.brightPercent>d[2]+.25){
      notes.push('两套网格对高光面积的估计有差异。放大核对小光源、金属与反光饰品，保留原有小面积亮点。');
    }
  }
  out.versions={Odin:[odin?.version||weights.version],Sif:[out.sif?.version||weights.version]};
  return out;
}
module.exports={observe,predict,guidance,summary};
