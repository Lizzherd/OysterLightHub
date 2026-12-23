'use strict';
// Background distributions from single photos and cross-light material distributions
// from fixed-camera photographs have different targets. Keep both provenance and units.
const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const Portrait=require('./portrait');
const Thor=require('./thor');
const Loki=require('./loki');
const branches=Object.fromEntries(require('../assets/yggdrasil-branches.json').map(b=>[b.key,b.name]));
const model=require('../assets/surface-model.json');
if(model.format!=='OysterLightLab/SurfaceLight/1')throw Error('Yggdrasil 背景模型版本不兼容。');
const outdoorFile=process.env.OYSTER_LANDSCAPE_MODEL||path.join(process.env.LOCALAPPDATA||
  path.join(os.homedir(),'.local','share'),'OysterLightLab','Yggdrasil','landscape-local.json');
const outdoor=localOutdoor(outdoorFile);
const summary={version:model.version,materialVersion:Loki.summary.available?Loki.summary.version:model.version,conditionalVersion:Thor.summary.version,background:Object.keys(model.background.classes).length,
  materials:Object.keys(model.materials.classes).length,landscape:Object.keys(outdoor||{}).length};
const groups={
  wall:'墙面 墙壁 墙',building:'建筑 建筑物 楼房 高楼 房屋',sky:'天空',floor:'地面 地板 地砖 路面',tree:'树木 树 棕榈树',
  ceiling:'天花板',path:'道路 人行道 小路 路径 土路',window:'窗户 窗 橱窗',grass:'草地 田野',earth:'泥地 沙地 陆地',
  door:'门',table:'桌面 桌子 书桌 茶几 台面',mountain:'山体 山 山脉 山丘',plant:'植物 盆栽',curtain:'窗帘',
  water:'水面 海面 湖面 河流 游泳池 泳池 瀑布',rock:'岩石 石头',flower:'花卉 花',
  furniture:'床 柜子 椅子 沙发 置物架 扶手椅 抽屉柜 长椅 衣柜 书架',
  railing:'栏杆 围栏 扶手',stairs:'楼梯 台阶 梯级',vehicle:'汽车 卡车 公交车 货车 摩托车 自行车 厢型车',mirror:'镜子',pillar:'柱子 塔'
};
const names=new Map(Object.entries(groups).flatMap(([key,s])=>s.split(' ').map(n=>[n,key])));
const materials={cardboard:'纸板',carpet:'地毯',ceramic:'陶瓷',clearPlastic:'透明塑料',fabric:'布料',
  foliage:'绿植',glass:'玻璃',leather:'皮革',linoleum:'油毡',marble:'抛光石材',metal:'金属',painted:'漆面或灰泥',
  paper:'纸张',plastic:'塑料',rubber:'橡胶',sponge:'海绵',tile:'瓷砖',wicker:'编织物',wood:'木材'};
function localOutdoor(file){
  // Local research mode. Never pass through arbitrary text from a local file.
  try{
    if(!fs.existsSync(file)||fs.statSync(file).size>180000)return null;
    const v=JSON.parse(fs.readFileSync(file,'utf8'));
    if(v.version!==model.version)return null;
    const classes={};
    for(const name of Object.keys(model.background.classes)){
      const cls=v.landscape?.classes?.[name];
      if(!cls||!Number.isInteger(cls.regions)||cls.regions<40)continue;
      const bands={};
      for(const key of ['relativeLuma','highlightSpan','shadowSpan','relativeRB']){
        const a=cls.bands?.[key];
        if(!Array.isArray(a)||a.length!==3||!a.every((x,i)=>Number.isFinite(x)&&Math.abs(x)<=510&&(!i||x>=a[i-1])))continue;
        bands[key]=a;
      }
      if(Object.keys(bands).length)classes[name]={regions:cls.regions,bands};
    }
    return classes;
  }catch{return null;}
}
const labelKey=n=>names.get(n.name.replace(/\s+\d+$/,''));
const compact=bands=>Object.fromEntries(Object.entries(bands).map(([k,v])=>[k,v.map(x=>Math.round(x*10)/10)]));
const outdoorClasses=new Set(['water','sky','mountain','grass','earth','tree','rock']);
const indoorClasses=new Set(['ceiling','furniture','curtain']);
function guidance(img,annotations,scope){
  if(!Array.isArray(annotations?.regions))return null;
  const safe=annotations.regions.filter(n=>!n.review&&n.coverage>=.09&&n.kind!=='person'&&
    (n.corrected||n.confidence>=.56)).sort((a,b)=>Number(b.corrected)-Number(a.corrected)||b.coverage-a.coverage);
  const people=annotations.regions.some(n=>n.kind==='person'&&!n.review&&(n.corrected||n.confidence>=.56)&&n.coverage>=1.8);
  const keys=new Set(safe.filter(n=>!n.parent).map(labelKey).filter(Boolean));
  const outside=!annotations.regions.some(n=>n.kind==='person')&&[...keys].filter(k=>outdoorClasses.has(k)).length>=2&&
    ![...keys].some(k=>indoorClasses.has(k));
  // A neutral close-up cannot establish a room. Require two different
  // structural or furnishing cues. Never infer a room from a material alone.
  const roomKeys=new Set(safe.filter(n=>!n.parent&&n.kind==='scene'&&n.coverage>=1)
    .map(labelKey).filter(Boolean));
  const room=[...roomKeys].some(k=>indoorClasses.has(k)&&
    [...roomKeys].some(j=>j!==k&&['wall','floor','ceiling'].includes(j)))&&
    ![...keys].some(k=>outdoorClasses.has(k)||['path','building','vehicle'].includes(k));
  const byId=new Map(safe.map(n=>[n.id,n]));
  const out=[],mats=[],seen=new Set(),used=new Set();
  const scene=Portrait.observe(img)?.scene;
  const context=people&&scene?Thor.prepare(img,scene,annotations):null;
  for(const n of safe){
    const k=labelKey(n);
    if(k&&!n.parent&&!seen.has(k)&&out.length<6){
      const landscape=outside&&outdoor?.[k];
      const cls=landscape||(people||scope==='portrait'?model.background.classes[k]:null);
      if(cls){
        const detail=!landscape&&context?Thor.inspect(context,k):null;
        const conditional=detail?.basis==='conditional';
        const bands=compact(detail?.bands||cls.bands);
        if(!people)delete bands.vsPerson;
        out.push({id:n.id,name:n.name,basis:landscape?'本机风景':conditional?'画面与背景':'人像背景',
          ...(conditional?{conditionalVersion:detail.version}:{}),regions:detail?.regions??cls.regions,bands});
        seen.add(k);
      }
    }
    if(n.material?.length===1&&mats.length<5){
      const key=n.material[0],cls=Object.hasOwn(model.materials.classes,key)&&model.materials.classes[key];
      if(!cls||used.has(key))continue;
      used.add(key);
      const owner=n.parent?byId.get(n.parent):n;
      const roomSurface=room&&n.coverage<80&&owner?.kind==='scene'&&
        (!n.parent||n.kind==='surface')&&owner.coverage<80&&
        (n.corrected||n.confidence>=.65);
      const detail=roomSurface?Loki.inspect(scene,key,n.luma):null;
      const conditioned=detail?.basis==='conditional';
      mats.push({id:n.id,name:n.name,material:materials[key],scenes:cls.regions,
        version:conditioned?detail.version:model.version,basis:conditioned?'室内区域':'材质类别',
        directions:conditioned?20:25,bands:compact(conditioned?detail.bands:cls.bands)});
    }
  }
  if(!out.length&&!mats.length)return null;
  const notes=[];
  if(out.length)notes.push('背景按类型统计。relativeLuma 和 relativeRB 是相对全图的明度差和红蓝差，highlightSpan 与 shadowSpan 是亮、暗侧跨度，vsPerson 是相对人物的明度差。保留原片空间层次和接触影。');
  if(out.some(o=>o.conditionalVersion===Thor.summary.version))notes.push('Thor 结合背景类别和画面构图估计范围。栏杆、岩石等样本较少，需先核对原片反光与遮挡。');
  if(Thor.summary.treeVersion&&out.some(o=>o.conditionalVersion===Thor.summary.treeVersion))notes.push('Thor 树木试用版根据 Apollo 标注的树冠位置估计明暗范围。请核对树叶间透出的天空和前景遮挡，保留原有透光层次。');
  if(mats.some(m=>m.directions===20))notes.push('Loki 用可信室内区域的当前亮度估计另外 20 个光位下的响应。测试仅覆盖一栋建筑，少见材质应先核对原片。其他区域采用 25 个光位的同类材质统计。');
  if(mats.length)notes.push('材质来自固定机位的室内实拍。directionRange 是换光位后的相对亮度变化范围，directionRangeTail 观察变化大的位置。temporaryBrightPercent 表示偶尔变亮的面积比例，不能当作画笔流量或蒙版面积。');
  if(mats.some(m=>/玻璃|金属|瓷砖|抛光/.test(m.material)))notes.push('先根据光源、相机与切面核对反射位置。窄亮斑只落在对应切面，玻璃应看得见后景，金属高光在转折处中断。');
  if(mats.some(m=>/布料|皮革|编织物/.test(m.material)))notes.push('沿褶皱检查明暗走向，保留缝隙投影。观察已有亮斑再判断是否为光面织物。');
  const versions={};
  if(out.length)versions.Thor=[...new Set(out.map(r=>r.conditionalVersion||model.version))];
  if(mats.length)versions.Loki=[...new Set(mats.map(r=>r.version))];
  return {version:model.version,versions,modules:[...(out.length?[branches.background]:[]),...(mats.length?[branches.materials]:[])],
    background:out,materials:mats,notes,
    interpretation:'编号对应 Apollo。bands 是训练分布的 P25、P50、P75，明度用 0–255 显示值，百分比另标。原片与布光要求优先。样本不能决定曝光补偿、遮挡、空间距离或实际反射系数。'};
}
module.exports={summary,guidance,localOutdoor};
