'use strict';
// The same sampler runs during offline fitting and in LightPaint. Coordinates
// are transient preview pixels. No face coordinates or RGB samples are stored.
const version='1.3.0',protocol='OysterLightLab/SifFeatures/1';
const targets=['cheekGap','eyeContrast','edgeRange','sideDifference','faceWarmth',
  'edgeColorDifference','faceSeparation','cheekReserve'];
const basic=['outside10','outside50','outside90','outsideRB','outsideChroma','outsideRange',
  'faceScale','boxRatio','eyeRatio','roll','yaw','mouthRatio','noseRatio','faceX','faceY'];
const measures=['median','upper','range','rb','chroma','rbRange'];
const near=['nose','brow','chin','cap','chest','temple','lower','shoulder','flank','outer'];
const differences=['temple','lower','shoulder','flank','outer'];
const names=[...basic,...near.flatMap(k=>measures.map(s=>k+'.'+s)),
  ...differences.flatMap(k=>['delta','topDelta','rbDelta'].map(s=>k+'.'+s)),
  'centralLight','centralWarm','centralSpread','centralFlank','centralFlankRB',
  'outerPeak','flankPeak','flankTop','centerChest','centerBrow','centerCap','outerSplit'];
const length=names.length;

function geometry(img,face){
  if(!img||!face||face.width!==img.width||face.height!==img.height)return null;
  const {width,height}=img,{x,y,w,h,score,points}=face;
  if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||Math.min(width,height)<128||
      Math.max(width,height)>2.23*Math.min(width,height)||![x,y,w,h,score].every(Number.isFinite)||
      score<.78||score>1||w<Math.max(36,.06*Math.min(width,height))||h<=0||
      x<-.035*width||x+w>1.035*width||y<-.05*height||y+h>1.035*height||
      !Array.isArray(points)||points.length!==5||
      points.some(p=>!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite)||
        p[0]<0||p[0]>=width||p[1]<0||p[1]>=height||
        p[0]<x-.15*w||p[0]>x+1.15*w||p[1]<y-.1*h||p[1]>y+1.1*h))return null;
  const [a,b,n,c,d]=points,dx=b[0]-a[0],dy=b[1]-a[1],gap=Math.hypot(dx,dy);
  if(gap<14||gap/w<=.27||gap/w>=.70||dx<=0||Math.abs(dy/gap)>.72)return null;
  const ux=dx/gap,uy=dy/gap,mx=(a[0]+b[0])*.5,my=(a[1]+b[1])*.5;
  const span=(((c[1]+d[1])*.5-my)*ux-((c[0]+d[0])*.5-mx)*uy);
  const yaw=((n[0]-mx)*ux+(n[1]-my)*uy)/gap;
  const nose=((n[1]-my)*ux-(n[0]-mx)*uy)/span;
  if(Math.abs(yaw)>.4||span/gap<=.56||span/gap>=1.55||nose<=0||nose>=1.15||
      (d[0]-c[0])*ux+(d[1]-c[1])*uy<=.15*gap)return null;
  // Local frame: X follows the eyes, Y points towards the mouth.
  const circles=[],guard=Math.max(2,.10*gap);
  const exclude=(u,v,r)=>circles.push([u,v,(Math.max(2,r)+guard)**2]);
  for(const sign of [-1,1]){
    exclude(sign*.5*gap,0,.15*gap);                  // eyes
    exclude(sign*.455*gap,.52*span,.135*gap);        // cheeks
    for(const level of [-.8,-.3,.2,.7,1.2])
      exclude(sign*.58*w,level*span,.12*w);          // all ten lateral patches
  }
  return {mx,my,ux,uy,gap,span,yaw,nose,circles};
}
function median(s,p=.5){return s[Math.floor((s.length-1)*p)];}
function stats(bag){
  const y=bag.map(t=>t[0]).sort((a,b)=>a-b),rb=bag.map(t=>t[1]).sort((a,b)=>a-b);
  return [median(y),median(y,.9),median(y,.9)-median(y,.1),median(rb),
    median(bag.map(t=>t[2]).sort((a,b)=>a-b)),median(rb,.9)-median(rb,.1)];
}
function features(img,face){
  const axes=geometry(img,face);
  if(!axes)return null;
  const {data,width,height}=img,{mx,my,ux,uy,gap,span,yaw,nose,circles}=axes,{w,h}=face;
  if(!data||typeof data.length!=='number')return null;
  const channels=data.length/(width*height);
  if(channels!==4&&channels!==3)return null;
  // Always test the exact sampled pixel centre, after nearest-pixel rounding.
  // This exclusion is applied to the distant grid and every local probe.
  function take(x,y,bag){
    x=Math.floor(x);y=Math.floor(y);
    if(x<0||y<0||x>=width||y>=height)return;
    const u=(x+.5-mx)*ux+(y+.5-my)*uy,v=(y+.5-my)*ux-(x+.5-mx)*uy;
    for(const [a,b,r2] of circles)if((u-a)**2+(v-b)**2<=r2)return;
    const i=(y*width+x)*channels;
    if(channels===4&&data[i+3]!==255)return;
    const r=data[i],g=data[i+1],b=data[i+2];
    bag.push([Math.round(r*.2126+g*.7152+b*.0722),r-b,Math.max(r,g,b)-Math.min(r,g,b)]);
  }
  const far=[];
  for(let y=0;y<40;y++)for(let x=0;x<40;x++){
    const xx=width*(x+.5)/40,yy=height*(y+.5)/40;
    if(Math.abs(xx-mx)>.85*w||Math.abs(yy-my)>1.2*h)take(xx,yy,far);
  }
  if(far.length<128)return null;
  const f=stats(far);
  const result=[f[1]-f[2],f[0],f[1],f[3],f[4],f[5],w/Math.min(width,height),w/h,
    gap/w,Math.abs(uy),Math.abs(yaw),span/gap,nose,mx/width,my/height];
  // Sample equal-area local grids. The names describe approximate positions,
  // never a semantic claim that a patch necessarily contains hair or skin.
  function patch(x0,x1,y0,y1,n=13,m=15){
    const bag=[];
    for(let j=0;j<m;j++)for(let i=0;i<n;i++){
      const u=x0+(x1-x0)*(i+.5)/n,v=y0+(y1-y0)*(j+.5)/m;
      take(mx+u*ux-v*uy,my+u*uy+v*ux,bag);
    }
    return bag;
  }
  const n=patch(-.19*gap,.19*gap,.04*span,.75*span);
  if(n.length<25)return null;
  const fallback=stats(n);
  function summarize(values,other=fallback){return values.length>=12?stats(values):other;}
  const centre=summarize(n);
  const brow=summarize(patch(-.56*gap,.56*gap,-.62*gap,-.24*gap));
  const chin=summarize(patch(-.36*gap,.36*gap,1.1*span,1.39*span));
  const cap=summarize(patch(-.4*w,.4*w,-.85*w,-.46*w),f);
  const chest=summarize(patch(-.34*w,.34*w,1.1*w,1.6*w),f);
  const deltas=[];
  function pair(x0,x1,y0,y1){
    const a=patch(-x1,-x0,y0,y1,13,23),b=patch(x0,x1,y0,y1,13,23);
    const both=summarize(a.concat(b),f),l=summarize(a,both),r=summarize(b,both);
    deltas.push(Math.abs(l[0]-r[0]),Math.abs(l[1]-r[1]),Math.abs(l[3]-r[3]));
    return both;
  }
  const temple=pair(.30*gap,.75*gap,-.52*gap,-.21*gap);
  const lower=pair(.28*gap,.64*gap,.84*span,1.21*span);
  const shoulder=pair(.38*w,1.17*w,.98*w,1.66*w);
  const flank=pair(.26*w,.46*w,-.52*span,1.37*span);
  const outer=pair(.72*w,1.05*w,-.85*span,1.34*span);
  const central=(centre[0]+chin[0])*.5,warm=(centre[3]+chin[3])*.5;
  result.push(...centre,...brow,...chin,...cap,...chest,...temple,...lower,...shoulder,
    ...flank,...outer,...deltas,central,warm,Math.abs(centre[0]-chin[0]),
    central-(flank[0]+outer[0])*.5,warm-(flank[3]+outer[3])*.5,
    outer[1]-outer[0],flank[1]-flank[0],Math.max(flank[1],outer[1])-(flank[0]+outer[0])*.5,
    central-chest[0],central-brow[0],central-cap[0],Math.abs(flank[0]-outer[0]));
  return result.length===length&&result.every(Number.isFinite)?result:null;
}

// No code is loaded from model data. Validate every forward link once so that
// a stale or truncated optional model is unable to disable the 1.2 fallback.
function validTree(tree){
  if(!Array.isArray(tree)||tree.length===0||tree.length>255)return false;
  return tree.every((node,i)=>{
    if(Number.isFinite(node))return true;
    return Array.isArray(node)&&node.length===4&&Number.isInteger(node[0])&&node[0]>=0&&
      node[0]<length&&Number.isFinite(node[1])&&node.slice(2).every(j=>Number.isInteger(j)&&j>i&&j<tree.length);
  });
}
function validHead(head){
  return head===null||Array.isArray(head)&&head.length===3&&head.every(h=>h&&Number.isFinite(h.base)
    &&Array.isArray(h.trees)&&h.trees.length>0&&h.trees.length<=240&&h.trees.every(validTree));
}
const limits=[[0,255],[-8,255],[0,255],[0,255],[-510,510],[0,510],[-255,255],[0,255]];
function compile(model){
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  if(!model||model.format!=='OysterLightLab/Sif/1'||model.version!==version||
     model.protocol!==protocol||model.baselineVersion!=='1.2.0'||
     !same(names,model.features)||!same(targets,model.targets)||!same(limits,model.limits)||
     !Array.isArray(model.heads)||model.heads.length!==targets.length||
     !model.heads.every(validHead)||!model.heads.some(Boolean))return null;
  return function predict(x){
    if(!Array.isArray(x)||x.length!==length||!x.every(Number.isFinite))return null;
    const rows=[];
    for(const [j,head] of model.heads.entries()){
      if(!head){rows.push(null);continue;}
      const [lo,mid,hi]=head.map(h=>{
        let delta=0;
        for(const tree of h.trees){
          let node=tree[0];
          while(Array.isArray(node))node=tree[x[node[0]]<=node[1]?node[2]:node[3]];
          delta+=node;
        }
        return Math.min(limits[j][1],Math.max(limits[j][0],h.base+delta));
      });
      if(![lo,mid,hi].every(Number.isFinite))return null;
      rows.push([Math.min(lo,mid),mid,Math.max(hi,mid)]);
    }
    return rows;
  };
}
let predict;
function pretrained(){
  if(predict===undefined){
    try{predict=compile(require('../assets/sif-model.json'));}
    catch{predict=null;}
  }
  return predict;
}
// Only independent checks that passed their own review may be attached to
// guidance. Omitted sides are unknown. Their absence says nothing about light.
const observations=require('./sif-observations');
const observedTypes=Object.freeze({cheek:true,edge:true,warning:true});
function imageCheck(img,face){
  if(!img.apollo?.data)return null;
  const reading=observations.sample(img,face,geometry(img,face));
  if(!reading)return null;
  const details={version:observations.version,source:'ApolloPreview'};
  const legend=['按 Apollo 预览分区实际取样。左右指画面方向，明度按 0–255 显示值计。p50 为中位数，p90 为第 90 百分位。'];
  const lines=[];
  const side=k=>k==='left'?'左':'右';
  if(observedTypes.cheek&&Object.keys(reading.cheeks).length){
    details.cheeks=reading.cheeks;
    const rows=Object.entries(details.cheeks);
    legend.push('cheeks 为面颊，redMinusBlue 为每个像素红减蓝的中位数，保留原有肤色。');
    lines.push('面颊实测中位数与 P90 为'+rows.map(([k,s])=>side(k)+' '+s.p50+' / '+s.p90).join('、')+'。');
    const bright=rows.filter(([,s])=>s.p90>=240).map(([k])=>side(k));
    if(bright.length)lines.push(bright.join('、')+'侧面颊亮部接近白点（P90 ≥240），叠加前复核高光与纹理。');
  }
  if(observedTypes.edge&&Object.keys(reading.edges).length){
    details.edges=reading.edges;
    const rows=Object.entries(details.edges);
    legend.push('edges 在同一条发缘两侧取样。hairMinusBackground 为发缘内侧减相邻背景的明度中位数之差。');
    lines.push('发缘内侧与相邻背景的中位数为'+rows.map(([k,s])=>side(k)+' '+s.hair.p50+' / '+s.background.p50).join('、')+'。');
  }
  if(reading.review.length){
    details.review=reading.review;
    const where=reading.review.map(side).join('、')+'侧脸颊';
    lines.push(where+'的 Apollo 面部标注覆盖不足八成，暂不提供该侧读数。'+
      (observedTypes.warning?'请先检查五官或遮挡边界。':'请先核对分区。'));
  }
  if(!lines.length)return null;
  details.note=legend.join('')+'缺失侧不作推断。读数不能确定主光方向、色温或补光量。';
  return {details,text:lines.join('')};
}

const tableKeys=['cheekGap','edgeRange','faceWarmth','faceSeparation','cheekReserve'];
const shortBand=a=>[Math.round(a[0]),Math.round(a[2])];
function inspect(img,face,base){
  if(!face||!base||base.version!=='1.2.0'||!Array.isArray(base.faceReferences)||
    base.faceReferences.length!==tableKeys.length)return null;
  const x=features(img,face);
  if(!x)return null;
  const triples=pretrained()?.(x);
  if(!triples)return null;
  const bands={};
  for(let i=0;i<targets.length;i++){
    const row=triples[i];
    if(row)bands[targets[i]]=row.map(n=>Math.round(n*10)/10);
  }
  const view=base.faceReferences.map((row,i)=>{
    const t=bands[tableKeys[i]];
    return t?{...row,basis:'邻域估计',reference:shortBand(t)}:{...row};
  });
  const measured=imageCheck(img,face);
  return {...base,faceReferences:view,
    cheekDifference:view[0].reference.slice(),edgeRange:view[1].reference.slice(),
    sif:{version,bands,quantiles:[.25,.5,.75],...(measured?{imageCheck:measured.details}:{}),
      note:'以可见主脸周边估计同类照片的分布。cheekGap 为两颊亮度差绝对值，eyeContrast 为面颊相对眼区的亮度差，edgeRange 为头侧亮部跨度，sideDifference 为两侧明度差绝对值，faceWarmth 为脸颊减头侧的红蓝差，edgeColorDifference 为两侧红蓝差的绝对差，faceSeparation 为脸颊减头侧的明度差，cheekReserve 为较亮面颊到 255 的余量。'},
    interpretation:'全图的 observed 是原片读数，Sif 用主脸朝向和邻近像素估算未取样区的光感范围。亮度按 0–255 显示值，差值可带符号，百分比另标。头侧可混入头发、饰品和背景，先核对发影、眼窝和下颌。保持原有肤色与阴影，不把统计量当成曝光目标。'+(measured?' '+measured.text:'')};
}

module.exports={version,protocol,targets,names,basic,geometry,features,compile,inspect};
