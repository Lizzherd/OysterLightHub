'use strict';
// Thor supplements the 1.0.0 conditional model. It runs only on local RGBA
// previews. The optional tree correction reads Apollo's existing local owner
// channel. Never pass a fitted target or a reference mask as a feature.
const fs=require('node:fs'),path=require('node:path'),{createHash}=require('node:crypto');
const Conditional=require('./surface-conditional');
const Portrait=require('./portrait');
const base=require('../assets/surface-model.json');
const targets=['relativeLuma','highlightSpan','shadowSpan','relativeRB','vsPerson'];
const terms=['q25-q05','q75-q25','q95-q75','q99-q95','center-border','topBottom',
  'sideGap','chroma','chroma90-chroma','colorSpread','meanLuma','edgeDeviation',
  'coreDeviation','upperDeviation','lowerDeviation','edgeTexture','coreTexture',
  'diagonalGap','wideCenterMinusEdge','haloMinusBoundary','verticalGradient',
  'redBlueMean','redBlueCenterGap','redBlueVertical','warmLumaCov','greenLumaCov',
  'greenMean','redBlueDeviation','greenDeviation','chromaCenterGap','brightCenterGap',
  'darkCenterGap','brightUpperGap','darkUpperGap'];
const limits=[[-255,255],[0,255],[0,255],[-510,510],[-255,255]];
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
const dot=(b,x)=>x.reduce((s,v,i)=>s+b[i]*v,0);
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const finite=(a,n)=>Array.isArray(a)&&a.length===n&&Array.from(a).every(Number.isFinite);
const classes=Object.keys(base.background.classes);

function load(){
  if(!Conditional.summary.available)return null;
  try{
    const support=JSON.parse(fs.readFileSync(path.join(__dirname,'../assets/thor-support.json'),'utf8'));
    const raw=fs.readFileSync(path.join(__dirname,'../assets/thor.json'));
    if(createHash('sha256').update(raw).digest('hex')!==support.sha256)return null;
    const m=JSON.parse(raw);
    const c=m?.compatible;
    if(!c||m.format!=='OysterLightLab/Thor/1'||m.version!=='1.3.1'||m.branch!=='Thor'||
      m.version!==support.version||c.conditionalFormat!=='OysterLightLab/SurfaceConditional/1'||
      c.conditionalVersion!==Conditional.summary.version||c.portraitVersion!==Portrait.summary.version||
      c.portraitFormat!=='OysterLightLab/PortraitLight/1'||c.surfaceVersion!==base.version||
      c.surfaceFormat!==base.format||!same(m.targets,targets)||!same(m.terms,terms)||
      !same(m.limits,limits)||!finite(m.center,terms.length)||!finite(m.scale,terms.length)||
      !m.scale.every(n=>n>0)||!Array.isArray(m.width)||m.width.length!==5||
      !m.width.every(row=>finite(row,terms.length+1)))return null;
    if(!classes.every(key=>{
      const rows=m.classes?.[key];
      return Array.isArray(rows)&&rows.length===5&&Number.isInteger(support.regions?.[key])&&
        support.regions[key]>0&&rows.every(b=>finite(b,terms.length+3)&&b.at(-2)<=0&&b.at(-1)>=0);
    }))return null;
    return {...m,regions:support.regions,digest:support.sha256};
  }catch(e){
    if(e.code==='ENOENT'||e instanceof SyntaxError||e instanceof TypeError)return null;
    throw e;
  }
}

// Optional 1.4 residual on a 48×48 global sample. Keep 1.3.1 and all older
// validity checks as the parent model. Region pixels and masks are not inputs.
const spatialTerms=['row','column','distance','y','yRange','bright','dark','yDev','redBlue',
  'green','saturation','rbDev','gradient','horizontal','vertical','redLight','greenLight','texture'];

function loadSpatial(){
  if(!model||process.env.OYSTER_THOR_SPATIAL!=='1')return null;
  try{
    const raw=fs.readFileSync(path.join(__dirname,'../assets/thor14-spatial.json'),'utf8').replace(/\r\n/g,'\n');
    if(createHash('sha256').update(raw).digest('hex')!=='89b5f94033e7e8d88e14e6b3832963a11a1481f0475e56d69b27d3b09a6fd570')return null;
    const p=JSON.parse(raw);
    if(!p||p.baseDigest!==model.digest||p.baseVersion!==model.version||p.format!=='OysterLightLab/ThorSpatial/1'||p.version!=='1.4.0'||
      p.branch!=='Thor'||!same(p.terms,spatialTerms)||!same(p.classes,[...classes].sort())||
      !same(p.targets,targets)||!same(p.scales,[32,40,40,20,36])||![.35,.65,1].includes(p.blend)||
      !Array.isArray(p.heads)||p.heads.length!==2)return null;
    const rows=(a,m,n)=>Array.isArray(a)&&a.length===m&&a.every(v=>finite(v,n));
    const layer=(a,m,n)=>Array.isArray(a)&&a.length===2&&rows(a[0],m,n)&&finite(a[1],m);
    if(p.heads.some(h=>!layer(h.local,32,18)||!rows(h.query,24,32)||!layer(h.head,64,108)||
      !layer(h.out,5,64)))return null;
    return p;
  }catch(e){
    if(e instanceof TypeError||e instanceof SyntaxError||e.code)return null;
    throw e;
  }
}

function spatialGrid(img){
  const {width:w,height:h,data}=img||{};
  if(!Number.isSafeInteger(w)||!Number.isSafeInteger(h)||w<48||h<48||!data||data.length!==w*h*4)return null;
  const all=[0,0,0],last=new Int32Array(48);
  const cells=Array.from({length:64},()=>({y:0,y2:0,lo:255,hi:0,bright:0,dark:0,rb:0,rb2:0,
    green:0,chroma:0,horizontal:0,vertical:0,redLight:0,greenLight:0,texture:0}));
  for(let y=0;y<48;y++){
    let left=0;
    const py=Math.floor(h*(2*y+1)/96);
    for(let x=0;x<48;x++){
      const p=4*(w*py+Math.floor(w*(2*x+1)/96));
      if(data[p+3]!==255)return null;
      const r=data[p],g=data[p+1],b=data[p+2];
      const luma=Math.floor(.2126*r+.7152*g+.0722*b+.5),red=r-b,green=2*g-r-b;
      const c=cells[Math.floor(y/6)*8+Math.floor(x/6)];
      all[0]+=luma;all[1]+=red;all[2]+=green;
      c.y+=luma;c.y2+=luma*luma;c.rb+=red;c.rb2+=red*red;c.green+=green;
      c.lo=Math.min(c.lo,luma);c.hi=Math.max(c.hi,luma);
      c.redLight+=luma*red;c.greenLight+=luma*green;
      c.chroma+=Math.max(r,g,b)-Math.min(r,g,b);
      c.horizontal+=(x%6<3?-1:1)*luma;c.vertical+=(y%6<3?1:-1)*luma;
      c.texture+=(x?Math.min(80,Math.abs(luma-left)):0)+(y?Math.min(80,Math.abs(luma-last[x])):0);
      if(luma>=205)c.bright++;
      if(luma<=48)c.dark++;
      left=last[x]=luma;
    }
  }
  const [l,r,g]=all.map(v=>v/2304);
  return cells.map((c,k)=>{
    const y=Math.floor(k/8)-3.5,x=k%8-3.5,m=c.y/36,dev=std(36,c.y,c.y2);
    const d=Math.max(10,dev)*20;
    return [y/3.5,x/3.5,Math.hypot(y,x)/5,(m-l)/64,(c.hi-c.lo)/128,
      c.bright/36,c.dark/36,dev/40,(c.rb/36-r)/32,(c.green/36-g)/32,
      c.chroma/2304,std(36,c.rb,c.rb2)/20,(c.hi+c.lo-2*m)/64,
      Math.abs(c.horizontal)/576,c.vertical/576,(c.redLight-m*c.rb)/(36*d),
      (c.greenLight-m*c.green)/(36*d),c.texture/1152
    ].map(v=>Math.fround(clamp(Math.floor(v*1e5+.5)/1e5,-4,4)));
  });
}

function spatialLayer([weights,bias],input,activation){
  return weights.map((r,j)=>{
    const p=dot(r,input)+bias[j];
    return activation?p/(1+Math.exp(-clamp(p,-60,60))):p;
  });
}

function spatialShift(s,view,vector,id){
  const {grid,encoded}=view;
  const hot=s.classes.map((v,j)=>+(id===j));
  const average=Array(5).fill(0);
  for(const [index,net] of s.heads.entries()){
    const cells=encoded[index]??=grid.map(row=>spatialLayer(net.local,row,true));
    const raw=cells.map(row=>dot(net.query[id],row)/Math.sqrt(32));
    const max=Math.max(...raw),score=raw.map(v=>Math.exp(v-max));
    const total=score.reduce((a,b)=>a+b,0);
    const pool=Array(50).fill(0);
    for(let j=0;j<64;j++){
      const q=score[j]/total;
      for(let k=0;k<32;k++)pool[k]+=q*cells[j][k];
      for(let k=0;k<18;k++)pool[k+32]+=q*grid[j][k];
    }
    const h=spatialLayer(net.head,[...pool,...vector.slice(1),...hot],true);
    const out=spatialLayer(net.out,h,false);
    for(let k=0;k<5;k++)average[k]+=out[k]*s.scales[k]*s.blend/s.heads.length;
  }
  return average;
}

// The two training heads were specialized to tree=1, building=0 before
// export. This projection contains no class selector or building coefficients.
function loadTree(parent){
  if(parent?.version!=='1.4.0'||process.env.OYSTER_THOR_TREE!=='1')return null;
  try{
    const raw=fs.readFileSync(path.join(__dirname,'../assets/thor16-tree.json'),'utf8').replace(/\r\n/g,'\n');
    if(createHash('sha256').update(raw).digest('hex')!=='d550b7452fadea6aec4e7f29effde3e60590bb2de5ae5bdca77f781ffd9c98d9')return null;
    const heads=JSON.parse(raw);
    const pair=x=>Array.isArray(x)&&x.length===2;
    const layer=x=>pair(x)&&Array.isArray(x[0])&&x[0].length===5&&x[0].every(row=>finite(row,8))&&finite(x[1],5);
    return pair(heads)&&heads.every(h=>pair(h)&&h.every(layer))?heads:null;
  }catch(e){
    if(e instanceof TypeError||e instanceof SyntaxError||e.code)return null;
    throw e;
  }
}

function treeVotes(img,annotations){
  const {width:w,height:h,apollo:map}=img;
  const data=map?.data,nodes=map?.nodes,regions=annotations?.regions;
  if(!map||map.native||annotations?.detail||Math.max(w,h)>1800||!Array.isArray(regions)||
    !Array.isArray(nodes)||nodes.length>250||!ArrayBuffer.isView(data)||data.BYTES_PER_ELEMENT!==1||
    data.length!==w*h*4||typeof map.signature!=='string'||!/^[a-f0-9]{64}$/.test(map.signature)||
    regions.some(n=>!n||n.corrected))return null;
  const eligible=new Set();
  for(const [index,node] of nodes.entries()){
    if(node?.id!==index+1)return null;
    if(node.parent||node.kind!=='scene'||!['树木','棕榈树'].includes(node.label))continue;
    const region=regions.find(n=>n.id===node.id);
    // Apollo.guidance shares these arrays with the corresponding live map.
    // A stale, copied, edited or untrusted summary cannot enable this path.
    if(!region||region.parent||region.kind!=='scene'||region.review||node.needsReview||
      !(region.confidence>=.56&&region.coverage>=.09)||region.name!==node.name||
      typeof region.name!=='string'||region.name.replace(/\s+\d+$/,'')!==node.label||!finite(node.anchor,2)||!finite(node.box,4)||
      region.anchor!==node.anchor||region.box!==node.box)return null;
    eligible.add(node.id);
  }
  if(!eligible.size)return null;
  for(let i=0;i<data.length;i+=4)if(data[i]<0||data[i]>nodes.length||data[i+3]!==255)return null;
  const votes=Array(64).fill(0);
  const center=(n,i)=>Math.floor(n*(2*i+1)/96);
  let count=0;
  for(let y=0;y<48;y++)for(let x=0;x<48;x++){
    if(eligible.has(data[4*(center(h,y)*w+center(w,x))])){
      votes[8*Math.floor(y/6)+Math.floor(x/6)]++;
      count++;
    }
  }
  return count>=23?{votes,count}:null;
}

function treeShift({grid,owner},bands){
  const {votes,count}=owner,weights=votes.map(v=>v/count);
  const avg=i=>dot(weights,grid.map(c=>c[i]));
  const q=(field,n)=>{
    const order=Array.from({length:64},(_,i)=>i).sort((a,b)=>grid[a][field]-grid[b][field]);
    let seen=0;
    for(const i of order){
      seen+=votes[i];
      if(100*seen>=n*count)return grid[i][field];
    }
  };
  const mid=targets.map(key=>bands[key][1]),scales=spatial.scales;
  const value=64*q(3,50),detail=1.55*40*avg(7);
  const target=[value,Math.hypot(64*q(3,95)-value,detail),Math.hypot(value-64*q(3,5),detail),
    32*q(8,50),mid[4]+value-mid[0]];
  const entropy=-weights.reduce((s,w)=>s+w*Math.log(Math.max(w,1e-8)),0)/Math.log(64);
  const quality=[Math.sqrt(count/2304),dot(weights,votes)/36,avg(17),avg(7),avg(2),avg(5),avg(6),entropy].map(Math.fround);
  const linear=([matrix,bias],j)=>dot(matrix[j],quality)+bias[j];
  return target.map((v,j)=>{
    const proxy=Math.fround(clamp((v-mid[j])/scales[j],-4,4));
    const shifts=tree.map(([gain,bias])=>proxy/(1+Math.exp(-clamp(linear(gain,j),-60,60)))+.4*Math.tanh(linear(bias,j)));
    return .5*(shifts[0]+shifts[1])*scales[j];
  });
}

const model=load();
const spatial=loadSpatial();
const tree=loadTree(spatial);
const localViews=new WeakMap();
const summary=Object.freeze({
  available:!!model,version:spatial?.version??model?.version??Conditional.summary.version,
  ...(tree?{treeVersion:'1.6.0'}:{}),
  fallbackVersion:spatial?model.version:Conditional.summary.version,classes:classes.length,
  regions:spatial?spatial.support.portrait.active+spatial.support.ade.active:
    model?Object.values(model.regions).reduce((a,b)=>a+b,0):null
});

function accumulator(){
  return {n:0,y:0,yy:0,t:0,rb:0,c:0,bright:0,dark:0};
}
function add(cell,y,t,rb,c){
  cell.n++;cell.y+=y;cell.yy+=y*y;cell.t+=t;cell.rb+=rb;cell.c+=c;
  if(y>=205)cell.bright++;
  if(y<=48)cell.dark++;
}
function std(n,sum,squares){
  return Math.sqrt(Math.max(0,squares/n-(sum/n)**2));
}
function grid(img){
  const {width:w,height:h,data}=img||{};
  if(!Number.isSafeInteger(w)||!Number.isSafeInteger(h)||w<48||h<48||
    !data||data.length!==w*h*4)return null;
  const [all,core,edge,upper,lower,diag,other,wide,side,halo,boundary,top,bottom]=
    Array.from({length:13},accumulator);
  const last=new Int32Array(48);
  let rb2=0,gy=0,gSum=0,gSq=0,ry=0;
  for(let j=0;j<48;j++){
    let left=0;
    const py=Math.floor(h*(2*j+1)/96);
    for(let i=0;i<48;i++){
      const p=(w*py+Math.floor(w*(2*i+1)/96))*4;
      if(data[p+3]!==255)return null;
      const r=data[p],g=data[p+1],b=data[p+2];
      const y=Math.floor(.2126*r+.7152*g+.0722*b+.5);
      const rb=r-b,green=2*g-r-b,c=Math.max(r,g,b)-Math.min(r,g,b);
      const t=(i?Math.min(80,Math.abs(y-left)):0)+(j?Math.min(80,Math.abs(y-last[i])):0);
      last[i]=left=y;
      const rad=Math.max(Math.abs(i-23.5),Math.abs(j-23.5));
      add(all,y,t,rb,c);
      if(rad<12)add(core,y,t,rb,c);
      if(rad>=16)add(edge,y,t,rb,c);
      if(j<16)add(upper,y,t,rb,c);
      if(j>=32)add(lower,y,t,rb,c);
      if(rad>=12)add(rad<20?halo:boundary,y,t,rb,c);
      if(j<6)add(top,y,t,rb,c);
      if(j>=42)add(bottom,y,t,rb,c);
      add((i<24)===(j<24)?diag:other,y,t,rb,c);
      add(i>=14&&i<34?wide:side,y,t,rb,c);
      rb2+=rb*rb;gSum+=green;gSq+=green*green;gy+=green*y;ry+=rb*y;
    }
  }
  const gap=(key,a=core,b=edge)=>a[key]/a.n-b[key]/b.n;
  const s=a=>std(a.n,a.y,a.yy);
  const scale=Math.max(10,s(all)),n=all.n;
  const cov=(sum,prod)=>(prod/n-(sum/n)*(all.y/n))/scale;
  return [
    all.y/n,s(edge),s(core),s(upper),s(lower),
    edge.t/edge.n/2,core.t/core.n/2,Math.abs(gap('y',diag,other)),
    gap('y',wide,side),gap('y',halo,boundary),gap('y',top,bottom),
    all.rb/n,gap('rb'),gap('rb',upper,lower),cov(all.rb,ry),cov(gSum,gy),
    gSum/n,std(n,all.rb,rb2),std(n,gSum,gSq),gap('c'),gap('bright'),gap('dark'),
    gap('bright',upper,lower),gap('dark',upper,lower)
  ].map(v=>Math.floor(v*1e4+.5)/1e4);
}

// Keep this transient object local. It may be reused for all background labels of one photo.
function prepare(img,scene,annotations){
  if(scene===undefined&&img?.data&&Number.isSafeInteger(img.width)&&Number.isSafeInteger(img.height)&&
     img.data.length===img.width*img.height*4)scene=Portrait.observe(img)?.scene;
  if(!model||!finite(scene,14))return {scene};
  const extra=grid(img);
  if(!finite(extra,24))return {scene};
  const [a,b,,d,e,f,g,h,i,j,,l,p,q]=scene;
  const values=[b-a,d-b,e-d,f-e,g-h,i,j,l,p-l,q,...extra];
  const z=values.map((v,k)=>(v-model.center[k])/model.scale[k]);
  if(z.filter(v=>Math.abs(v)>=3).length>=5)return {scene};
  const prepared={scene,vector:[1,...z.map(v=>clamp(v,-3,3))]};
  if(spatial){
    const cells=spatialGrid(img);
    if(cells?.every(row=>finite(row,18)))localViews.set(prepared,{grid:cells,encoded:[],
      owner:tree?treeVotes(img,annotations):null});
  }
  return prepared;
}

function inspect(prepared,label){
  const old=Conditional.inspect(prepared?.scene,label);
  const x=prepared?.vector;
  if(!model||old?.basis!=='conditional'||!finite(x,terms.length+1))return old;
  const values=model.classes[label];
  const bands=Object.fromEntries(targets.map((key,j)=>{
    const b=values[j],mid=dot(b,x),scale=clamp(dot(model.width[j],x),.55,1.55);
    const [lo,hi]=limits[j];
    return [key,[mid+scale*b.at(-2),mid,mid+scale*b.at(-1)].map(v=>clamp(v,lo,hi))];
  }));
  const local=spatial&&localViews.get(prepared);
  const id=local?spatial.classes.indexOf(label):-1;
  if(id>=0){
    const shift=spatialShift(spatial,local,x,id);
    if(finite(shift,5)){
      for(const [j,key] of targets.entries()){
        const [low,high]=limits[j];
        bands[key]=bands[key].map(v=>clamp(v+shift[j],low,high));
      }
      if(label==='tree'&&tree&&local.owner){
        const delta=treeShift(local,bands);
        if(finite(delta,5)){
          for(const [j,key] of targets.entries())bands[key]=bands[key].map(v=>clamp(v+delta[j],...limits[j]));
          return {basis:'conditional',version:summary.treeVersion,bands,regions:284+192,portraitRegions:284};
        }
      }
      const n=spatial.support.portrait.support[label],m=spatial.support.ade.support[label];
      return {basis:'conditional',version:spatial.version,bands,regions:n+m,portraitRegions:n};
    }
  }
  return {basis:'conditional',version:model.version,bands,regions:model.regions[label]};
}

module.exports={summary,grid,prepare,inspect};
