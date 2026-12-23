'use strict';

// Independent read-only image check. It runs AFTER Sif's predictions. No
// pixel, label, coordinate or statistic from here is an input to the model.
const version='1.0.0';
const sides=[['left',-1],['right',1]];
const backgrounds=new Set(('墙面 建筑 天空 地面 树木 天花板 道路 窗户 草地 人行道 泥地 门 山体 植物 窗帘 '+
  '水面 房屋 海面 田野 围栏 岩石 柱子 沙地 高楼 小路 台阶 河流 桥梁 百叶窗 花卉 山丘 棕榈树 '+
  '简屋 土路 陆地 舞台 喷泉 瀑布 湖面').split(' '));
const okNode=n=>n?.needsReview===false&&Number.isFinite(n.confidence)&&n.confidence>=.60&&n.confidence<=1;
const isBuffer=(a,len)=>ArrayBuffer.isView(a)&&a.BYTES_PER_ELEMENT===1&&
  !(a instanceof Int8Array)&&a.length===len;
const pct=(sorted,p)=>sorted[Math.floor((sorted.length-1)*p)];
const compare=(a,b)=>a-b;

// The worker binds the detector and categorical RGBA grid to the same preview.
// A cached snapshot lacking local landmarks cannot silently acquire them here.
function prepare(img,face,axis){
  const map=img?.apollo;
  if(!axis||!map||map.sifFace!==face||typeof map.signature!=='string'||
    !/^[0-9a-f]{64}$/.test(map.signature)||!Array.isArray(map.nodes)||
    map.nodes.length>250||!map.nodes.length)return null;
  const {width,height,data}=img,labels=map.data;
  if(!isBuffer(data,width*height*4)||!isBuffer(labels,data.length))return null;
  const nodes=[null,...map.nodes],people=new Set(),scenes=new Set();
  for(let i=1;i<nodes.length;i++){
    const n=nodes[i];
    if(!n||n.id!==i||!Number.isInteger(n.parent)||n.parent<0||n.parent>=i)return null;
    if(n.parent!==0||!okNode(n))continue;
    if(n.kind==='person')people.add(i);
    if(n.kind==='scene'&&backgrounds.has(n.label))scenes.add(i);
  }
  if(!people.size)return null;
  const {mx,my,ux,uy,gap,span}=axis;
  function index(u,v){
    const x=Math.floor(mx+u*ux-v*uy),y=Math.floor(my+u*uy+v*ux);
    return x<0||y<0||x>=width||y>=height?-1:(y*width+x)*4;
  }
  const visible=i=>i>=0&&data[i+3]===255&&labels[i+3]===255;
  // Use the centre to bind one person. In particular, do not measure a
  // second person's hair against the first person's face.
  const votes=new Map();
  for(let x=-2;x<=2;x++)for(let y=0;y<5;y++){
    const i=index(x*.16*gap,(.1+y*.16)*span),k=labels[i];
    if(!visible(i)||!people.has(k))continue;
    const node=nodes[labels[i+1]];
    if(!okNode(node)||node.parent!==k||node.kind!=='part'||
      !['面部','鼻子'].includes(node.label))continue;
    votes.set(k,(votes.get(k)||0)+1);
  }
  let person;
  for(const [id,count] of votes)if(count>=14)person=id;
  if(!person)return null;
  const skin=new Set(),hair=new Set(),parts=new Set();
  for(const n of map.nodes)if(n.parent===person&&n.kind==='part'){
    parts.add(n.id);
    if(!okNode(n))continue;
    if(n.label==='面部')skin.add(n.id);
    if(n.label==='头发')hair.add(n.id);
  }
  if(!skin.size)return null;
  const matches=(i,kind)=>visible(i)&&labels[i]===person&&kind.has(labels[i+1]);
  const scene=i=>{
    if(!visible(i)||!scenes.has(labels[i]))return 0;
    const part=labels[i+1],n=nodes[part];
    return !part||n?.kind==='surface'&&n.parent===labels[i]?labels[i]:0;
  };
  return {data,labels,width,height,visible,person,skin,hair,parts,matches,scene,index};
}

function statistics(data,pixels,withColor){
  const ys=[],rb=[];
  for(const i of pixels){
    const r=data[i],g=data[i+1],b=data[i+2];
    ys.push(Math.floor((2126*r+7152*g+722*b+5000)/10000));
    if(withColor)rb.push(r-b);
  }
  ys.sort(compare);
  const result={p50:pct(ys,.5),p90:pct(ys,.9)};
  if(withColor)result.redMinusBlue=pct(rb.sort(compare),.5);
  return result;
}

// The cheek region matches the original Sif target geometry. Erode one pixel
// before reading skin. Missing and transparent pixels never cast a vote for a
// warning. A faint or misaligned mask withholds the side instead.
function cheek(a,axis,sign){
  const {width,height,visible,matches,labels,person,skin,parts}=a;
  const {mx,my,ux,uy,gap,span}=axis;
  const cx=mx+sign*.455*gap*ux-.52*span*uy,cy=my+sign*.455*gap*uy+.52*span*ux;
  const radius=Math.max(2,.135*gap);
  if(cx-radius<1||cx+radius>=width-1||cy-radius<1||cy+radius>=height-1)return;
  const pixels=[];
  let n=0,member=0,accepted=0;
  for(let y=Math.floor(cy-radius);y<cy+radius;y++)for(let x=Math.floor(cx-radius);x<cx+radius;x++){
    if((x+.5-cx)**2+(y+.5-cy)**2>radius*radius)continue;
    const i=4*(y*width+x);
    if(!visible(i))return;
    n++;
    if(labels[i]===person&&parts.has(labels[i+1]))member++;
    if(!matches(i,skin))continue;
    accepted++;
    if(matches(i-4,skin)&&matches(i+4,skin)&&matches(i-width*4,skin)&&matches(i+width*4,skin))pixels.push(i);
  }
  if(n<12||member<.9*n)return;
  if(accepted<.80*n)return {review:true};
  if(pixels.length<9||pixels.length<.6*n)return;
  return {pixels};
}

// Trace rays outwards across a contiguous, unambiguous hair-to-scene
// transition. Sample both materials several pixels inside the boundary,
// never an unknown label, accessory, other person or transparent margin.
function rim(a,face,axis,sign){
  if(!a.hair.size)return;
  const {index,scene,matches,hair,labels,person}=a;
  const {w}=face,{span}=axis;
  const depth=Math.max(5,Math.ceil(.105*w)),margin=Math.max(2,Math.ceil(.042*w));
  const rows=Math.min(36,Math.floor(1.8*span/1.5));
  const groups=new Map();
  for(let row=0;row<rows;row++){
    const v=(-1.1+1.8*(row+.5)/rows)*span;
    const at=u=>index(sign*u,v);
    let run=0;
    for(let u=Math.floor(.24*w);u<=Math.ceil(1.08*w);u++){
      const i=at(u);
      if(i<0)break;
      if(matches(i,hair)){run++;continue;}
      if(labels[i]===person){run=0;continue;}
      const id=scene(i);
      if(!id||run<depth)break;
      let clear=true;
      for(let k=1;k<depth;k++)if(scene(at(u+k))!==id){clear=false;break;}
      if(!clear)break;
      let g=groups.get(id);
      if(!g){g={hair:new Set(),background:new Set(),rows:0};groups.set(id,g);}
      for(let k=margin;k<depth;k++){
        g.hair.add(at(u-1-k));
        g.background.add(at(u+k));
      }
      g.rows++;
      break;
    }
  }
  const best=[...groups.values()].sort((a,b)=>b.rows-a.rows)[0];
  if(!best||best.rows<Math.max(6,.2*rows)||Math.min(best.hair.size,best.background.size)<24)return;
  return best;
}

// The optional audit callback checks contributing pixels against independent
// reference masks in a local test harness only. Never serialize the callback
// or any of its input inside guidance or in a training report.
function sample(img,face,axis,audit){
  const a=prepare(img,face,axis);
  if(!a)return null;
  const cheeks={},edges={},review=[];
  for(const [key,sign] of sides){
    const c=cheek(a,axis,sign);
    if(c?.review)review.push(key);
    if(c?.pixels){
      cheeks[key]=statistics(a.data,c.pixels,true);
      if(audit)audit(key,'skin',c.pixels);
    }
    const r=rim(a,face,axis,sign);
    if(r){
      const hair=statistics(a.data,r.hair,false),background=statistics(a.data,r.background,false);
      edges[key]={hair,background,hairMinusBackground:hair.p50-background.p50};
      if(audit){audit(key,'hair',r.hair);audit(key,'background',r.background);}
    }
  }
  if(!Object.keys(cheeks).length&&!Object.keys(edges).length&&!review.length)return null;
  return {cheeks,edges,review};
}

module.exports={version,sample};
