'use strict';
// Research-only parity check. No file or model loader, no mutable options.
// The caller supplies the existing 1.4 prediction and decoded Apollo owner.
// This module never alters the shipping 1.3.1 or optional 1.4 entry.
const names=['relativeLuma','highlightSpan','shadowSpan','relativeRB','vsPerson'];
const bounds=[[-255,255],[0,255],[0,255],[-510,510],[-255,255]];
const scales=[32,40,40,20,36];
const classes=new Map([['树木',1],['棕榈树',1],['建筑',2],['房屋',2],['高楼',2]]);
const fields=['area','concentration','texture','contrast','edge','bright','dark','entropy','tree','building'];
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
const finite=(v,n)=>Array.isArray(v)&&v.length===n&&Array.from(v).every(Number.isFinite);
const dot=(a,b)=>a.reduce((s,v,k)=>s+v*b[k],0);
const center=(n,i)=>Math.floor(n*(2*i+1)/96);

function ownerVotes(report,decoded){
  const {width:w,height:h,nodes}=report||{};
  if(report?.format!=='OysterLightLab/Apollo/1'||JSON.stringify(report.channels)!=='["object","part","material"]'||
    !Number.isInteger(w)||!Number.isInteger(h)||w<32||h<32||Math.max(w,h)>1800||decoded?.length!==w*h*4||
    !Array.isArray(nodes)||nodes.length>255)return null;
  const lookup=[0];
  for(const node of nodes){
    if(node?.id!==lookup.length)return null;
    lookup.push(!node.parent&&node.kind==='scene'?classes.get(node.label)||0:0);
  }
  for(let i=0;i<decoded.length;i+=4){
    if(!Number.isInteger(decoded[i])||decoded[i]<0||decoded[i]>=lookup.length||decoded[i+3]!==255)return null;
  }
  const out={tree:Array(64).fill(0),building:Array(64).fill(0)};
  for(let y=0;y<48;y++)for(let x=0;x<48;x++){
    const i=4*(center(h,y)*w+center(w,x)),label=lookup[decoded[i]];
    if(label)out[label===1?'tree':'building'][8*Math.floor(y/6)+Math.floor(x/6)]++;
  }
  return out;
}

function features(img){
  const {width:w,height:h,data}=img||{};
  if(!Number.isInteger(w)||!Number.isInteger(h)||Math.min(w,h)<48||data?.length!==4*w*h)return null;
  const out=Array.from({length:64},()=>({l:0,rb:0,sq:0,t:0,hi:0,lo:0}));
  const last=new Int32Array(48);
  let mean=0,balance=0;
  for(let y=0;y<48;y++){
    let left=0;
    for(let x=0;x<48;x++){
      const i=4*(center(h,y)*w+center(w,x));
      if(data[i+3]!==255)return null;
      const r=data[i],g=data[i+1],b=data[i+2];
      const l=Math.floor(.2126*r+.7152*g+.0722*b+.5),v=out[8*Math.floor(y/6)+Math.floor(x/6)];
      mean+=l;balance+=r-b;v.l+=l;v.sq+=l*l;v.rb+=r-b;
      v.t+=(x?Math.min(80,Math.abs(l-left)):0)+(y?Math.min(80,Math.abs(l-last[x])):0);
      if(l>=205)v.hi++;if(l<=48)v.lo++;
      left=last[x]=l;
    }
  }
  const fp=x=>Math.fround(clamp(Math.floor(1e5*x+.5)/1e5,-4,4));
  return out.map((v,i)=>[
    fp((v.l/36-mean/2304)/64),fp((v.rb/36-balance/2304)/32),fp(v.t/1152),
    fp(Math.sqrt(Math.max(0,v.sq/36-(v.l/36)**2))/40),fp(Math.hypot(Math.floor(i/8)-3.5,i%8-3.5)/5),
    fp(v.hi/36),fp(v.lo/36)]);
}

function summary(cells,votes,medians,label){
  if(!['tree','building'].includes(label)||!finite(medians,5)||!finite(votes,64)||
    !votes.every(n=>Number.isInteger(n)&&n>=0&&n<=36)||!Array.isArray(cells)||cells.length!==64||
    !cells.every(c=>finite(c,7)))return null;
  const total=votes.reduce((s,v)=>s+v,0);
  if(total<23)return null;
  const q=(field,n)=>{
    const order=Array.from({length:64},(_,i)=>i).sort((a,b)=>cells[a][field]-cells[b][field]);
    let count=0;
    for(const i of order){
      count+=votes[i];
      if(100*count>=n*total)return cells[i][field];
    }
  };
  const weights=votes.map(n=>n/total);
  const avg=i=>dot(weights,cells.map(c=>c[i]));
  const value=64*q(0,50),detail=1.55*40*avg(3);
  const target=[value,Math.hypot(64*q(0,95)-value,detail),Math.hypot(value-64*q(0,5),detail),
    32*q(1,50),medians[4]+value-medians[0]];
  const proxy=target.map((v,j)=>Math.fround(clamp((v-medians[j])/scales[j],-4,4)));
  const entropy=-weights.reduce((s,w)=>s+w*Math.log(Math.max(w,1e-8)),0)/Math.log(64);
  const quality=[Math.sqrt(total/2304),dot(weights,votes)/36,avg(2),avg(3),avg(4),avg(5),avg(6),
    entropy,+(label==='tree'),+(label==='building')].map(Math.fround);
  return {proxy,quality};
}

function shift(head,sample){
  const n=head?.kind==='affine'?2:head?.kind==='confidence'?10:0;
  if(!n||JSON.stringify(head.terms)!==JSON.stringify(fields.slice(-n)))return null;
  const q=sample.quality.slice(-n);
  const layer=p=>Array.isArray(p)&&p.length===2&&Array.isArray(p[0])&&p[0].length===5&&
    p[0].every(row=>finite(row,n))&&finite(p[1],5);
  if(!layer(head.slope)||!layer(head.bias))return null;
  const linear=(pair,i)=>dot(pair[0][i],q)+pair[1][i];
  const out=sample.proxy.map((x,i)=>x/(1+Math.exp(-clamp(linear(head.slope,i),-60,60)))+.4*Math.tanh(linear(head.bias,i)));
  return finite(out,5)?out:null;
}

function project(base,label,cells,votes,candidate){
  if(base?.basis!=='conditional'||base.version!=='1.4.0'||!names.every(k=>finite(base.bands?.[k],3))||
    ![.65,1].includes(candidate?.strength)||!Array.isArray(candidate.heads)||candidate.heads.length!==2)return base;
  const sample=summary(cells,votes,names.map(k=>base.bands[k][1]),label);
  if(!sample)return base;
  const pair=candidate.heads.map(h=>shift(h,sample));
  if(pair.some(x=>!x)||candidate.heads[0].kind!==candidate.heads[1].kind)return base;
  const bands={};
  for(const [i,key] of names.entries()){
    const d=.5*(pair[0][i]+pair[1][i])*scales[i]*candidate.strength;
    bands[key]=base.bands[key].map(v=>clamp(v+d,...bounds[i]));
  }
  return {...base,version:'1.6.0-research',bands};
}
module.exports={ownerVotes,features,summary,project};


if(require.main===module){
  // One local verification frame per process. Standard input is RGBA pixels,
  // the two categorical counts and numeric candidates. No IDs or targets.
  const payload=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
  if(payload.owner){
    const votes=ownerVotes(payload.owner,Buffer.from(payload.rgba,'base64'));
    process.stdout.write(JSON.stringify(votes));
    return;
  }
  const image={width:payload.w,height:payload.h,data:Buffer.from(payload.rgba,'base64')};
  const thor=require('../lib/thor');
  const baseline=thor.inspect(thor.prepare(image),payload.label);
  const cells=features(image);
  const out=project(baseline,payload.label,cells,payload.votes,payload.candidate);
  const values=x=>names.map(key=>x?.bands?.[key]);
  process.stdout.write(JSON.stringify({version:baseline?.version,before:values(baseline),after:values(out),cells}));
}
