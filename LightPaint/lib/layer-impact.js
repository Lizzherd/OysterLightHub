'use strict';
// Estimate which existing layer can affect a probe. Hold every other layer
// fixed, including their order, masks and nonlinear interactions. Only the
// complete current stack is measured in the Photoshop proof.
const P=require('../paint'),png=require('./png');
const round=v=>Math.round(v*100)/100;
const luma=(a,i)=>.2126*a[i]+.7152*a[i+1]+.0722*a[i+2];
const limit=256;
function samples(image,items){
  const {width:w,height:h,data}=image,indices=[],groups=[];
  for(const p of P.validProbes(items)){
    const cx=p.x*w/1000,cy=p.y*h/1000,r=Math.max(1,p.radius*Math.min(w,h)/1000);
    const selected=[];
    for(let y=Math.max(0,Math.floor(cy-r));y<Math.min(h,cy+r);y++){
      for(let x=Math.max(0,Math.floor(cx-r));x<Math.min(w,cx+r);x++){
        const index=y*w+x;
        if(data[index*4+3]&&(x+.5-cx)**2+(y+.5-cy)**2<=r*r)selected.push(index);
      }
    }
    // The sample must have area. Very small circles remain in the PS readings.
    if(selected.length<4)continue;
    const from=indices.length,n=Math.min(limit,selected.length);
    for(let i=0;i<n;i++)indices.push(selected[Math.floor((i+.5)*selected.length/n)]);
    groups.push({from,to:indices.length,role:p.role});
  }
  return {indices,groups};
}
function gather(frame,indices){
  const data=new Uint8ClampedArray(indices.length*4);
  for(let i=0;i<indices.length;i++){
    const k=indices[i]*4;
    data.set(frame.data.subarray(k,k+4),i*4);
  }
  return data;
}
// Local contrast can disappear even when a layer preserves average brightness.
// Only attribute it where the original has detail and the approximation predicts
// the spread of the actual, sampled Photoshop result as well as its mean.
function spread(data,group){
  let sum=0,squared=0;
  const n=group.to-group.from;
  for(let j=group.from*4;j<group.to*4;j+=4){
    const v=luma(data,j);sum+=v;squared+=v*v;
  }
  return Math.sqrt(Math.max(0,squared/n-(sum/n)**2));
}
function estimate(src,proof,plan,gain,clip){
  const image=src.image;
  if(!image||proof.width!==image.width||proof.height!==image.height)throw Error('校样和原片的尺寸不一致。');
  if(!Number.isFinite(gain)||gain<=0||gain>100)throw Error('整体强度无效。');
  const {indices,groups}=samples(image,plan.probes);
  if(!groups.length||clip&&!src.selected)return [];
  const original=gather(image,indices),observed=gather(proof,indices);
  const layers=plan.layers,points={data:original,width:indices.length,height:1,depth:src.document?.depth??image.depth,profile:src.document?.profile??image.profile};
  const selection=clip?png.decode(src.selected,image):null;
  const selected=selection?Uint8Array.from(indices,i=>selection.data[i*4]):null;
  // Each full-resolution preview mask exists only until the probes are gathered.
  // If a brush is hidden or entirely outside the selection, it cannot influence a probe.
  const masks=layers.map(layer=>{
    if(!layer.visible||!layer.opacity)return null;
    const mask=P.mask(layer,image);
    const m=Uint8Array.from(indices,i=>mask[i]);
    return m.some((v,i)=>v&&(!selected||selected[i]))?m:null;
  });
  const active=layers.map((l,i)=>masks[i]?l:{...l,visible:false});
  const render=omit=>P.composite(points,active.map((l,i)=>i===omit?{...l,visible:false}:l),masks,gain,selected);
  const whole=render(-1);
  const reliable=[];
  for(const group of groups){
    const {from,to}=group;
    let error=0,bias=0,partial=0;
    for(let j=from;j<to;j++){
      const i=j*4;
      if(original[i+3]!==255||observed[i+3]!==255)partial++;
      bias+=luma(whole,i)-luma(observed,i);
      for(let k=i;k<i+3;k++)error+=Math.abs(whole[k]-observed[k]);
    }
    const n=to-from,mae=error/(n*3);
    // A poor composite approximation cannot support naming a responsible layer.
    if(partial||mae>3||Math.abs(bias)>2*n)continue;
    const row={...group,mae,items:[]};
    if(group.role==='texture'&&n>=24){
      const before=spread(original,group),after=spread(observed,group),estimated=spread(whole,group);
      if(before>=6&&after<before*.85&&Math.abs(estimated-after)<=Math.min(1.5,before*.08)){
        row.detail={before,estimated,error:Math.abs(estimated-after)};
      }
    }
    reliable.push(row);
  }
  if(!reliable.length)return [];
  for(let layer=0;layer<active.length;layer++){
    if(!masks[layer])continue;
    const without=render(layer);
    for(const g of reliable){
      let y=0,warm=0;
      for(let j=g.from*4;j<g.to*4;j+=4){
        y+=luma(whole,j)-luma(without,j);
        warm+=whole[j]-whole[j+2]-without[j]+without[j+2];
      }
      const n=g.to-g.from,delta=round(y/n),redMinusBlue=round(warm/n);
      const item={layer:layer+1,delta,redMinusBlue};
      let size=Math.max(Math.abs(delta),Math.abs(redMinusBlue)*.55);
      if(g.detail){
        const diff=g.detail.estimated-spread(without,g);
        const pts=round(100*diff/g.detail.before);
        if(Math.abs(diff)>=Math.max(.5,2*g.detail.error)&&Math.abs(pts)>=5){
          item.contrastPoints=pts;
          // Ensure a likely contrast loss isn't hidden by a broad exposure change.
          size=Math.max(size,Math.abs(pts));
        }
      }
      if(item.contrastPoints!==undefined||size>=Math.max(.7,1.5*g.mae))g.items.push({...item,size});
    }
  }
  return reliable.filter(g=>g.items.length).map(g=>({
    role:g.role,samples:g.to-g.from,previewMAE:round(g.mae),
    contributions:g.items.sort((a,b)=>b.size-a.size||a.layer-b.layer).slice(0,2)
      .map(({size,...item})=>item)
  }));
}
// Describe large coverage losses at the requested points separately from
// simulated channel changes. A valid protection must never be removed just
// because it is effective.
function limits(src,plan,gain,clip){
  const image=src.image,points=P.validProbes(plan.probes).filter(p=>
    ['lit','shade','cheek','cheek2','neck','texture','contact','nearBounce','farBounce'].includes(p.role));
  if(!points.length||clip&&!src.selected)return [];
  const selected=clip?png.decode(src.selected,image).data.filter((_,i)=>!(i%4)):null;
  const masks=plan.layers.map(l=>l.visible&&l.opacity?P.mask(l,image):null);
  const blocked=[];
  for(const [i,l]of plan.layers.entries()){
    if(!masks[i])continue;
    const gate=l.areas?P.areaGate({...l},image):null;
    for(const p of points){
      const result=P.traceMask(image,plan.layers,masks,i,p,gain,selected,gate);
      if(!result||result.samples<4||result.steps[0].value<18)continue;
      const traces=result.steps,base=traces[0].value;
      const pre=traces.find(s=>s.key==='area')?.value??base;
      const end=traces.find(s=>s.key==='selection')?.value??traces[traces.findIndex(s=>s.key==='opacity')-1].value;
      if(pre<.6*base||end>.5*pre||pre-end<12)continue;
      const steps=Object.fromEntries(traces.map(s=>[s.key,s.value]));
      if('selection'in steps||'color'in steps){
        const idx=traces.findIndex(s=>s.key==='selection'||s.key==='color');
        if(traces[idx].value<traces[idx-1].value*.85)continue;
      }
      blocked.push({role:p.role,layer:i+1,steps,loss:pre-end});
    }
  }
  return blocked.sort((a,b)=>b.loss-a.loss).slice(0,7)
    .map(({role,layer,steps})=>({role,layer,steps}));
}
module.exports={estimate,limits};
