'use strict';
// A proof is local until the user explicitly requests a model review.
// It contains a bounded crop of the composite, never the PSD or a selection channel.
const P=require('../paint'),png=require('./png'),Native=require('./native');

function analyze(before,after,mask){
  const n=before.width*before.height;
  if(before.width!==after.width||before.height!==after.height||mask.length!==n)throw Error('局部试画尺寸不一致。');
  let clipped=0,near=0,total=0,darker=0,brighter=0,maskPixels=0,textureIn=0,textureOut=0,samples=0;
  const hist=new Uint32Array(256),diff=new Uint8ClampedArray(n*4),alpha=new Uint8ClampedArray(n*4);
  const w=before.width,b=before.data,a=after.data;
  const tone=(arr,j)=>.2126*arr[j]+.7152*arr[j+1]+.0722*arr[j+2];
  for(let i=0,j=0;i<n;i++,j+=4){
    const l=tone(b,j),r=tone(a,j),d=r-l;
    const delta=Math.round(Math.abs(d));
    hist[Math.min(255,delta)]++;
    if(d>1)brighter++;if(d< -1)darker++;
    total+=d;
    if(Math.max(a[j],a[j+1],a[j+2])>=255&&Math.max(b[j],b[j+1],b[j+2])<255)clipped++;
    if(Math.min(a[j],a[j+1],a[j+2])>=250&&Math.min(b[j],b[j+1],b[j+2])<250)near++;
    if(mask[i]>0)maskPixels++;
    if(i%w>0&&i>=w&&mask[i]>=8&&mask[i-1]>=8&&mask[i-w]>=8){
      textureIn+=Math.abs(l-tone(b,j-4))+Math.abs(l-tone(b,j-w*4));
      textureOut+=Math.abs(r-tone(a,j-4))+Math.abs(r-tone(a,j-w*4));
      samples++;
    }
    for(let c=0;c<3;c++){
      diff[j+c]=Math.abs(a[j+c]-b[j+c])*5;
      alpha[j+c]=mask[i];
    }
    diff[j+3]=255;alpha[j+3]=255;
  }
  let p95=0,sum=0;
  while(p95<255&&(sum+=hist[p95])<n*.95)p95++;
  const pct=x=>Math.round(x/n*100000)/1000;
  const metrics={pixels:n,brighterPct:pct(brighter),darkerPct:pct(darker),maskPct:pct(maskPixels),
    newClips:clipped,newNearWhite:near,meanLumaChange:+(total/n).toFixed(2),p95AbsoluteChange:p95,
    textureChangePct:samples>=100&&textureIn>samples*2?+(100*(textureOut/textureIn-1)).toFixed(2):null};
  return {metrics,delta:{width:w,height:before.height,data:diff},maskImage:{width:w,height:before.height,data:alpha}};
}
function request(src,body){
  const plan=P.validate(body.plan),index=body.index,gain=body.gain??100;
  if(!Number.isInteger(index)||!plan.layers[index]||!plan.layers[index].visible||!plan.layers[index].opacity)
    throw Error('请选择一个可见图层进行试画。');
  if(typeof body.clip!=='boolean'||body.clip&&!src.document.selection||!Number.isFinite(gain)||gain<=0||gain>100)
    throw Error('请检查整体强度与选区。');
  P.bindAreas(plan,src.image.apollo);
  const rect=Native.rectFor(src.document,body.focus);
  return {plan,index,gain,clip:body.clip,rect,token:src.token};
}
async function proof(studio,src,args){
  const {rect,index,plan,gain}=args;
  let result;
  if(src.token==='sample'||src.document.local){
    const original=src.native||{image:src.image};
    result={...Native.localRender(src,original,plan,rect,index,gain,false),engine:'local'};
  }else result=await studio.proof(args);
  const {before,after,mask,engine}=result;
  const {metrics,delta,maskImage}=analyze(before,after,mask);
  const box=Native.boxFor(src.document,rect);
  return {index,rect,box,metrics,engine,images:{
    before:png.encode(before),after:png.encode(after),mask:png.encode(maskImage),delta:png.encode(delta)}};
}
function clientView(p){
  return {...p,images:Object.fromEntries(Object.entries(p.images).map(([k,b])=>[k,b.toString('base64')]))};
}
function patch(args,view,edit){
  if(!Array.isArray(edit?.regions)||edit.regions.length>32||typeof edit.summary!=='string')throw Error('精修结果无效。');
  const plan=P.validate(args.plan);
  if(edit.regions.length){
    const layer=plan.layers[args.index];
    layer.patches=[...(layer.patches||[]),{box:view.box,regions:edit.regions.map(P.precision.currentStroke),after:layer.regions.length}];
  }
  return {plan:P.validate(plan),changed:edit.regions.length>0,summary:edit.summary.trim().slice(0,500)};
}
module.exports={analyze,request,proof,clientView,patch};
