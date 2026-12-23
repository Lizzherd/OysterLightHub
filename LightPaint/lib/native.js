'use strict';
// Full-size (or 1:1 crop) masks, produced in strips. The RGB reference never
// leaves the local worker. A preview mask is never enlarged for a PS write.
const fs=require('node:fs/promises'),path=require('node:path');
const png=require('./png'),P=require('../paint');

const MAX_PIXELS=120000000;
function checkSize({width,height}){
  if(![width,height].every(n=>Number.isSafeInteger(n)&&n>0&&n<=30000)||width*height>MAX_PIXELS)
    throw Error('当前原图渲染支持至多 1.2 亿像素，长边不超过 30000。可将需要精修的部分复制到较小的文档中。');
}
function rectFor(doc,focus={}){
  const size=focus.size??768,x=focus.x??500,y=focus.y??500;
  if(![x,y].every(n=>Number.isFinite(n)&&n>=0&&n<=1000)||!Number.isInteger(size)||size<128||size>1024)
    throw Error('精修窗口的中心或尺寸无效。');
  const width=Math.min(doc.width,size),height=Math.min(doc.height,size);
  const left=P.clamp(Math.round(doc.width*x/1000-width/2),0,doc.width-width);
  const top=P.clamp(Math.round(doc.height*y/1000-height/2),0,doc.height-height);
  return {left,top,width,height};
}
const boxFor=(doc,{left,top,width,height})=>[left*1000/doc.width,top*1000/doc.height,
  (left+width)*1000/doc.width,(top+height)*1000/doc.height];
function crop(img,rect){
  const {left,top,width,height}=rect;
  const data=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++){
    const off=((top+y)*img.width+left)*4;
    data.set(img.data.subarray(off,off+width*4),y*width*4);
  }
  return {width,height,data};
}

async function nativeSource(client,src,dir){
  const {document:doc,image}=src;
  checkSize(doc);
  if(doc.width===image.width&&doc.height===image.height){
    const clip=src.selected?png.decode(src.selected).data.filter((_,i)=>!(i%4)):null;
    return {image,clip};
  }
  if(src.native)return src.native;
  const preview=path.join(dir,'original.png'),selectionFile=path.join(dir,'selection-full.png');
  await client.run({action:'source',document:doc,preview,selectionFile,edge:Math.max(doc.width,doc.height)});
  const original=png.decode(await fs.readFile(preview),doc);
  const clip=doc.selection?png.decode(await fs.readFile(selectionFile),doc).data.filter((_,i)=>!(i%4)):null;
  const result={image:original,clip};
  // User edits invalidate the history id before any PS readback or write.
  if(doc.width*doc.height<=40000000)src.native=result;
  return result;
}

// Read a halo large enough for both 4-neighbour antialiasing and the
// complete distance feather. Return only the requested document pixels.
function nativeGate(layer,preview,image,rect){
  const map=preview.apollo,raw=map?.native;
  if(!raw||raw.width!==image.width||raw.height!==image.height||raw.data.length!==raw.width*raw.height*4)
    throw Error('Apollo 原图标注与当前文档不一致，请重新读取照片。');
  const short=Math.min(image.width,image.height);
  const feather=short*(layer.areas?.protectFeather||0)/1000;
  const gap=layer.areas?.fillGaps?P.gapLimits(short).extent:0;
  // The threshold must refer to the whole photo, even at strip seams.
  const margin=gap+Math.ceil(Math.max(feather,short*(layer.areas?.targetFeather||0)/1000))+2,l=Math.max(0,rect.left-margin),t=Math.max(0,rect.top-margin);
  const width=Math.min(image.width,rect.left+rect.width+margin)-l;
  const height=Math.min(image.height,rect.top+rect.height+margin)-t;
  const local=crop(raw,{left:l,top:t,width,height});
  const data=gap?crop(image,{left:l,top:t,width,height}).data:null;
  const gate=P.areaGate(layer,{width,height,data,apollo:{nodes:map.nodes,signature:map.signature,data:local.data}},feather,short);
  if(!gate)return null;
  const result=new gate.constructor(rect.width*rect.height);
  for(let y=0;y<rect.height;y++){
    const i=(rect.top+y-t)*width+rect.left-l;
    result.set(gate.subarray(i,i+rect.width),y*rect.width);
  }
  return result;
}
function frameFor(layer,preview,image=preview){
  if(layer.areas&&preview.apollo?.native){
    P.bindAreas({layers:[layer]},preview.apollo);
    if(layer.areas)return {gateRegion:rect=>nativeGate(layer,preview,image,rect)};
  }
  return {gate:layer.areas?P.areaGate(layer,preview):null,gateWidth:preview.width,gateHeight:preview.height};
}
function* strips(layer,image,frame,box,depth,stats,selection,block=512){
  const {left,top,width,height}=box;
  const Type=depth===16?Uint16Array:Uint8Array;
  const step=Math.min(block,Math.max(32,Math.floor(2500000/width)));
  for(let y=0;y<height;y+=step){
    const h=Math.min(height-y,step);
    const band=new Type(width*h);
    for(let x=0;x<width;x+=block){
      const w=Math.min(block,width-x);
      const mask=P.mask(layer,image,null,{...frame,width:w,height:h,left:left+x,top:top+y,depth});
      for(let row=0;row<h;row++){
        const segment=mask.subarray(row*w,row*w+w);
        band.set(segment,row*width+x);
        if(stats.coverage)continue;
        const offset=(top+y+row)*image.width+left+x;
        for(let k=0;k<segment.length;k++)if(segment[k]&&(!selection||selection[offset+k])){
          stats.coverage=true;break;
        }
      }
    }
    yield band;
  }
}

function spec(layer,file){
  const curve=layer.finish?.curve;
  const dynamic=P.precision.underlyingRange(layer.finish);
  return {file,name:P.photoshopName(layer),opacity:layer.opacity,blend:layer.blend,color:layer.color,nativeSize:true,
    ...(layer.adjustment?{adjustment:P.adjustments.valid(layer.adjustment)}:{}),
    ...(dynamic?{blendIf:[...dynamic]}:{}),
    ...(curve?.length?{curve:P.precision.curvePoints(curve),luminosity:layer.finish.luminosity}:{})};
}
async function renderFiles(src,original,plan,dir,clip,rect=null){
  const {document:doc,image:preview}=src,{image}=original;
  const selection=clip?original.clip:null;
  if(clip&&!selection)throw Error('当前文档没有选区。');
  const box=rect||{left:0,top:0,width:image.width,height:image.height};
  const depth=doc.depth===16?16:8,layers=[];
  for(const [index,layer] of plan.layers.entries()){
    if(!layer.visible||!layer.opacity)continue;
    const file=path.join(dir,'mask-'+index+'.png'),stats={coverage:false};
    const bands=strips(layer,image,frameFor(layer,preview,image),box,depth,stats,selection);
    await png.writeMask(file,box.width,box.height,depth,bands);
    if(stats.coverage)layers.push({...spec(layer,file),index});
  }
  return layers;
}
function localRender(src,original,plan,rect,index,gain,clip){
  const before=crop(original.image,rect),{width,height}=rect;
  before.depth=src.document?.depth??src.image.depth;
  before.profile=src.document?.profile??src.image.profile;
  const masks=plan.layers.map(layer=>P.mask(layer,original.image,null,{...rect,...frameFor(layer,src.image,original.image)}));
  let selection=null;
  if(clip){
    if(!original.clip)throw Error('当前文档没有选区。');
    selection=new Uint8Array(width*height);
    for(let y=0;y<height;y++){
      const start=(y+rect.top)*original.image.width+rect.left;
      selection.set(original.clip.subarray(start,start+width),y*width);
    }
  }
  const data=P.composite(before,plan.layers,masks,gain,selection);
  const mask=masks[index];
  if(selection)for(let i=0;i<mask.length;i++)mask[i]=Math.round(mask[i]*selection[i]/255);
  return {before,after:{width,height,data},mask};
}

module.exports={checkSize,rectFor,boxFor,crop,nativeSource,renderFiles,localRender,strips,frameFor,nativeGate};
