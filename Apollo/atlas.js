'use strict';
// An optional local replay file contains categorical labels, never RGB pixels,
// landmarks, commands or file names. Check both grids against the current
// snapshot before allowing any stored layer restriction to bind.
const {createHash}=require('node:crypto');
const png=require('../LightPaint/lib/png');
const format='OysterLightLab/ApolloSnapshot/1';
const hash=x=>createHash('sha256').update(x).digest('hex');
const bad=()=>{throw Error('标注快照与这张原图或蒙版不匹配。请在原照片上载入对应的方案。');};
const isSha=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);

function sourceId(src,native){
  const id=hash(src.pixels);
  if(!native)return id;
  const {width:w,height:h,data}=native;
  if(![w,h].every(v=>Number.isSafeInteger(v)&&v>=32&&v<=30000)||w*h>120000000||
    !ArrayBuffer.isView(data)||data.byteLength!==w*h*4||data.BYTES_PER_ELEMENT!==1||
    src.document&&(w!==src.document.width||h!==src.document.height))bad();
  return createHash('sha256').update(id+'|'+w+'x'+h+'|').update(data).digest('hex');
}

function exportMap(result){
  const {sourceId,report,native}=result;
  if(!sourceId||!report)bad();
  return {format,sourceId,report,...(native?{native}:{})};
}

const token=(x,n=48)=>{
  if(typeof x!=='string'||!x.length||x.length>n||!/^[\p{L}\p{N} ·（）()、，\/_-]+$/u.test(x))bad();
  return x;
};
function number(x,a,b){
  if(typeof x!=='number'||!Number.isFinite(x)||x<a||x>b)bad();
  return x;
}
function array(x,len,limit=1000){
  if(!Array.isArray(x)||x.length!==len)bad();
  return x.map(v=>number(v,0,limit));
}
function metadata(report){
  if(!Array.isArray(report.materials)||report.materials.length>100||!report.materials.length||
     !Array.isArray(report.nodes)||report.nodes.length>250)bad();
  const materials=report.materials.map((v,i)=>{
    if(!v||v.id!==i)bad();
    return {id:i,key:token(v.key,24),label:token(v.label)};
  });
  const nodes=report.nodes.map((n,k)=>{
    if(!n||n.id!==k+1||!Number.isInteger(n.parent)||n.parent<0||n.parent>k||
      n.parent&&report.nodes[n.parent-1].parent||
      !['scene','instance','person','part','detail','surface'].includes(n.kind)||
      !Array.isArray(n.materials)||n.materials.length>3)bad();
    return {id:n.id,parent:n.parent,label:token(n.label),name:token(n.name,80),kind:n.kind,
      box:array(n.box,4),anchor:array(n.anchor,2),luma:array(n.luma,3,255),
      confidence:number(n.confidence,0,1),coverage:number(n.coverage,0,100),
      needsReview:!!n.needsReview,localCandidate:!!n.localCandidate,
      materials:n.materials.map(m=>{
        if(!m||!Number.isSafeInteger(m.id)||!materials[m.id])bad();
        return {...materials[m.id],share:number(m.share,0,1),confidence:number(m.confidence,0,1),
                uncertain:!!m.uncertain,conflict:!!m.conflict};
      })};
  });
  return {nodes,materials};
}

function replay(src,original,archive){
  const r=archive?.report;
  if(archive?.format!==format||!r||r.format!=='OysterLightLab/Apollo/1'||!isSha(r.signature)||
    !!original!==!!archive.native||archive.sourceId!==sourceId(src,original)||
    r.width!==src.image.width||r.height!==src.image.height)bad();
  const {nodes,materials}=metadata(r);
  const valid=new Int16Array(256).fill(-1);
  valid[0]=0;
  for(const n of nodes)valid[n.id]=n.parent;
  const key=createHash('sha256');
  function decode(entry,dims){
    if(entry.width!==dims.width||entry.height!==dims.height||typeof entry.mask!=='string'||
      entry.mask.length>30000000||!/^[a-zA-Z0-9+/]+={0,2}$/.test(entry.mask))bad();
    const bytes=Buffer.from(entry.mask,'base64');
    if(bytes.length<32||bytes[24]!==8||bytes[25]!==2)bad();
    // Accept only an ordinary three-channel label PNG. Drop any ancillary
    // chunks from user-supplied files instead of re-exporting hidden payloads.
    for(let p=8;p<bytes.length;){
      if(p+12>bytes.length||!['IHDR','IDAT','IEND'].includes(bytes.toString('ascii',p+4,p+8)))bad();
      p+=12+bytes.readUInt32BE(p);
      if(p>bytes.length)bad();
    }
    const decoded=png.decode(bytes,dims),a=decoded.data;
    const line=Buffer.allocUnsafe(dims.width*3);
    for(let y=0,i=0;y<dims.height;y++){
      for(let j=0;j<line.length;i+=4){
        const o=a[i],part=a[i+1],m=a[i+2];
        if(valid[o]!==0||part&&(!o||valid[part]!==o)||m>=materials.length)bad();
        line[j++]=o;line[j++]=part;line[j++]=m;
      }
      key.update(line);
    }
    return decoded;
  }
  const view=decode(r,src.image);
  key.update('['+nodes.map(n=>"('"+n.label+"', "+n.parent+')').join(', ')+']');
  let native;
  if(original){
    key.update('|'+original.width+'x'+original.height+'|');
    native=decode(archive.native,original);
  }
  const signature=hash(archive.sourceId+key.digest('hex'));
  if(signature!==r.signature)bad();
  const report={format:r.format,version:token(r.version.replace(/\./g,'_')).replace(/_/g,'.'),
    width:r.width,height:r.height,nodes,materials,signature,mask:r.mask,coverage:number(r.coverage,0,100),
    channels:['object','part','material'],seconds:0,restored:true};
  if(native){
    const {rows,columns,tiles}=r.refinement||{};
    if(![rows,columns,tiles].every(v=>Number.isSafeInteger(v)&&v>0&&v<=10000)||rows*columns!==tiles)bad();
    report.refinement={mode:'global+tiles',width:native.width,height:native.height,tiles,rows,columns,pixels:native.width*native.height,
      candidates:nodes.filter(n=>n.localCandidate).map(n=>n.id)};
  }
  return {report,sourceId:archive.sourceId,native:original?{width:native.width,height:native.height,mask:archive.native.mask}:undefined,
    map:{signature,data:view.data,nodes,materials,native}};
}

module.exports={sourceId,exportMap,replay};
