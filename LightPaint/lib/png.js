'use strict';
// Read non-interlaced PNGs. Preview arithmetic uses the high byte of 16-bit samples.
// Re-encode pixels without EXIF, original paths, comments or XMP for the model.
const {deflateSync,inflateSync,crc32}=require('node:zlib');
const signature=Buffer.from([137,80,78,71,13,10,26,10]);
function chunk(type,data){
  const out=Buffer.alloc(data.length+12);
  out.writeUInt32BE(data.length,0);out.write(type,4,4,'ascii');data.copy(out,8);
  out.writeUInt32BE(crc32(out.subarray(4,-4)),out.length-4);
  return out;
}
function encode({width,height,data},mask){
  const header=Buffer.alloc(13);
  header.writeUInt32BE(width,0);header.writeUInt32BE(height,4);header[8]=8;header[9]=6;
  const stride=width*4+1,raw=Buffer.alloc(stride*height);
  for(let y=0;y<height;y++){
    const row=y*stride;
    if(mask){
      // White pixels on transparent. Only alpha is loaded into the native Photoshop mask.
      raw.fill(255,row+1,row+stride);
      for(let x=0;x<width;x++)raw[row+4+x*4]=mask[y*width+x];
    }else raw.set(data.subarray(y*width*4,(y+1)*width*4),row+1);
  }
  return Buffer.concat([signature,chunk('IHDR',header),chunk('IDAT',deflateSync(raw,{level:3})),chunk('IEND',Buffer.alloc(0))]);
}
function paeth(a,b,c){
  const x=Math.abs(b-c),y=Math.abs(a-c),z=Math.abs(a+b-2*c);
  return x<=y&&x<=z?a:y<=z?b:c;
}
function decode(bytes,expected=null){
  if(!bytes.subarray(0,8).equals(signature))throw Error('预览图不是有效 PNG');
  const width=bytes.readUInt32BE(16),height=bytes.readUInt32BE(20),channels=({0:1,2:3,4:2,6:4})[bytes[25]];
  const step=bytes[24]===16?2:1,ch=channels*step;
  const validSize=expected?width===expected.width&&height===expected.height&&width*height<=120000000:width<=4096&&height<=4096;
  if(!width||!height||!validSize||![8,16].includes(bytes[24])||bytes[28]||!ch)throw Error('预览图格式不受支持');
  const parts=[];
  for(let p=8;p+12<=bytes.length;){
    const n=bytes.readUInt32BE(p);
    if(n>bytes.length-p-12||crc32(bytes.subarray(p+4,p+n+8))!==bytes.readUInt32BE(p+n+8))throw Error('PNG 数据不完整');
    if(bytes.toString('ascii',p+4,p+8)==='IDAT')parts.push(bytes.subarray(p+8,p+8+n));
    p+=12+n;
  }
  const stride=width*ch+1,len=stride*height;
  const raw=inflateSync(Buffer.concat(parts),{maxOutputLength:len}),data=new Uint8ClampedArray(width*height*4);
  if(raw.length!==len)throw Error('PNG 尺寸不匹配');
  let i=0;
  for(let y=0;y<height;y++){
    const row=y*stride,filter=raw[row];
    if(filter>4)throw Error('PNG 滤波器无效');
    for(let p=row+1;p<row+stride;p++){
      const a=p>row+ch?raw[p-ch]:0,b=y?raw[p-stride]:0,c=y&&p>row+ch?raw[p-stride-ch]:0;
      raw[p]+=filter===1?a:filter===2?b:filter===3?(a+b)>>1:filter===4?paeth(a,b,c):0;
    }
    for(let p=row+1;p<row+stride;p+=ch){
      data[i++]=raw[p];data[i++]=channels<3?raw[p]:raw[p+step];data[i++]=channels<3?raw[p]:raw[p+2*step];
      data[i++]=channels%2?255:raw[p+ch-step];
    }
  }
  return {width,height,data};
}

// A single zlib stream spans every strip. Each IDAT chunk has its own CRC.
// Photoshop accepts an RGB PNG with a separate transparency channel at 8/16 bits.
async function writeMask(file,width,height,depth,strips){
  const {createWriteStream}=require('node:fs');
  const {createDeflate}=require('node:zlib');
  const {pipeline}=require('node:stream/promises');
  const header=Buffer.alloc(13),unit=depth===16?2:1;
  header.writeUInt32BE(width,0);header.writeUInt32BE(height,4);header[8]=depth;header[9]=6;
  async function* rows(){
    let n=0;
    for await(const strip of strips){
      if(strip.length%width||strip.BYTES_PER_ELEMENT!==unit)throw Error('蒙版数据格式不匹配。');
      const count=strip.length/width,stride=width*4*unit+1;
      const raw=Buffer.alloc(stride*count,255);
      for(let y=0,j=0;y<count;y++){
        const start=y*stride;
        raw[start]=0;
        for(let x=0,a=start+1+3*unit;x<width;x++,j++,a+=4*unit){
          const value=strip[j];
          if(unit===1)raw[a]=value;
          else{raw[a]=value>>>8;raw[a+1]=value&255;}
        }
      }
      n+=count;
      yield raw;
    }
    if(n!==height)throw Error('蒙版行数与原图不匹配。');
  }
  async function* chunks(source){
    yield signature;yield chunk('IHDR',header);
    for await(const buf of source)yield chunk('IDAT',buf);
    yield chunk('IEND',Buffer.alloc(0));
  }
  await pipeline(rows,createDeflate({level:2}),chunks,createWriteStream(file,{flags:'wx'}));
}

// The native Photoshop proof is converted to RGB 8-bit sRGB on a temporary
// merged duplicate. Stream its IDAT chunks and undo PNG prediction a row at
// a time, retaining the previous reconstructed scanline even across strips.
async function scanProof(file,{width,height},consume){
  if(![width,height].every(v=>Number.isInteger(v)&&v>0&&v<=30000)||width*height>120000000)
    throw Error('原尺寸校样大小无效。');
  const {open}=require('node:fs/promises');
  const {createInflate}=require('node:zlib');
  const {pipeline}=require('node:stream/promises');
  const check=ok=>{if(!ok)throw Error('原尺寸校样 PNG 不完整或格式不符。');};
  const handle=await open(file,'r');
  let channels,stride;
  async function read(n){
    const b=Buffer.allocUnsafe(n);
    for(let pos=0;pos<n;){
      const {bytesRead}=await handle.read(b,pos,n-pos,null);
      check(bytesRead);pos+=bytesRead;
    }
    return b;
  }
  async function* compressed(){
    check((await read(8)).equals(signature));
    let seenData=false,chunkNo=0;
    for(;;){
      const head=await read(8),n=head.readUInt32BE(0),type=head.toString('ascii',4,8);
      if(!chunkNo++)check(type==='IHDR');
      if(type==='IHDR')check(n===13&&chunkNo===1);
      if(type==='IEND')check(n===0&&seenData);
      let crc=crc32(head.subarray(4));
      for(let rest=n;rest>0;){
        const block=await read(Math.min(262144,rest));
        rest-=block.length;crc=crc32(block,crc);
        if(type==='IHDR'){
          check(block.readUInt32BE(0)===width&&block.readUInt32BE(4)===height&&block[8]===8&&
            [2,6].includes(block[9])&&!block[10]&&!block[11]&&!block[12]);
          channels=block[9]===2?3:4;
          stride=width*channels+1;
        }else if(type==='IDAT'){
          seenData=true;
          yield block;
        }
      }
      check(crc===(await read(4)).readUInt32BE(0));
      if(type==='IEND')return;
    }
  }
  async function rows(source){
    const rowPixels=width*4;
    const capacity=rowPixels*Math.min(height,128,Math.max(1,Math.floor(1048576/rowPixels)));
    const strip=Buffer.allocUnsafe(capacity);
    let next,prev,size=0,produced=0,y=0;
    for await(const bytes of source){
      if(!next){next=Buffer.allocUnsafe(stride);prev=Buffer.alloc(stride);}
      for(let i=0;i<bytes.length;){
        const n=Math.min(stride-size,bytes.length-i);
        bytes.copy(next,size,i,i+n);size+=n;i+=n;
        if(size<stride)continue;
        const filter=next[0];check(filter<=4&&y<height);
        if(filter)for(let j=1;j<stride;j++){
          const a=j>channels?next[j-channels]:0,b=prev[j],c=j>channels?prev[j-channels]:0;
          next[j]+=filter===1?a:filter===2?b:filter===3?(a+b)>>1:paeth(a,b,c);
        }
        if(channels===4){
          next.copy(strip,produced,1);produced+=rowPixels;
        }else for(let j=1;j<stride;j+=3){
          strip[produced++]=next[j];strip[produced++]=next[j+1];strip[produced++]=next[j+2];strip[produced++]=255;
        }
        [prev,next]=[next,prev];size=0;y++;
        // The callback consumes this view synchronously before we reuse it.
        if(produced===capacity||y===height){consume(strip.subarray(0,produced));produced=0;}
      }
    }
    check(size===0&&y===height);
  }
  try{
    await pipeline(compressed,createInflate({chunkSize:131072}),rows);
  }finally{await handle.close();}
}

module.exports={decode,encode,writeMask,scanProof};
