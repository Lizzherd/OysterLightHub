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

module.exports={decode,encode,writeMask};
