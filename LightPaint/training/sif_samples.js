'use strict';
// Private binary stream from sif_samples.py. One size-prefixed header followed
// by RGB bytes. Only the feature vector travels back; no images are persisted.
const fs=require('node:fs');
const S=require('../lib/sif');
const read=n=>{
  const out=Buffer.allocUnsafe(n);
  for(let done=0;done<n;){
    const got=fs.readSync(0,out,done,n-done,null);
    if(!got)throw Error('Incomplete photo');
    done+=got;
  }
  return out;
};
function unpack(data,n){return n===0?null:JSON.parse(data.toString('utf8'));}
process.stdout.write(JSON.stringify({protocol:S.protocol,names:S.names,targets:S.targets})+'\n');
for(;;){
  const count=read(4).readUInt32LE();
  if(!count)break;
  if(count>4096)throw Error('Invalid header size');
  const face=unpack(read(count),count),{width,height}=face;
  if(!Number.isInteger(width)||!Number.isInteger(height)||Math.min(width,height)<1||width*height>30000000){
    throw Error('Invalid dimensions');
  }
  const data=read(3*width*height),x=S.features({data,width,height},face);
  fs.writeSync(1,JSON.stringify(x)+'\n');
}
