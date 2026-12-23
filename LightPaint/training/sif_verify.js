'use strict';
// Audit-only stream. No coordinates or images are read or written.
const {compile}=require('../lib/sif');
const reader=require('node:readline').createInterface({input:process.stdin,crlfDelay:Infinity});
let predict;
reader.on('line',line=>{
  const item=JSON.parse(line);
  if(!predict){
    predict=compile(item.model);
    if(!predict)throw Error('Sif model rejected');
    return;
  }
  const [x,before]=item,rows=predict(x);
  const next=rows?rows.map((r,i)=>r||before[i]):before;
  process.stdout.write(JSON.stringify(next)+'\n');
});
