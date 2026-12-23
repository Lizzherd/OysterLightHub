'use strict';
// Optional, resumable retrieval of the fixed Open Images V7 sample in thor_open.py.
// Node's HTTPS stack, public CVDF S3 objects only, no external path or URL from metadata.
const fs=require('node:fs/promises');
const path=require('node:path');
const {setTimeout:pause}=require('node:timers/promises');

async function fetchAll(dir) {
  const manifest=await fs.readFile(path.join(dir,'candidates.ndjson'),'utf8');
  const items=manifest.trim().split(/\r?\n/).map(x=>JSON.parse(x));
  if(items.length>1450||items.some(x=>!/^[0-9a-f]{16}$/.test(x.id)||
      !['test','validation'].includes(x.subset)||x.file!=='images/'+x.id+'.jpg')||
      new Set(items.map(x=>x.id)).size!==items.length)throw Error('Review the study manifest.');
  const counts={cached:0,saved:0,skipped:0,failed:0};
  let cursor=0,bytes=0,done=0,stop=false;
  async function worker(){
    while(!stop&&cursor<items.length){
      const {id,subset,file}=items[cursor++];
      const dest=path.join(dir,file);
      if((await fs.stat(dest).catch(()=>null))?.size>0){counts.cached++;done++;continue;}
      if(bytes>4700000000){stop=true;throw Error('Reached the download budget.');}
      const url='https://s3.amazonaws.com/open-images-dataset/'+subset+'/'+id+'.jpg';
      let status='failed';
      for(let attempt=0;attempt<2&&!stop;attempt++){
        try{
          const r=await fetch(url,{
            headers:{'User-Agent':'OysterLightLab/1.0 (open image lighting audit)'},
            signal:AbortSignal.timeout(24000),redirect:'error'
          });
          if([401,403,429].includes(r.status)){
            stop=true;
            await r.body?.cancel();
            throw Error('Paused due to HTTP '+r.status);
          }
          if(!r.ok||Number(r.headers.get('content-length'))>3200000){
            await r.body?.cancel();
            if(r.status>=500){await pause(1300);continue;}
            status='skipped';break;
          }
          const parts=[];let n=0;
          for await(const chunk of r.body){
            n+=chunk.length;bytes+=chunk.length;
            if(n>3200000)break;
            parts.push(chunk);
          }
          const data=Buffer.concat(parts);
          if(n>3200000||n<32||data.readUIntBE(0,3)!==0xffd8ff){status='skipped';break;}
          await fs.writeFile(dest+'.partial',data);
          await fs.rename(dest+'.partial',dest);
          status='saved';break;
        }catch(e){
          if(stop)throw e;
          if(attempt===0)await pause(1800);
        }
      }
      counts[status]++;done++;
      if(done%100===0)console.log({done,bytes,...counts});
      if(counts.failed>15){stop=true;throw Error('Too many transport errors. Check connection.');}
      await pause(395);
    }
  }
  await Promise.all([worker(),worker()]);
  console.log({done,bytes,...counts});
}
if(require.main===module)fetchAll(process.argv[2]).catch(e=>{console.error(e.message);process.exitCode=1;});
