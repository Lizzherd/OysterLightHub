'use strict';
// Separate fine-grained challenge material. Fetch only the public sample link
// listed on the Dataset Ninja RELLIS-3D RGB page. No archive extraction.
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const page = 'https://cdn.datasetninja.com/rellis-3d-rgb';
const size = 517898240;

async function sample(root) {
  const base=await fs.realpath(root);
  const rel=path.relative(path.resolve(__dirname,'../..'),base);
  if (!(path.isAbsolute(rel)||rel.startsWith('..'+path.sep))) throw new Error('Local research folder only');
  const folder=path.join(base,'eous-hd');
  await fs.mkdir(folder,{recursive:true});
  const link=await fetch(page,{signal:AbortSignal.timeout(25000)});
  if (!link.ok) throw new Error('Dataset index unavailable');
  const match=(await link.text()).match(/"([^"]+?\.tar)",517898240,/);
  if (!match) throw new Error('Published sample changed');
  const url=new URL(match[1],page);
  if (url.origin!=='https://assets.supervisely.com') throw new Error('Unexpected host');
  const dest=path.join(folder,'woodland.tar');
  const temp=dest+'.partial';
  const chunk=5*1024*1024;
  let done=await fs.stat(dest).then(r=>r.size,()=>0);
  if (!done) {
    let at=await fs.stat(temp).then(r=>r.size,()=>0);
    if (at>size || (at%chunk && at!==size)) throw new Error('Incorrect partial file');
    while(at<size) {
      const last=Math.min(size-1,at+chunk-1);
      const reply=await fetch(url,{headers:{Range:'bytes='+at+'-'+last},signal:AbortSignal.timeout(50000),redirect:'error'});
      if(reply.status!==206 || reply.headers.get('content-range')!=='bytes '+at+'-'+last+'/'+size) throw new Error('Sample range not available');
      const bytes=Buffer.from(await reply.arrayBuffer());
      if(bytes.length!==last-at+1)throw new Error('Partial transfer');
      await fs.appendFile(temp,bytes);
      at+=bytes.length;
      if(at%(chunk*20)===0)console.log('RELLIS-3D sample',at,size);
    }
    await fs.rename(temp,dest);
    done=size;
  }
  const hash=crypto.createHash('sha256');
  for await (const data of require('node:fs').createReadStream(dest))hash.update(data);
  if (done!==size)throw new Error('Unexpected sample size');
  console.log('Private RELLIS-3D sample digest',hash.digest('hex'));
}
if(require.main===module) sample(process.argv[2]).catch(err=>{console.error(err.message);process.exitCode=1});
