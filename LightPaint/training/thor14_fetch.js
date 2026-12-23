'use strict';
// Only the first 8,000 JPEG entries in the official ADE training archive,
// its category index, training masks and ZIP directory. No validation photos.
const fs=require('node:fs');
const path=require('node:path');
const {createHash}=require('node:crypto');
const {setTimeout:pause}=require('node:timers/promises');
const source='https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip';
const parts=[
  ['directory.bin',961539833,967382037,'d43af205ed4bc6deb52c32d83a2110735937688ef27f1e551f5442484d21ac04'],
  ['pictures.bin',0,311902964,'de83ea283c0f8861256988313ac1da988ed690cd8f1aded7aa8cf19b3d69f1f4'],
  ['masks.bin',878869299,961539833,'001cfa4801755018c822600cb3db4f0e419125036cb8eb9df54c565f881fb427']
];
async function fetchRange(start,end) {
  for(let retry=0;retry<3;retry++) {
    const r=await fetch(source,{headers:{Range:'bytes='+start+'-'+(end-1)},
      signal:AbortSignal.timeout(70000),redirect:'error'});
    if(r.status>=500) {await r.body?.cancel();await pause(1800);continue;}
    if(r.status!==206||r.headers.get('content-range')!=='bytes '+start+'-'+(end-1)+'/967382037') {
      await r.body?.cancel();throw Error('Expected a public ZIP range, got '+r.status);
    }
    const buf=Buffer.from(await r.arrayBuffer());
    if(buf.length===end-start)return buf;
  }
  throw Error('Incomplete range, retry later.');
}
async function acquire(folder,sourceParts=parts){
  if(!folder)throw Error('Specify a private research directory.');
  fs.mkdirSync(folder,{recursive:true});
  const root=fs.realpathSync(path.join(__dirname,'..','..'));
  const rel=path.relative(root,fs.realpathSync(folder));
  if(!(rel.startsWith('..'+path.sep)||path.isAbsolute(rel)))throw Error('Use a directory outside the project.');
  for(const [name,from,to,expected] of sourceParts){
    const dest=path.join(folder,name);
    if(!fs.existsSync(dest)) {
      const tmp=dest+'.partial';
      let at=fs.existsSync(tmp)?fs.statSync(tmp).size:0;
      if(at>to-from||at%5000000!==0&&at!==to-from)throw Error('Invalid partial range');
      for(let j=from+at;j<to;j+=5000000){
        const buf=await fetchRange(j,Math.min(j+5000000,to));
        fs.appendFileSync(tmp,buf);
        at+=buf.length;
        if(at%25000000===0||j===from)console.log(name,at,'of',to-from);
        await pause(130);
      }
      fs.renameSync(tmp,dest);
    }
    const digest=createHash('sha256');
    for await(const b of fs.createReadStream(dest))digest.update(b);
    const got=digest.digest('hex');
    console.log(name,fs.statSync(dest).size,got);
    if(fs.statSync(dest).size!==to-from||got!==expected)throw Error('Archive changed');
  }
}
module.exports={acquire};
if(require.main===module)acquire(process.argv[2]).catch(err=>{console.error(err.message);process.exitCode=1;});
