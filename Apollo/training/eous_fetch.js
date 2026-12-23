'use strict';
// Optional partial retrieval of the MIT Scene Parsing Benchmark validation set.
// Never request the full training set or write to the repository.
const fs = require('node:fs');
const path = require('node:path');
const {createHash} = require('node:crypto');
const {setTimeout: delay} = require('node:timers/promises');
const source = 'https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip';
const size = 967382037;
const parts = [
  ['directory.bin',961539833,size,'d43af205ed4bc6deb52c32d83a2110735937688ef27f1e551f5442484d21ac04'],
  ['validation.bin',790461442,878869690,'c1cd9071438c206dd7edf35e49f1b636d8fb592d54f28e56bb9ec3d03cfc0084']
];

async function readRange(start,end) {
  const r = await fetch(source,{
    headers:{Range:'bytes='+start+'-'+(end-1)}, signal:AbortSignal.timeout(60000),redirect:'error'
  });
  if (r.status!==206 || r.headers.get('content-range')!=='bytes '+start+'-'+(end-1)+'/'+size) {
    await r.body?.cancel();
    throw Error('Expected a public ZIP range, got '+r.status);
  }
  const bytes = Buffer.from(await r.arrayBuffer());
  if (bytes.length!==end-start) throw Error('Truncated download');
  return bytes;
}

async function prepare(folder) {
  if(!folder)throw Error('Specify a private local work directory.');
  fs.mkdirSync(folder,{recursive:true});
  const project = fs.realpathSync(path.join(__dirname,"..",".."));
  const relative = path.relative(project,fs.realpathSync(folder));
  if (!(relative.startsWith(".."+path.sep) || relative===".." || path.isAbsolute(relative)))
    throw Error("Store research data outside the repository.");
  for (const [name,begin,end,sha] of parts) {
    const file = path.join(folder,name);
    if (!fs.existsSync(file)) {
      const pending = file+'.partial';
      for (let j=begin; j<end; j+=5000000) {
        const last=Math.min(j+5000000,end);
        const data=await readRange(j,last);
        fs.writeFileSync(pending,data,{flag:j===begin?'w':'a'});
        await delay(100);
      }
      if(createHash('sha256').update(fs.readFileSync(pending)).digest('hex')!==sha)
        throw Error('Wrong source bytes.');
      fs.renameSync(pending,file);
    }
    if (createHash('sha256').update(fs.readFileSync(file)).digest('hex')!==sha)
      throw Error('Incorrect local data.');
    console.log('Verified',name);
  }
}
if(require.main===module)prepare(process.argv[2]).catch(e=>{console.error(e.message);process.exitCode=1;});
