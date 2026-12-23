'use strict';
// Public A2D2 front-centre RGB and individual pixel annotations. Keep all
// original material in the private research directory. Never extract archives.
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const {setTimeout: pause} = require('node:timers/promises');
const host = 'https://audi-autonomous-driving-dataset.s3.eu-central-1.amazonaws.com/';
const prefix = 'camera_lidar_semantic/';
const splits = {
  train: ['20180807', '20180925', '20181008', '20181108'],
  development: ['20180810', '20181016'],
  audit: ['20181107', '20181204'],
};
const digest = (data) => crypto.createHash('sha256').update(data).digest('hex');

async function get(key, cap) {
  for (let n = 0; ; n++) {
    try {
      const res = await fetch(host + key, {redirect:'error',signal:AbortSignal.timeout(55000)});
      if (!res.ok) {
        const err = new Error('A2D2 HTTP ' + res.status);
        err.stop = res.status < 500;
        throw err;
      }
      if (+res.headers.get('content-length') > cap) throw new Error('A2D2 payload too large');
      const data = Buffer.from(await res.arrayBuffer());
      if (!data.length || data.length > cap) throw new Error('Unexpected payload');
      return data;
    } catch (err) {
      if (err.stop || n >= 2) throw err;
      await pause(1200 * (n + 1));
    }
  }
}

async function listKeys(folder, delimiter=false) {
  const keys = [];
  let cursor;
  do {
    const q = new URLSearchParams({'list-type':'2',prefix:folder,'max-keys':'1000'});
    if (delimiter) q.set('delimiter','/');
    if (cursor) q.set('continuation-token',cursor);
    const xml = (await get('?' + q, 6<<20)).toString('utf8');
    for (const row of xml.matchAll(delimiter ? /<CommonPrefixes><Prefix>([^<]+)<\/Prefix>/g : /<Key>([^<]+)<\/Key>/g)) keys.push(row[1]);
    cursor = xml.match(/<NextContinuationToken>([^<]+)<\/NextContinuationToken>/)?.[1];
    if (!cursor && xml.includes('<IsTruncated>true')) throw new Error('Truncated sequence');
  } while (cursor);
  return keys.sort();
}

async function enumerate() {
  const seq = (await listKeys(prefix,true)).map(k=>k.slice(prefix.length,-1));
  if (seq.length!==23 || seq.some(k=>!/^\d{8}_\d{6}$/.test(k))) throw new Error('A2D2 sequences changed');
  const rows = [];
  for (const folder of seq) {
    const split = Object.keys(splits).find(k=>splits[k].includes(folder.slice(0,8)));
    if (!split) throw new Error('Unexpected acquisition date');
    const base = prefix + folder + '/label/cam_front_center/';
    const keys = (await listKeys(base)).filter(k=>k.startsWith(base) && /^\d{14}_label_frontcenter_\d+\.png$/.test(k.slice(base.length)));
    if (keys.length<8) throw new Error('A2D2 sequence incomplete ' + folder);
    for (let i=0; i<8; i++) {
      const label=keys[Math.floor((i+0.5)*keys.length/8)];
      const image=label.replace('/label/','/camera/').replace('_label_','_camera_');
      rows.push({split,folder,key:folder+'_'+i,image,label});
    }
    console.log('A2D2',folder,split,keys.length);
  }
  return rows;
}

async function inventory(dir, name, data) {
  const target=path.join(dir,name);
  const bytes=Buffer.from(JSON.stringify(data,null,2)+'\n');
  try {
    const old=await fs.readFile(target);
    if (!old.equals(bytes)) throw new Error('Existing index changed');
  } catch (err) {
    if (err.code!=='ENOENT') throw err;
    await fs.writeFile(target,bytes,{flag:'wx'});
  }
}

async function acquire(parent, audit=false) {
  if (!parent) throw new Error('Supply a local-only research root');
  const base=await fs.realpath(parent);
  const project=path.resolve(__dirname,'../..');
  if (!path.relative(project,base).startsWith('..') && !path.isAbsolute(path.relative(project,base))) throw new Error('Private folder required');
  const dir=path.join(base,'eous-hd');
  for (const name of ['camera','label']) await fs.mkdir(path.join(dir,name),{recursive:true});
  if (audit) {
    const lock=JSON.parse(await fs.readFile(path.join(dir,'lock.json'),'utf8'));
    if (!lock.passed || lock.stage!=='locked') throw new Error('No passing development candidate');
  }
  const rows=await enumerate();
  await inventory(dir,'sources.json',rows);
  const classes=JSON.parse((await get(prefix+'class_list.json',1<<16)).toString('utf8'));
  await inventory(dir,'classes.json',classes);
  const selected=audit ? rows.filter(r=>r.split==='audit') : rows;
  const result=[];
  for (const row of selected) {
    const files=audit?['label']:(row.split==='audit'?['image']:['image','label']);
    const info={key:row.key};
    for (const kind of files) {
      const target=path.join(dir,kind==='image'?'camera':'label',row.key+'.png');
      let data;
      try {
        data=await fs.readFile(target);
      } catch (err) {
        if (err.code!=='ENOENT') throw err;
        data=await get(row[kind],10<<20);
        if (data.length<24 || data.readUInt32BE(0)!==0x89504e47 || data.readUInt32BE(16)!==1920 || data.readUInt32BE(20)!==1208) throw new Error('Unexpected PNG header');
        await fs.writeFile(target+'.partial',data);
        await fs.rename(target+'.partial',target);
      }
      info[kind]=digest(data);
    }
    result.push(info);
    if (result.length%8===0) console.log('A2D2 fetched',result.length,'of',selected.length);
  }
  await inventory(dir,audit?'audit_files.json':'files.json',result);
}
if (require.main===module) acquire(process.argv[2],process.argv[3]==='audit').catch(err=>{console.error(err);process.exitCode=1;});
