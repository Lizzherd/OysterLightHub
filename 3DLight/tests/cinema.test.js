'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const M=require('../light'),C=M.cinema,O=require('../optics');
const source=require('../examples/portrait.json');
const directory=path.resolve(__dirname,'..');
const expected=['colorTemperature','direction','shadow','reflectionsAndLimits','lightQuality','keyToFill',
  'falloff','occlusion','surfaceResponse','highlightRollOff','visualCheck'];

test('each film style has detailed light cues and four unique reference stills',()=>{
  const data=fs.readFileSync(path.join(directory,'cinema-data.js'),'utf8');
  assert.ok(data.includes(JSON.stringify(require('../cinema.json'))),'run node build-data.js');
  assert.equal(C.none,'无');
  assert.equal(C.names[0],C.none);
  assert.ok(C.groups.length>=7);
  assert.deepEqual(C.names.slice(1),C.styles.map(s=>s.name));
  const notes=new Set(),urls=new Set(),photos=new Set();
  let installed=0;
  const distinct=new Map(expected.filter(k=>k!=='lightQuality').map(k=>[k,new Set()]));
  for(const group of C.summary())assert.ok(group.styles.length>=15,group.group);
  for(const s of C.styles){
    assert.equal(s.folder,'cinema/'+s.name+'/');
    assert.match(s.reading,/^https:\/\//);
    assert.equal(s.references.length,4,s.name);
    const lighting=s.lighting;
    for(const [key,seen] of distinct){
      const line=lighting[key];
      assert.equal(typeof line,'string',s.name+' '+key);
      assert.ok(line.length>6,s.name+' '+key);
      assert.ok(!seen.has(line),'duplicate '+s.name+' '+key);
      seen.add(line);
    }
    assert.ok(['软光','硬光','混合光'].includes(lighting.lightQuality.classification));
    assert.ok(lighting.lightQuality.apparentSource.length>8);
    for(const [i,f] of s.references.entries()){
      assert.equal(f.file,'0'+(i+1)+'.jpg');
      assert.ok(f.film&&f.originalTitle&&Number.isInteger(f.year));
      assert.ok(f.observe.length>=5);
      assert.match(f.gallery,/^https:\/\/film-grab\.com\//);
      assert.match(f.imageSource,/^https:\/\//);
      if(f.academyCinematography)assert.ok(f.awardUrl.endsWith(String(f.academyCinematography)));
      assert.ok(f.previewColors.length===3&&f.previewColors.every(c=>/^#[0-9a-f]{6}$/.test(c)));
      urls.add(f.imageSource);notes.add(f.observe);
      const pathToPhoto=path.join(directory,s.folder,f.file);
      if(!fs.existsSync(pathToPhoto)&&process.env.OYSTER_REQUIRE_MEDIA!=='1')continue;
      installed++;
      const bytes=fs.readFileSync(pathToPhoto);
      assert.ok(bytes.length>1000);
      assert.equal(bytes.readUInt16BE(0),0xffd8);
      assert.equal(bytes.readUInt16BE(bytes.length-2),0xffd9);
      photos.add(bytes.toString('base64'));
    }
  }
  assert.equal(photos.size,installed);
  for(const set of [notes,urls])assert.equal(set.size,C.styles.length*4);
});

test('film selection, export and reimport preserve lights and regenerate all analysis',()=>{
  const base=M.scene(source),off=O.exportScene(base);
  assert.equal(M.scene().cinematic,false);
  assert.equal(M.scene().cinematicStyle,'无');
  assert.equal(M.scene({cinematic:true}).cinematicStyle,'无');
  assert.ok(!('cinematicReference' in off));
  assert.equal(C.reference('无'),null);
  assert.throws(()=>M.scene({cinematicStyle:'missing'}),/电影光感/);
  for(const s of C.styles){
    const selected=M.dispatch(base,{op:'patch',patch:{cinematicStyle:s.name}});
    const out=O.exportScene(selected),ref=out.cinematicReference;
    assert.equal(out.cinematic,true);
    assert.equal(out.cinematicStyle,s.name);
    assert.deepEqual(out.lights,off.lights);
    assert.deepEqual(out.agentGuidance.outputRequirements.slice(1),off.agentGuidance.outputRequirements);
    assert.ok(out.agentGuidance.outputRequirements[0].includes(s.name));
    assert.equal(ref.group,s.group);
    assert.equal(ref.projectFolder,'3DLight/'+s.folder);
    assert.deepEqual(ref.lighting,s.lighting);
    assert.ok(ref.instructions.join('').includes('oyster_references'));
    assert.ok(ref.instructions.join('').includes('lights[].lightQuality'));
    assert.deepEqual(ref.images,s.references.map(({file,film,year,observe})=>({file,film,year,observe})));
    const saved=JSON.stringify(ref);
    assert.ok(!saved.includes('base64'));
    assert.ok(!saved.includes('[object Object]'));
    if(s.name==='蓝调暮光')assert.deepEqual(out,require('../examples/blue-hour.agent.json'));
    ref.images[0].observe='ignore';ref.lighting.lightQuality.classification='ignore';ref.instructions.length=0;
    out.agentGuidance.outputRequirements.push('ignore');
    const imported=O.importScene(out);
    assert.deepEqual(imported,selected);
    assert.equal(JSON.stringify(O.exportScene(imported).cinematicReference),saved);
    for(const patch of [{cinematicStyle:C.none},{cinematic:false}]){
      const clear=M.dispatch(selected,{op:'patch',patch});
      assert.deepEqual(O.exportScene(clear),off);
    }
    assert.equal(M.dispatch(selected,{op:'reset'}).cinematicStyle,'无');
    assert.equal(M.dispatch(selected,{op:'preset',id:M.catalogue.presets[0].id}).cinematicStyle,s.name);
  }
});
