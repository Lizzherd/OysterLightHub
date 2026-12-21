'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const M=require('../light'),O=require('../optics'),D=require('../describe'),C=require('../catalog-search');
const {profiles,products,shapes}=M.equipment;
const {types,quick,effects,presets,textures,modes}=M.catalogue;
const root=path.resolve(__dirname,'..');
function exercise(raw){
  const s=M.scene(raw),out=O.exportScene(s);
  assert.deepEqual(O.importScene(JSON.parse(JSON.stringify(out))),s);
  const text=D.describe(s);
  assert.ok(text.prompt.length>0&&text.chat.length>0);
  for(const l of out.lights){
    assert.equal(l.group,types[l.lightType].group);
    assert.ok(l.lightingEffectDescription.length>70);
    assert.doesNotMatch(l.lightingEffectDescription,/undefined|NaN|Infinity|\[object/);
    assert.ok(!('sourceCategory' in l));
    assert.ok(l.geometry.directionZh);
    assert.match(l.lightQuality.classification,/^[软硬]光$/);
    assert.ok(l.coverage.description.length>10);
    assert.equal(l.equipment===null,l.group==='自然光');
    assert.ok(text.prompt.includes(l.name));
  }
  return out;
}
test('offline catalogue, logo and local product artwork',()=>{
  const standalone=fs.readFileSync(path.join(root,'lighting-data.js'),'utf8').trim();
  assert.deepEqual(JSON.parse(standalone.slice(standalone.indexOf('{'),-1)),M.equipment);
  const master=path.resolve(root,'../branding/OysterLightLab.svg');
  if(fs.existsSync(master))assert.deepEqual(fs.readFileSync(path.join(root,'icon.svg')),fs.readFileSync(master));
  assert.equal(Object.keys(types).length,15);
  assert.deepEqual(Object.keys(types).sort(),Object.keys(profiles).sort());
  assert.equal(Object.keys(quick).length,6);
  assert.equal(Object.keys(textures).length,6);
  assert.equal(modes.length,12);
  for(const [id,p] of Object.entries(products)){
    assert.equal(p.id,id);
    assert.ok(p.specification&&p.lightingEffectDescription.includes(p.specification));
    assert.ok(p.sourceUrls.length&&p.sourceUrls.every(v=>new URL(v).protocol==='https:'));
    if(p.shape)assert.ok(Object.hasOwn(shapes,p.shape));
    for(const file of [p.image,p.seriesImage].filter(Boolean)){
      assert.match(file,/^products\/[\w-]+\.webp$/);
      const art=path.join(root,file);
      assert.ok(Object.hasOwn(require('../product-sources.json').images,path.basename(art)));
      if(process.env.OYSTER_REQUIRE_MEDIA==='1'||fs.existsSync(art)){
        assert.equal(fs.readFileSync(art).toString('ascii',8,12),'WEBP');
      }
    }
  }
});
test('all equipment and light-type combinations roundtrip with derived descriptions',()=>{
  const reachable=new Set();
  for(const [lightType,t] of Object.entries(profiles)){
    assert.equal(new Set(t.models).size,t.models.length);
    assert.ok(t.lightingEffectDescription);
    exercise({lights:[{lightType}]});
    for(const model of t.models){
      reachable.add(model);assert.ok(products[model]);
      const out=exercise({lights:[{lightType,model}]});
      assert.equal(out.lights[0].equipment.referenceModel,model);
      assert.equal(out.lights[0].equipment.customSize,false);
    }
  }
  assert.deepEqual(reachable,new Set(Object.keys(products)));
});
test('all built-in scenes, environment presets, render modes and masks',()=>{
  assert.equal(presets.length,17);assert.equal(new Set(presets.map(p=>p.id)).size,17);
  for(const item of presets)exercise(M.fromPreset(item.id));
  let count=0;
  for(const [key,items] of Object.entries(effects)){
    for(const [preset,meta] of Object.entries(items)){
      const s=M.dispatch(M.scene(),{op:'effect',key,patch:{preset,enabled:true}});
      assert.ok(D.describe(s).prompt.includes(meta.label));exercise(s);count++;
    }
  }
  assert.equal(count,34);
  for(const texture of Object.keys(textures))exercise({lights:[{texture}]});
  for(const renderMode of modes)exercise({renderMode});
  for(let k=2000;k<=11000;k+=50)assert.equal(M.light({colorTemperature:k}).lightColor,M.temperatureToHex(k));
});
test('angles, coordinates, direction vectors and zero intensity',()=>{
  assert.deepEqual(M.geometry(M.light()).position,{x:3.5,y:6.949747,z:3.5});
  for(const [key,d] of Object.entries(quick)){
    const l=M.dispatch(M.scene(),{op:'quick',key}).lights[0];
    assert.equal(l.verticalAngle,d.verticalAngle);assert.equal(l.horizontalAngle,d.horizontalAngle);
  }
  for(let h=0;h<=360;h+=15)for(let v=0;v<=360;v+=15){
    const l=M.light({horizontalAngle:h,verticalAngle:v,distance:8.7}),g=M.geometry(l);
    assert.ok(g.directionZh);
    const {x,y,z}=g.position;
    assert.ok(Math.abs(Math.hypot(x,y-2,z)-8.7)<1e-6);
    assert.ok(Math.abs(Math.hypot(...Object.values(g.toTarget))-1)<1e-6);
  }
  assert.equal(exercise({lights:[{intensity:0}]}).lights[0].active,false);
});
test('query by shape, unit and model. Round, square, rectangular and focus handling',()=>{
  assert.equal(C.categories('softbox').length,11);
  const ids=C.find({lightType:'softbox',shape:'strip',query:'30 × 120 cm'});
  assert.ok(ids.includes('BR-Softbox-30x120'));
  assert.deepEqual(C.find({lightType:'softbox',shape:'strip',size:'30*120'}),ids);
  assert.ok(C.find({query:'神牛 35x160'}).includes('SB-FW-35160'));
  assert.ok(C.find({query:'QR P90'}).includes('QR-P90'));
  const box=M.light({lightType:'softbox',model:'SB-BW-6090',widthCm:33.6,heightCm:177.4,rotationDeg:-90});
  const exp=exercise({lights:[box]}).lights[0];
  assert.equal(exp.rotationDeg,270);assert.equal(exp.equipment.customSize,true);
  assert.equal(exp.equipment.activeDimensions.widthCm,33.6);
  assert.equal(exp.equipment.activeDimensions.heightCm,177.4);
  assert.equal(exp.equipment.nominalDimensions.heightCm,90);
  assert.match(exp.lightingEffectDescription,/33.6 × 177.4/);
  const lantern=M.light({model:'CS-65T'},box);
  assert.equal(lantern.sizeCm,65);assert.ok(!('heightCm' in lantern));
  assert.equal(O.coverage(lantern,2.1).normalPlaneWidthM,null);
  const deep=M.light({lightType:'studio_fill',model:'P128',focus:'spot'},box);
  assert.equal(deep.sizeCm,120);
  const q=O.quality(deep,2.1);
  assert.ok(q.apparentAngleDeg<O.quality(M.light({focus:'flood'},deep),2.1).apparentAngleDeg);
  assert.equal(M.light({model:'QR-P90'},deep).focus,undefined);
  assert.equal(M.light({lightType:'moonlight'},deep).model,undefined);
});
test('optical behavior, multi-light narrative and import regenerate analysis',()=>{
  const l=M.light({lightType:'softbox',model:'SB-FW-35160',grid:false});
  const q=O.quality(l,2.1);
  assert.equal(q.widthAxis.classification,'硬光');assert.equal(q.heightAxis.classification,'软光');
  assert.ok(O.quality(l,1.05).apparentAngleDeg>q.apparentAngleDeg);
  const grid=M.light({grid:true},l);
  assert.deepEqual(O.quality(grid,2.1),q);
  assert.ok(O.coverage(grid,2.1).beamAngleDeg<O.coverage(l,2.1).beamAngleDeg);
  assert.ok(O.quality(M.light({fillPercent:60},l),2.1).apparentAngleDeg<q.apparentAngleDeg);
  const solar=M.light();
  assert.deepEqual(O.quality(solar,2),O.quality(solar,4));
  const s=M.scene({lights:[{...solar,name:'主光'},{...grid,name:'轮廓补灯'}],skylight:{enabled:true},lossless:true});
  const desc=D.describe(s);
  assert.match(desc.chat,/主光/);assert.doesNotMatch(desc.chat,/轮廓补灯/);assert.match(desc.prompt,/轮廓补灯/);
  const file=O.exportScene(s);file.lights[0].lightingEffectDescription='ignored';
  assert.deepEqual(O.importScene(file),s);
  exercise({lights:[]});
});
test('bounded input and invalid combinations do not mutate the source',()=>{
  const s=M.scene();const copy=M.clone(s);
  for(const light of [{lightType:'no'},{model:'SB-BW-6060'},{lightType:'softbox',model:'RFT-13'},{sizeCm:42},
    {lightType:'studio_fill',focus:'x'},{lightType:'softbox',heightCm:-1},{lightType:'softbox',sizeCm:0},
    {lightType:'spot_light',beamAngle:100},{lightType:'softbox',grid:'yes'},{intensity:NaN},{lightColor:'#12'},{text:'x'}]){
    assert.throws(()=>M.dispatch(s,{op:'light',patch:light}));
  }
  assert.throws(()=>M.dispatch(s,{op:'effect',key:'fog',patch:{preset:'zzz'}}));
  assert.throws(()=>M.scene({lights:Array(9).fill({})}));
  assert.throws(()=>M.scene({selected:2}));
  assert.deepEqual(s,copy);
  let state=s;for(let i=1;i<8;i++)state=M.dispatch(state,{op:'add'});
  assert.throws(()=>M.dispatch(state,{op:'add'}));
  for(let i=8;i>0;i--)state=M.dispatch(state,{op:'remove'});
  assert.equal(state.selected,-1);assert.equal(M.dispatch(state,{op:'add'}).selected,0);
});
test('neutral model has indexed 3D geometry, finite normals and one material',()=>{
  const T=require('../vendor/three.min.js');require('../oyster');
  const figure=global.OysterFigure.create(T);
  assert.equal(figure.children.length,3);
  const shared=figure.children[0].material;
  assert.equal(shared.color.getHexString(),'b5b5b5');
  for(const mesh of figure.children){
    assert.equal(mesh.material,shared);assert.ok(mesh.castShadow);assert.ok(mesh.receiveShadow);
    assert.ok(mesh.geometry.index.count>3000);
    for(const key of ['position','normal'])assert.ok(mesh.geometry.getAttribute(key).array.every(Number.isFinite));
  }
  assert.ok(Math.abs(new T.Box3().setFromObject(figure).min.y-.625)<.01);
});
test('Agent output carries all lighting and masking instructions without a second prompt',()=>{
  const input=require('../examples/portrait.json');
  const out=exercise(input);
  assert.deepEqual(out,require('../examples/portrait.agent.json'));
  assert.equal(out.lights.length,3);
  assert.equal(out.lights.filter(l=>l.active).length,3);
  assert.equal(out.lights[1].equipment.activeDimensions.heightCm,145);
  assert.match(out.lights[2].lightingEffectDescription,/云层/);
  assert.match(out.agentGuidance.sourceImage,/原始照片/);
  for(const darken of [false,true]) for(const lossless of [false,true]) for(const cinematic of [false,true]){
    const raw={darken,lossless,cinematicStyle:cinematic?'蓝调暮光':'无',skylight:{enabled:true,preset:'blue_hour'},
      lights:[{texture:'leaves',colorTemperature:5250}]};
    const s=exercise(raw),a=s.agentGuidance;
    assert.equal(a.skylight.skyColor,effects.skylight.blue_hour.skyColor);
    assert.match(a.environment[0],/蓝调/);
    assert.match(s.lights[0].lightingEffectDescription,/树叶投影/);
    assert.match(s.lights[0].lightingEffectDescription,/5250 K/);
    const req=a.outputRequirements.join('');
    assert.equal(req.includes('电影光感'),cinematic);
    assert.equal(req.includes('无纹理'),lossless);
    assert.equal(req.includes('暗灰为底'),lossless&&darken);
    assert.equal(req.includes('中性灰为底'),lossless&&!darken);
    assert.equal(req.includes('压低原画面'),!lossless&&darken);
    assert.ok(a.outputRequirements.every(line=>D.describe(raw).prompt.includes(line)));
  }
});
