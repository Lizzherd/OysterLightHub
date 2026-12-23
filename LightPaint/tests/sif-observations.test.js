'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const S=require('../lib/sif');
const O=require('../lib/sif-observations');
const P=require('../lib/portrait');

function fixture(angle=0,edit){
  const width=320,height=320,mx=160,my=128,w=120,gap=60,span=52;
  const ux=Math.cos(angle),uy=Math.sin(angle);
  const project=(u,v)=>[mx+u*ux-v*uy,my+u*uy+v*ux];
  const face={width,height,x:100,y:60,w,h:154,score:.96,points:[
    project(-gap/2,0),project(gap/2,0),project(0,27),project(-21,span),project(21,span)]};
  const data=new Uint8ClampedArray(width*height*4),labels=new Uint8ClampedArray(data.length);
  const node=(id,kind,label,parent=0)=>({id,kind,parent,label,confidence:.93,needsReview:false});
  const nodes=[node(1,'person','人物'),node(2,'part','面部',1),node(3,'part','头发',1),
    node(4,'scene','墙面'),node(5,'part','眼镜',1),node(6,'scene','天空'),node(7,'person','人物'),
    node(8,'part','头发',7),node(9,'surface','砖墙',4)];
  const apollo={sifFace:face,data:labels,nodes,signature:'a'.repeat(64)};
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const k=4*(y*width+x),u=(x+.5-mx)*ux+(y+.5-my)*uy,v=(y+.5-my)*ux-(x+.5-mx)*uy;
    const left=u<0,abs=Math.abs(u);
    const skin=abs<.36*w&&Math.abs(v)<1.4*span;
    const hair=!skin&&abs<.60*w&&Math.abs(v)<1.4*span;
    const l=hair?(left?38:202):left?195:42;
    const rgb=skin?(left?[120,100,90]:[200,170,160]):[l,l,l];
    data.set([...rgb,255],k);
    labels.set([skin||hair?1:left?4:6,skin?2:hair?3:left?9:0,0,255],k);
    if(edit)edit(u,v,k,labels,data);
  }
  return {width,height,data,apollo};
}
function raw(img,audit){
  const f=img.apollo?.sifFace;
  return O.sample(img,f,S.geometry(img,f),audit);
}

test('Sif observer separates cheek, inward hair strip and adjacent scene on both sides of tilted portraits',()=>{
  for(const angle of [0,.46,-.38]){
    const img=fixture(angle),seen=new Set(),sample=raw(img,(side,kind,offsets)=>{
      for(const i of offsets){
        assert.ok(i>=0&&i<img.data.length&&i%4===0);
        assert.ok(!seen.has(i));
        seen.add(i);
        const map=img.apollo.data;
        if(kind==='background')assert.equal(map[i],side==='left'?4:6);
        else assert.equal(map[i+1],kind==='hair'?3:2);
      }
    });
    assert.ok(seen.size>100);
    assert.deepEqual(sample.review,[]);
    assert.deepEqual(sample.cheeks.left,{p50:104,p90:104,redMinusBlue:30});
    assert.deepEqual(sample.cheeks.right,{p50:176,p90:176,redMinusBlue:40});
    assert.deepEqual(sample.edges.left,{hair:{p50:38,p90:38},background:{p50:195,p90:195},hairMinusBackground:-157});
    assert.deepEqual(sample.edges.right,{hair:{p50:202,p90:202},background:{p50:42,p90:42},hairMinusBackground:160});
  }
});

test('The rim excludes the blurred transition and never crosses glasses, people or unlabelled pixels',()=>{
  const clean=raw(fixture(.31));
  const blurred=raw(fixture(.31,(u,v,k,labels,data)=>{
    if(Math.abs(Math.abs(u)-72)<3)data.set([255,0,255,255],k);
  }));
  assert.deepEqual(blurred,clean);
  for(const [owner,part] of [[0,0],[1,5],[7,8],[4,8]]){
    const img=fixture(-.24,(u,v,k,labels)=>{
      if(u<-71)labels.set([owner,part,0,255],k);
    });
    const result=raw(img);
    assert.equal(result.edges.left,undefined);
    assert.ok(result.edges.right&&result.cheeks.left);
  }
});

test('A labelled non-skin cheek yields an abstention, without poisoning the opposite cheek',()=>{
  const img=fixture(.2,(u,v,k,labels,data)=>{
    if((u+27.3)**2+(v-27.04)**2<=10**2){
      labels[k+1]=5;
      data.set([255,255,255,255],k);
    }
  });
  const result=raw(img);
  assert.equal(result.cheeks.left,undefined);
  assert.deepEqual(result.review,['left']);
  assert.equal(result.cheeks.right.p50,176);
});

test('Missing mask support and non-opaque samples cannot produce exposure advice',()=>{
  for(const field of ['alpha','mask','owner','part','foreign','unknown']){
    const img=fixture(0,(u,v,k,labels,data)=>{
      if(u>=-12)return;
      if(field==='alpha')data[k+3]=127;
      if(field==='mask')labels[k+3]=0;
      if(field==='owner')labels[k]=0;
      if(field==='part')labels[k+1]=0;
      if(field==='foreign')labels[k+1]=8;
      if(field==='unknown')labels[k+1]=244;
    });
    const result=raw(img);
    assert.deepEqual(result.review,[]);
    assert.equal(result.cheeks.left,undefined);
    assert.equal(result.edges.left,undefined);
    assert.ok(result.cheeks.right);
  }
});

test('Uncertain Apollo labels, competing people and stale grids fail closed',()=>{
  const img=fixture(),face=img.apollo.sifFace,axis=S.geometry(img,face),before=structuredClone(img);
  assert.ok(raw(img));
  assert.deepEqual(img,before);
  for(const patch of [null,{signature:undefined}, {signature:'bad'}, {data:img.data.slice(4)}, {nodes:[null]},
    {nodes:[]}, {nodes:[{id:2,parent:1}]}, {sifFace:structuredClone(face)}]){
    assert.equal(O.sample({...img,apollo:patch&&{...img.apollo,...patch}},face,axis),null);
  }
  for(const [id,key,value] of [[1,'needsReview',true],[2,'confidence',.3],[2,'confidence',NaN]]){
    const x=structuredClone(img);
    x.apollo.nodes[id-1][key]=value;
    assert.equal(raw(x),null);
  }
  for(const [id,key,value] of [[3,'needsReview',true],[3,'parent',2],[4,'label','包袋'],[4,'kind','instance'],[4,'confidence',0]]){
    const x=structuredClone(img);
    x.apollo.nodes[id-1][key]=value;
    assert.equal(raw(x).edges.left,undefined);
  }
  assert.equal(raw(fixture(0,(u,v,k,labels)=>{
    if(u<=3&&Math.abs(u)<20&&v>0&&v<44)labels.set([7,8,0,255],k);
  })),null);
});

test('Observing mask pixels cannot change any model feature, target or fallback prediction',()=>{
  const img=fixture(.2),plain={...img,apollo:{sifFace:img.apollo.sifFace}},f=img.apollo.sifFace;
  const predicted=P.guidance(plain);
  const observed=P.guidance(img);
  assert.deepEqual(S.features(plain,f),S.features(img,f));
  assert.deepEqual(predicted.sif.bands,observed.sif.bands);
  assert.deepEqual(Object.keys(observed.sif.bands),S.targets);
  assert.deepEqual(predicted.faceReferences,observed.faceReferences);
  assert.deepEqual(predicted.cheekDifference,observed.cheekDifference);
  assert.deepEqual(predicted.edgeRange,observed.edgeRange);
  assert.equal(predicted.sif.imageCheck,undefined);
  assert.equal(P.guidance(img,'',null,false).sif,undefined);
  assert.doesNotMatch(JSON.stringify(observed.sif),/points|landmark|width|height|faceX|faceY|signature|sifFace|pixels|offsets/);
});

test('Manual Apollo corrections are aligned by region and do not alter the source, unrelated sides or model inputs',()=>{
  const {forPortrait}=require('../lib/sif-edits');
  const img=fixture(.12);
  const map=img.apollo;
  map.materials=[{id:0,key:'unknown'},{id:1,key:'hair'},{id:2,key:'skin'},{id:3,key:'metal'}];
  for(const node of map.nodes){
    node.name=node.label;
    node.box=[node.id,22,53,66];
    node.anchor=[node.id+1,26];
  }
  const before=structuredClone(img);
  const read=(id,patch,edit={name:patch.name},signature=map.signature)=>{
    const row={...map.nodes[id-1],corrected:true,...patch};
    const sample=forPortrait(img,{regions:[row]},{edits:{[id]:edit},signature});
    assert.deepEqual(S.features(sample,map.sifFace),S.features(img,map.sifFace));
    return raw(sample);
  };
  const normal=raw(img);
  assert.deepEqual(read(2,{name:'面部'},{name:'面部',material:2}),normal);
  assert.deepEqual(read(3,{name:'头发'},{name:'头发',material:1}),normal);
  assert.deepEqual(read(4,{name:'建筑'}),normal);
  assert.deepEqual(read(8,{name:'手套'}),normal);
  assert.equal(read(2,{name:'面具'}),null);
  assert.equal(read(2,{name:'面部'},{material:3}),null);
  assert.equal(read(1,{name:'雕塑'}),null);
  assert.equal(read(3,{name:'头发'},{material:99}).edges.left,undefined);
  assert.equal(read(3,{name:'头发'},{} ,'b'.repeat(64)),null);
  const withoutHair=read(3,{name:'头饰'});
  assert.deepEqual(withoutHair.cheeks,normal.cheeks);
  assert.deepEqual(withoutHair.edges,{});
  for(const frame of [read(4,{name:'前景手套'}),read(4,{box:[1,1,2,2]}),read(4,{parent:1}),
    read(4,{kind:'person'}),read(9,{name:'假发'}),read(4,{name:'墙面'},{material:2})]){
    assert.deepEqual(frame.cheeks,normal.cheeks);
    assert.equal(frame.edges.left,undefined);
    assert.deepEqual(frame.edges.right,normal.edges.right);
  }
  assert.deepEqual(img,before);
});

test('A corrected hair region can restore a valid edge and an omitted summary ID never authorizes an unrelated source',()=>{
  const {forPortrait}=require('../lib/sif-edits');
  const img=fixture();
  const {signature,nodes}=img.apollo;
  const pristine=raw(img);
  nodes[2]={...nodes[2],label:'帽子',name:'帽子',needsReview:true};
  assert.deepEqual(raw(img).edges,{});
  const corrected={id:3,kind:'part',parent:1,name:'头发',corrected:true,review:false};
  const updated=forPortrait(img,{regions:[corrected]},{signature,edits:{3:{name:'头发'}}});
  assert.deepEqual(raw(updated),pristine);
  assert.equal(nodes[2].label,'帽子');
  const ignored=forPortrait(img,{regions:[]},{signature,edits:{4:{name:'灯具'}}});
  assert.equal(ignored.apollo.nodes[3].label,'灯具');
  assert.equal(nodes[3].label,'墙面');
  for(const edits of [{19:{name:'头发'}},{'1x':{name:'面部'}}]){
    assert.equal(raw(forPortrait(img,{regions:[]},{signature,edits})),null);
  }
  assert.equal(raw(forPortrait(img,{regions:[corrected,corrected]},{signature})),null);
  assert.equal(forPortrait(img,null,{signature,edits:{}}),img);
});

test('The AgPicasso experience and Astra prompt use the same unmodified local readings',async()=>{
  const {Experience}=require('../lib/experience'),Astra=require('../lib/astra');
  const memory=new Experience(null),image=fixture();
  const request=async(apollo=true,edits,corrected=false)=>{
    const input={width:320,height:320,message:'检查发缘和脸颊亮度',references:[],
      ...(apollo?{apollo:{regions:[{id:1,kind:'person',name:corrected?'雕像':'人物',confidence:.94,coverage:22,corrected}]}}:{})};
    const ctx=await memory.prepare(input,'local-test',{scope:'portrait',apollo:{edits}},{image});
    const serialized=Astra.buildPrompt(input).split('\n').at(-1);
    const parsed=JSON.parse(serialized);
    assert.deepEqual(parsed.experience.portraitStudy?.sif,ctx.experience.portraitStudy?.sif);
    assert.doesNotMatch(serialized,/sifFace|landmark|signature|offsets/);
    return parsed.experience.portraitStudy;
  };
  const expected=P.guidance(image);
  const normal=await request();
  assert.deepEqual(normal.sif.imageCheck,expected.sif.imageCheck);
  assert.equal((await request(false)).sif,undefined);
  for(const edited of [await request(true,{2:{name:'面具'}}),await request(true,{},true)]){
    assert.equal(edited.sif.imageCheck,undefined);
    assert.deepEqual(edited.sif.bands,normal.sif.bands);
  }
  assert.deepEqual((await request()).sif,normal.sif);
  memory.cache.study=false;
  assert.equal(await request(),undefined);
});

const validation=require('../training/sif-observation-validation.json');
const gates=validation.confirmation.checks;

test('Image checks expose only approved sides with units, scene contrast and no inferred key light',()=>{
  const img=fixture(.22),result=P.guidance(img),check=result.sif.imageCheck;
  if(!gates.cheek&&!gates.edge){
    assert.equal(check,undefined);
    return;
  }
  assert.equal(check.version,O.version);
  assert.equal(check.source,'ApolloPreview');
  assert.deepEqual(check.cheeks,gates.cheek?raw(img).cheeks:undefined);
  assert.deepEqual(check.edges,gates.edge?raw(img).edges:undefined);
  assert.equal(check.review,undefined);
  assert.match(check.note,/0–255/);
  assert.match(check.note,/不能确定主光方向/);
  if(gates.cheek)assert.match(result.interpretation,/面颊.*左 104 \/ 104、右 176 \/ 176/);
  if(gates.edge)assert.match(result.interpretation,/发缘内侧.*左 38 \/ 195、右 202 \/ 42/);
  assert.doesNotMatch(JSON.stringify(check),/azimuth|direction|temperature|landmark|signature|pixels|offsets|coordinates/);
});

test('A missing or uncertain map leaves all existing guidance and notes unchanged',()=>{
  const img=fixture(-.18);
  const withFace=apollo=>P.guidance({...img,apollo:{sifFace:img.apollo.sifFace,...apollo}});
  const expected=withFace({});
  assert.equal(expected.sif.imageCheck,undefined);
  for(const patch of [{nodes:[]},{data:new Uint8Array(1)},{signature:'not-a-checksum'},
    {nodes:[{...img.apollo.nodes[0],confidence:0}]}]){
    assert.deepEqual(withFace({...img.apollo,...patch}),expected);
  }
  assert.deepEqual(expected.notes,P.guidance(img).notes);
});

test('Cheek verification distinguishes ambiguous masks from a sampled highlight',()=>{
  const img=fixture(-.18,(u,v,k,labels,data)=>{
    if((u+27.3)**2+(v-27.04)**2<11**2)labels[k+1]=5;
    if((u-27.3)**2+(v-27.04)**2<11**2)data.set([255,250,248,255],k);
  });
  const guidance=P.guidance(img),check=guidance.sif.imageCheck;
  assert.deepEqual(check.review,['left']);
  assert.equal(check.cheeks?.left,undefined);
  assert.match(guidance.interpretation,/左侧脸颊.*标注覆盖不足八成/);
  if(gates.warning)assert.match(guidance.interpretation,/五官或遮挡边界/);
  else assert.doesNotMatch(guidance.interpretation,/五官或遮挡边界/);
  if(gates.cheek){
    assert.equal(check.cheeks.right.p90,251);
    assert.match(guidance.interpretation,/亮部接近白点/);
  }else assert.doesNotMatch(guidance.interpretation,/亮部接近白点/);
});

test('The image-check protocol and sample implementation match the frozen report',()=>{
  const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
  const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,'..',p),'utf8').replace(/\r\n/g,'\n')).digest('hex');
  const {development:dev,confirmation:test}=validation;
  assert.equal(dev.status,'freeze');
  assert.equal(test.status,'confirm');
  assert.equal(dev.protocol,hash('training/sif_observation_plan.json'));
  assert.equal(dev.protocol,test.protocol);
  assert.deepEqual(dev.sourceSha256,test.sourceSha256);
  for(const [file,sha] of Object.entries(test.sourceSha256)){
    assert.ok(/^sif[-_][a-z_]+\.(js|py)$/.test(file));
    assert.equal(sha,hash((file==='sif-observations.js'?'lib/':'training/')+file));
  }
  const plan=require('../training/sif_observation_plan.json');
  assert.equal(test.version,O.version);
  assert.deepEqual(Object.keys(dev.groups),['dev','renderdev']);
  assert.deepEqual(Object.keys(test.groups),['hold','rendertest']);
  for(const [name,g] of Object.entries({...dev.groups,...test.groups})){
    assert.equal(g.frames,plan.parts[name]);
    assert.equal(Object.values(g.states).reduce((a,b)=>a+b),g.frames);
    assert.equal(g.eligibleSides,2*((g.states.measured||0)+(g.states.abstained||0)));
    assert.deepEqual(Object.values(g.devices),Array(7).fill('CPU'));
    assert.equal(g.background===null,!name.startsWith('render'));
    assert.equal(g.hair.sides,(g.background||g.otherOnly).sides);
    assert.equal(g.warning.precision,g.warning.confirmed/g.warning.marked);
    for(const m of [g.skin,g.hair,g.background||g.otherOnly]){
      assert.ok(m.sides<=g.eligibleSides&&m.true<=m.labelled&&m.labelled<=m.total);
      assert.equal(m.pixelShare,m.true/m.labelled);
      assert.equal(m.sidePurity.count,m.sides);
      assert.equal(m.absoluteMedianShift.count+m.sidesWithNoCorrectPixels,m.sides);
    }
  }
  for(const r of [dev,test]){
    const groups=Object.values(r.groups);
    assert.deepEqual(r.checks,{
      cheek:groups.every(g=>g.skin.sides>=30&&g.skin.sidePurity.median>=.9&&g.skin.sidePassShare>=.8),
      edge:groups.every(g=>[g.hair,g.background].filter(Boolean).every(m=>m.sides>=12&&m.sidePurity.median>=.85&&m.sidePassShare>=.75&&m.absoluteMedianShift.median<=5)),
      warning:groups.every(g=>g.warning.marked>=5&&g.warning.precision>=.6)
    });
    assert.doesNotMatch(JSON.stringify(r),/"(?:file|url|author|coordinates|sifFace|points|frame|offsets|pixels)"|[a-z]:[\\\/]|https?:\/\/|\.jpe?g|\.png/i);
  }
});

test('The frozen independent colour check covers each reported cheek side once',()=>{
  const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
  const extra=validation.color;
  const hash=crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,'../training/sif_observation_color.py'),'utf8').replace(/\r\n/g,'\n')).digest('hex');
  assert.equal(extra.colorSha256,hash);
  assert.equal(extra.protocol,validation.confirmation.protocol);
  assert.deepEqual(extra.sourceSha256,validation.confirmation.sourceSha256);
  assert.equal(extra.threshold,240);
  assert.equal(extra.minimumSkinPixels,9);
  for(const name of ['hold','rendertest']){
    const group=extra.groups[name];
    assert.equal(group.pairedSides+group.notEnoughLabelledSkin,validation.confirmation.groups[name].skin.sides);
    assert.equal(Object.values(group.nearWhite).reduce((a,b)=>a+b),group.pairedSides);
    for(const key of ['p50','p90','redMinusBlue']){
      const table=group.absoluteError[key];
      assert.equal(table.count,group.pairedSides);
      assert.ok(table.median>=0&&table.p90>=table.median);
    }
  }
});

test('The server-side Apollo correction payload suppresses only the affected scene measurement',async()=>{
  const {Experience}=require('../lib/experience');
  const Apollo=require('../../Apollo/bridge');
  const memory=new Experience(null),image=fixture();
  const nodes=image.apollo.nodes.map(n=>({...n,name:n.label,coverage:0,materials:[]}));
  image.apollo.nodes=nodes;
  const report={nodes,version:'fixture',materials:[]};
  async function generate(edits){
    const input={message:'保留现有光比',references:[],apollo:Apollo.guidance(report,edits)};
    const body={scope:'portrait',apollo:{edits,signature:image.apollo.signature}};
    await memory.prepare(input,'local-only',body,{image});
    return input.experience.portraitStudy.sif;
  }
  const original=await generate({});
  const corrected=await generate({4:{name:'遮挡的道具'}});
  assert.deepEqual(corrected.bands,original.bands);
  assert.deepEqual(corrected.imageCheck?.cheeks,original.imageCheck?.cheeks);
  assert.deepEqual(corrected.imageCheck?.edges?.right,original.imageCheck?.edges?.right);
  assert.equal(corrected.imageCheck?.edges?.left,undefined);
  if(gates.edge)assert.ok(original.imageCheck?.edges?.left);
  assert.deepEqual(original,await generate({}));
});
