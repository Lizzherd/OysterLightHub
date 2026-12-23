'use strict';
// Exercise a real browser and local HTTP server without a model account,
// personal images, installed neural networks, or a Photoshop write.
const assert=require('node:assert/strict'),path=require('node:path'),fs=require('node:fs');
const {chromium}=require('playwright');
const {start}=require('../server'),demo=require('../assets/example.json');
const png=require('../lib/png'),{Worker}=require('../../Apollo/bridge');
const studio={client:{connect:async()=>({name:'fixture'})},close(){},status:()=>({count:0})};
const counts=[];
function detect(bytes,native){
  const im=png.decode(bytes),{width,height}=im;
  counts.push(native?[native.width,native.height]:[width,height]);
  function labels(w,h){
    const data=Buffer.alloc(w*h*4);
    for(let i=0;i<data.length;i+=4){data[i]=1;data[i+1]=(i/4)%w<w*.62?2:0;data[i+3]=255;}
    return png.encode({width:w,height:h,data}).toString('base64');
  }
  return {format:'OysterLightLab/Apollo/1',version:'1.0.0',signature:'a'.repeat(64),width,height,
    nodes:[{id:1,label:'人物',kind:'person',name:'人物',parent:0,confidence:.7,needsReview:false,materials:[],
       box:[0,0,1000,1000],anchor:[400,400],coverage:100,luma:[35,95,150]},
       {id:2,label:'面部',kind:'part',name:'面部',parent:1,confidence:.8,needsReview:false,materials:[],
       box:[0,0,620,1000],anchor:[300,400],coverage:62,luma:[70,129,200]}],
    mask:labels(width,height),coverage:100,materials:[{id:0,key:'unknown',label:'待确认'}],seconds:1,
    ...(native?{native:{width:native.width,height:native.height,mask:labels(native.width,native.height)},
      refinement:{mode:'global+tiles',width:native.width,height:native.height,pixels:native.width*native.height,
        rows:2,columns:3,tiles:6,workers:2,candidates:[]}}:{})};
}
async function main(){
  let browser,reviewed=0;
  const archive=process.env.OYSTER_UI_CAPTURE;
  const snap=async(p,name)=>{if(archive)await p.screenshot({path:path.join(archive,name+'.png')});};
  const server=await start(0,{studio,apollo:new Worker({detect}),generate:async()=>({model:'fixture',plan:demo.plan}),
    refine:async({view,detail})=>{
      assert.equal(detail,'减弱边缘');assert.ok(view.rect.width>0);reviewed++;
      return {summary:'已降低边缘亮度',regions:[{shape:'brush',op:'erase',points:[
        {x:512.5,y:400,radius:15.2,flow:22,feather:9,featherLeft:36}]}]};
    }});
  try{
    browser=await chromium.launch({executablePath:process.env.OYSTER_CHROME||undefined,headless:true,chromiumSandbox:true});
    const page=await browser.newPage({locale:'zh-CN',viewport:{width:1480,height:976}});
    page.setDefaultTimeout(11000);
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const q=s=>page.locator(s).first(),click=s=>q(s).click(),idle=()=>q('#progress').waitFor({state:'hidden'});
    const proof=()=>page.waitForFunction(()=>document.querySelector('#proofWait').hidden&&document.querySelector('#proofPhoto').naturalWidth>0);
    const exported=async()=>{
      await click('#files');
      const [f]=await Promise.all([page.waitForEvent('download'),click('#dialogBody .entry')]);
      return JSON.parse(fs.readFileSync(await f.path(),'utf8')).plan;
    };
    await page.goto(server.address);await q('.layer.selected').waitFor();await idle();
    assert.equal(await q('#apPrecision').inputValue(),'auto');
    await snap(page,'workflow');
    await click('#openProof');await proof();
    for(const mode of ['mask','before','delta','after'])await click('[data-proof-mode='+mode+']');
    await click('#proofZoom');await click('#proofZoom');
    await click('#proofManual summary');
    await snap(page,'manual');
    const b=await q('#proofOverlay').boundingBox();
    await page.mouse.move(b.x+b.width*.42,b.y+b.height*.49);await page.mouse.down();
    await page.mouse.move(b.x+b.width*.6,b.y+b.height*.38,{steps:9});await page.mouse.up();
    await click('#proofManualRun');await proof();
    assert.ok(await q('#proofKeep').isEnabled());
    await click('#proofClose');
    assert.ok(!(await exported()).layers.some(l=>l.patches?.length));
    await click('#openProof');await proof();
    await q('#proofRequest').fill('减弱边缘');
    await click('#proofRun');await proof();await click('#proofUndo');await proof();
    assert.equal(reviewed,1);
    assert.ok(await q('#proofKeep').isDisabled());
    await click('#proofRun');await proof();await click('#proofKeep');
    const file=await exported();
    assert.equal(file.layers.flatMap(l=>l.patches||[]).length,1);
    assert.equal(file.layers.flatMap(l=>l.patches||[])[0].regions[0].brushVersion,2);
    await q('#fineMethod').selectOption('luma');
    assert.ok(await q('#curveFields').isVisible());
    await click('.fineSettings summary');
    await q('#fineLight').fill('81');
    const fin=(await exported()).layers.find(l=>l.finish?.curve?.length);
    assert.ok(fin?.finish.luminosity);
    assert.equal(fin.finish.protectHighlights,81);
    await q('#fineClip').check();await q('#fineShadow').check();
    await q('#fineSource').selectOption('underlying');
    assert.match(await q('#rangeHint').textContent(),/全部明度/);
    await q('#fineOut').fill('195');await q('#fineOut').blur();
    assert.match(await q('#rangeHint').textContent(),/混合颜色带/);
    const live=(await exported()).layers.find(l=>l.finish?.curve?.length);
    assert.equal(live.finish.rangeSource,'underlying');
    assert.equal(live.finish.clipGuard,true);
    assert.equal(live.finish.shadowGuard,true);
    assert.deepEqual(live.finish.range,[0,0,195,255]);
    await q('#fineSource').selectOption('original');
    assert.match(await q('#rangeHint').textContent(),/原图/);
    // Use the image-input route, including its orientation and native frame transfer.
    await page.evaluate(async()=>{
      const c=document.createElement('canvas');c.width=2400;c.height=1860;
      const a=await createImageBitmap(await(await fetch('/assets/studio.png')).blob());
      c.getContext('2d').drawImage(a,0,0,c.width,c.height);a.close();
      const blob=await new Promise(r=>c.toBlob(r,'image/png'));
      const file=new File([blob],'练习.png',{type:blob.type}),d=new DataTransfer();d.items.add(file);
      const input=document.querySelector('#localPhoto');input.files=d.files;
      input.dispatchEvent(new Event('change'));
    });
    await click('#dialogButtons .primary');
    await page.waitForFunction(()=>document.querySelector('#apResolution').textContent.includes('6 块'));
    await idle();assert.deepEqual(counts.at(-1),[2400,1860]);
    await q('#apPrecision').selectOption('quick');await idle();
    assert.deepEqual(counts.at(-1),[1800,1395]);assert.match(await q('#apResolution').textContent(),/预览/);
    await q('#apPrecision').selectOption('full');await idle();
    assert.deepEqual(counts.at(-1),[2400,1860]);assert.match(await q('#apResolution').textContent(),/2400 × 1860/);
    await click('#apOpen');assert.match(await q('#apReviewNote').textContent(),/6 块/);await click('#apClose');
    await click('#addLayer');await click('#apOpen');
    await q('#apRegions').selectOption('2');await click('#apTarget');
    await q('#apInside').fill('6');await q('#apInside').blur();
    await q('#apHole').check();
    assert.match(await q('#apInsideWidth').textContent(),/6‰/);
    assert.equal(await q('#apHole').isChecked(),true);
    await snap(page,'apollo-feather');
    await click('#apClose');await click('#apOpen');
    assert.equal(await q('#apInside').inputValue(),'6');
    assert.equal(await q('#apHole').isChecked(),true);
    await click('#apClear');assert.equal(await q('#apInterior').isVisible(),false);
    await click('#apClose');await click('#openProof');await proof();
    for(const width of [1450,850,390,328]){
      await page.setViewportSize({width,height:885});
      const bad=await page.evaluate(()=>['proofDialog','proofLayer','proofManual','proofRequest']
        .filter(id=>{const t=document.getElementById(id);return t.scrollWidth>t.clientWidth+2;}));
      assert.deepEqual(bad,[],width+'px overflow '+bad.join(', '));
    }
    await click('#proofClose');
    assert.deepEqual(errors,[]);console.log('OK: native import, precision controls, proof, discard, undo, refinement, curves, mobile');
  }finally{await browser?.close();await server.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
