'use strict';
// Optional end-to-end check. Supply Playwright and Chromium, or set OYSTER_CHROME.
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const api=require('../server');
const dir=path.resolve(process.argv[2]||path.join(__dirname,'..'));
const portrait=JSON.parse(fs.readFileSync(path.join(dir,'examples','portrait.json')));
const expected=JSON.parse(fs.readFileSync(path.join(dir,'examples','blue-hour.agent.json')));
const reference=fs.existsSync(path.join(dir,'cinema','蓝调暮光','01.jpg'));

async function validate(page,address){
  const click=selector=>page.locator(selector).click({timeout:8000});
  const style=()=>page.evaluate(()=>Oyster3D.getScene().cinematicStyle);
  await page.goto(address);
  const online=address.startsWith('http');
  if(online)await page.waitForSelector('#connection[data-link="live"]');
  assert.equal(await page.locator('#stageError').isVisible(),false);
  assert.equal(await style(),'无');
  assert.equal(await page.locator('.titlebar #resetAll').count(),1);
  assert.equal(await page.locator('.drawer-toggle').count(),4);
  const brands=page.locator('.drawer-toggle .orbit-brand');
  assert.deepEqual(await brands.allTextContents(),['','','']);
  assert.deepEqual(await brands.locator('img').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('src'))),
    ['planets/gear.svg','planets/cinema.svg','planets/effects.svg']);
  await page.waitForFunction(()=>[...document.querySelectorAll('.orbit-brand img')].every(img=>img.complete&&img.naturalWidth>0));
  // Every chapter in the beginner guide must be importable without earlier steps.
  for(const [index,step] of ['01-key','02-rim','03-fill'].entries()){
    const file=path.join(dir,'examples','tutorial',step+'.json');
    const snapshot=JSON.parse(fs.readFileSync(file,'utf8'));
    await click('#importPrompt');
    await page.locator('#chooseFile').setInputFiles(file);
    await page.locator('#export').waitFor({state:'hidden'});
    assert.deepEqual(await page.evaluate(()=>Oyster3D.getScene()),snapshot);
    const result=await page.evaluate(()=>Oyster3D.exportScene());
    assert.equal(result.lights.length,index+1);
    assert.equal(result.selected,index);
    assert.equal(result.cinematicStyle,'无');
    assert.equal(result.lossless,false);
    assert.equal(result.lights[0].lightQuality.classification,'软光');
    if(index>0)assert.equal(result.lights[1].lightQuality.summary,'宽轴硬光 · 高轴软光');
  }
  await page.evaluate(s=>Oyster3D.setScene(s),portrait);
  for(const panel of ['lightsBody','effectsBody','library','cinemaBody']){
    const button='[aria-controls="'+panel+'"]';
    await click(button);
    assert.ok(await page.locator('#'+panel).isHidden());
    if(panel==='cinemaBody')await click(button);
  }
  const toggles=await page.locator('.film-toggle').all();
  assert.equal(toggles.length,7);
  let covers=0;
  for(const t of toggles){
    await t.click();
    const cards=page.locator('.film-list:visible .film-option');
    const results=await cards.evaluateAll(nodes=>nodes.map(n=>[n.offsetTop,n.offsetWidth,n.offsetLeft]));
    const rows=[...new Set(results.map(r=>r[0]))];
    assert.deepEqual(rows.map(y=>results.filter(r=>r[0]===y).length),[3,3,3,3,3]);
    await page.waitForFunction(()=>[...document.querySelectorAll('.film-list:not([hidden]) img')].every(img=>img.complete&&img.naturalWidth));
    covers+=results.length;
  }
  assert.equal(covers,105);
  await page.locator('#filmSearch').fill('爱乐之城');
  await click('input[value="蓝调暮光"]');
  assert.equal(await style(),'蓝调暮光');
  assert.equal(await page.locator('#filmSearch').inputValue(),'');
  assert.equal(await page.locator('[name=filmStyle]:checked').count(),1);
  assert.deepEqual(await page.evaluate(()=>Oyster3D.exportScene()),expected);
  await click('#filmChosen .row button');
  await page.waitForFunction(()=>document.getElementById('filmFull').naturalWidth>0);
  assert.equal(await page.locator('#filmFull').getAttribute('data-fallback'),reference?null:'true');
  assert.equal(await page.locator('#filmThumbs button').count(),4);
  await click('.film-analysis summary');
  assert.equal(await page.locator('.film-analysis p').count(),7);
  assert.ok((await page.locator('.film-analysis').innerText()).includes(expected.cinematicReference.lighting.visualCheck));
  await page.keyboard.press('ArrowLeft');
  assert.equal(await page.locator('#filmIndex').textContent(),'4 / 4');
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.locator('#filmIndex').textContent(),'1 / 4');
  await click('#closeFilm');
  const [download]=await Promise.all([page.waitForEvent('download'),click('#exportJson')]);
  const json=JSON.parse(fs.readFileSync(await download.path(),'utf8'));
  assert.deepEqual(json,expected);
  assert.equal(download.suggestedFilename(),'OysterLightLab-3DLight.json');
  if(online){
    await page.waitForFunction(async()=> (await (await fetch('/api/scene')).json()).scene.cinematicStyle==='蓝调暮光');
    assert.deepEqual(await (await fetch(address+'/api/export')).json(),expected);
  }
  await click('[data-group="特殊光源"]');await click('input[value="镜片映光"]');
  assert.equal(await page.locator('[name=filmStyle]:checked').count(),1);
  assert.equal(await style(),'镜片映光');
  await click('.film-none');
  assert.equal(await style(),'无');
  assert.equal(await page.evaluate(()=>'cinematicReference' in Oyster3D.exportScene()),false);
  await click('#undo');assert.equal(await style(),'镜片映光');
  await click('#resetAll');assert.equal(await style(),'无');
  await click('#importPrompt');await click('[data-tab="json"]');
  await page.locator('#chooseFile').setInputFiles({name:download.suggestedFilename(),mimeType:'application/json',buffer:Buffer.from(JSON.stringify(json))});
  await page.waitForFunction(()=>Oyster3D.getScene().cinematicStyle==='蓝调暮光');
  assert.deepEqual(await page.evaluate(()=>Oyster3D.exportScene()),expected);
  for(const [width,height] of [[390,844],[705,1074],[1260,906]]){
    await page.setViewportSize({width,height});
    const layout=await page.evaluate(()=>({
      fits:document.documentElement.scrollWidth<=innerWidth,
      columns:getComputedStyle(document.querySelector('.film-list:not([hidden])')).gridTemplateColumns.split(' ').length,
      overflow:[...document.querySelectorAll('.actions button')].some(b=>b.scrollWidth>b.clientWidth+1)
    }));
    assert.deepEqual(layout,{fits:true,columns:3,overflow:false},JSON.stringify({width,layout}));
  }
  console.log(online?'HTTP':'file://',covers,'cards, reference media:',reference,'export / import OK');
}

(async()=>{
  const browser=await chromium.launch({executablePath:process.env.OYSTER_CHROME||undefined,headless:true,chromiumSandbox:true});
  const errors=[];
  let service;
  try{
    const page=await browser.newPage({locale:'zh-CN',viewport:{width:1260,height:1090}});
    page.setDefaultTimeout(9000);
    page.on('pageerror',e=>errors.push(e.message));
    await validate(page,pathToFileURL(path.join(dir,'index.html')).href);
    if(!process.argv[2]){
      service=await api.start(0);
      await validate(page,service.address);
    }
    assert.deepEqual(errors,[]);
  }finally{
    await browser.close();
    if(service)await service.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
