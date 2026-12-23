'use strict';
// Run against the project sample and an in-memory generator. No account or
// Photoshop instance is used. An optional screenshot folder is local only.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {start}=require('../server'),stage=require('../../3DLight/server');
const P=require('../paint'),demo=require('../assets/example.json');
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.OYSTER_CHROME||undefined,headless:true,chromiumSandbox:true});
  const link=await stage.start(0),calls=[],errors=[];
  const studio={client:{connect:async()=>({name:'fixture'})},close(){}};
  const service=await start(0,{stage:link,studio,generate:async input=>{
    calls.push(input);
    return {model:P.model,plan:{...demo.plan,layers:demo.plan.layers.map(l=>({...l,source:input.scene?1:0,supports:[]}))},provider:'fixture'};
  }});
  try{
    const page=await browser.newPage({locale:'zh-CN',viewport:{width:1376,height:920}});
    const q=s=>page.locator(s).first(),click=s=>q(s).click();
    const capture=async name=>{
      if(process.env.OYSTER_UI_CAPTURE)await page.screenshot({path:path.join(process.env.OYSTER_UI_CAPTURE,name+'.png')});
    };
    page.setDefaultTimeout(8500);page.on('pageerror',e=>errors.push(e.message));
    const wait=async()=>page.waitForFunction(()=>document.querySelector('#progress').hidden);
    await page.goto(link.address);await page.waitForSelector('#connection[data-link="live"]');
    await q('#relightMode').selectOption('create');
    await q('#lightSubject').fill('左肩和发梢');await q('#lightSubject').press('Tab');
    await q('#aimFixed').check();
    await q('#aimX').fill('35.5');await q('#aimX').press('Tab');
    await q('#aimY').fill('47.2');await q('#aimY').press('Tab');
    const relay=await page.evaluate(()=>window.Oyster3D.exportScene());
    assert.deepEqual(relay.lights[0].relight,{mode:'create',subject:'左肩和发梢',target:{x:355,y:472}});
    await capture('light-target');
    await click('#addLight');assert.ok(await q('#relightBody').isHidden());
    await q('#lightSelect').selectOption('0');
    assert.equal(await q('#lightSubject').inputValue(),'左肩和发梢');
    await q('#relightMode').selectOption('auto');
    assert.equal(await page.evaluate(()=>window.Oyster3D.getScene().lights[0].relight),undefined);
    await click('#undo');assert.equal(await q('#aimX').inputValue(),'35.5');
    await page.goto(service.address);
    await q('#loading').waitFor({state:'hidden'});
    assert.ok(await q('#modeEnhance').isChecked());
    await click('#clearPrompt');assert.ok(await q('#generate').isDisabled());
    await click('#modeCreate');assert.ok(await q('#generate').isEnabled());
    await click('#generate');await wait();
    assert.equal(calls[0]?.paintMode,'create');assert.equal(calls[0].message,P.defaultRequest('create',null));
    const drop=async obj=>{
      const file=await page.evaluateHandle(body=>{
        const d=new DataTransfer();d.items.add(new File([body],'scene.json',{type:'application/json'}));return d;
      },JSON.stringify(obj));
      await q('#photo').dispatchEvent('drop',{dataTransfer:file});
    };
    await drop(relay);await q('.lamp.creating').waitFor();await wait();
    assert.ok(await q('#modeCreate').isChecked());
    await click('.lamp');await page.getByRole('button',{name:'调整造光位置'}).click();
    await q('#aimDialog').waitFor();
    const rect=await q('#aimImage').boundingBox();
    await page.mouse.click(rect.x+rect.width*.65,rect.y+rect.height*.4);
    await q('#aimPhoto').press('ArrowRight');
    await capture('light-pick');
    await q('#aimSubject').fill('左上侧受光面');
    await click('#aimDialog .primary');await page.waitForFunction(()=>document.querySelector('#sceneKind').textContent==='本地');await wait();
    await click('#generate');await wait();
    const sent=calls.at(-1),dest=sent.scene.lights[0].relight;
    assert.equal(sent.paintMode,'create');assert.equal(dest.subject,'左上侧受光面');
    assert.ok(Math.abs(dest.target.x-651)<=2&&Math.abs(dest.target.y-400)<=2);
    await q('#scroll').evaluate(e=>e.scrollTop=0);await capture('light-modes');
    await click('#openReview');await q('#labBody').getByText('指定造光 · 主动造光').waitFor();
    await q('#reviewScope').selectOption('portrait');
    assert.match(await q('#labBody').innerText(),/0 条规则 · 人像/);await click('#closeLab');
    await click('#files');
    const [save]=await Promise.all([page.waitForEvent('download'),click('#dialogBody .entry')]);
    const saved=JSON.parse(fs.readFileSync(await save.path(),'utf8'));
    assert.equal(saved.paintMode,'create');assert.deepEqual(saved.scene.lights[0].relight,dest);
    await click('#modeEnhance');assert.ok(await q('#pendingInput').isVisible());
    await drop(saved);await page.getByRole('button',{name:'载入方案',exact:true}).click();
    await q('#modeCreate:checked').waitFor({state:'attached'});await wait();
    assert.ok(await q('#pendingInput').isHidden());
    await click('.lamp');await page.getByRole('button',{name:'调整造光位置'}).click();
    await click('#aimClear');await click('#aimClose');
    await click('#modeEnhance');await click('#generate');await wait();
    assert.equal(calls.at(-1).paintMode,'enhance');
    assert.deepEqual(calls.at(-1).scene.lights[0].relight,dest);
    for(const width of [320,386,770,1392]){
      await page.setViewportSize({width,height:850});
      assert.ok(await q('#paintModes').evaluate(e=>e.scrollWidth<=e.clientWidth+1));
      await click('.lamp');await page.getByRole('button',{name:'调整造光位置'}).click();
      assert.ok(await q('#aimDialog').evaluate(e=>e.scrollWidth<=e.clientWidth+1));
      await click('#aimClose');
    }
    for(const mode of ['create','enhance']){
      const example=require('../examples/right-spot-'+mode+'.lightpaint.json');
      await drop(example);await page.getByRole('button',{name:'载入方案',exact:true}).click();
      const radio=mode==='create'?'#modeCreate':'#modeEnhance';
      await q(radio+':checked').waitFor({state:'attached'});await wait();
      assert.equal(await page.locator('.layer').count(),example.plan.layers.length);
      assert.ok(await q('.lamp.creating').isVisible());
      const related=example.plan.layers.filter(l=>l.source===1||l.supports.includes(1)).length;
      await click('.lampEye');assert.equal(await page.locator('.layer.off').count(),related);
      await click('.lampEye');assert.equal(await page.locator('.layer.off').count(),0);
    }
    const unlit={lights:[{intensity:0}],lossless:true,darken:false};
    await drop(unlit);await q('.lamp.creating').waitFor({state:'detached'});await wait();
    await click('#modeCreate');
    assert.match(await q('#modeHint').innerText(),/无损模式仅补光/);
    assert.deepEqual(errors,[]);
    console.log('OK · LuminPlanet → AgPicasso, target, modes, blank request, review, JSON, 4 widths');
  }finally{await browser.close();await service.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
