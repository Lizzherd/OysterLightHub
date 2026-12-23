'use strict';
// UI contract with a deterministic model response and an in-memory Photoshop document.
const assert=require('node:assert/strict'),path=require('node:path'),fs=require('node:fs');
const {chromium}=require('playwright');
const {start}=require('../server'),demo=require('../assets/example.json');
const stage=require('../../3DLight/server');
const png=require('../lib/png');
const pixels=fs.readFileSync(path.join(__dirname,'../assets/studio.png'));
let sent=null,written=null;
const stub={
  client:{connect:async()=>({name:'photoshop-beta-control',version:'test'})},
  async status(){return {count:1,version:'test'};},
  async capture(sample){
    assert.ok(sample===false||sample===undefined);
    this.current={token:'synthetic',document:{id:1,name:'读取测试.png',width:1600,height:1240,selection:true},
      image:png.decode(pixels),pixels,selected:pixels};
    return this.current;
  },
  snapshot(id){assert.equal(id,this.current.token);return this.current;},
  async apply(args){written=args;return {document:this.current.document,groupName:'练习',layers:args.plan.layers};},
  close(){}
};
async function main(){
  const link=await stage.start(0);
  const server=await start(0,{stage:link,studio:stub,generate:async(input,{signal})=>{
    sent=input;
    if(input.message==='取消测试')await new Promise((_,reject)=>signal.addEventListener('abort',()=>reject(Error('已取消')),{once:true}));
    return {model:'gpt-6.3-astra',plan:demo.plan,provider:'fixture'};
  }});
  let browser;
  try{
    browser=await chromium.launch({executablePath:process.env.OYSTER_CHROME||undefined,headless:true,chromiumSandbox:true});
    const page=await browser.newPage({locale:'zh-CN',viewport:{width:1400,height:950}});
    page.setDefaultTimeout(6500);
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const q=s=>page.locator(s).first(),click=s=>q(s).click({timeout:4000});
    const closed=()=>q('#dialog').waitFor({state:'hidden'});
    const button=label=>page.getByRole('button',{name:label,exact:true}).first().click({timeout:4500});
    let finishBoot;
    const ready=new Promise(resolve=>finishBoot=resolve);
    await page.route('**/assets/example.json',async route=>{await ready;await route.continue();});
    await page.goto(server.address,{waitUntil:'domcontentloaded'});
    assert.ok(await q('#apply').isDisabled());assert.ok(await q('#generate').isDisabled());
    assert.ok(await q('#read').isDisabled());assert.ok(await q('#workspace').evaluate(x=>x.inert));
    finishBoot();
    await q('#loading').waitFor({state:'hidden',timeout:8000});
    assert.equal(await page.locator('.layer').count(),7);
    assert.equal(await q('#apply').isEnabled(),true);
    const bar=await q('#divider').boundingBox();
    await page.mouse.move(bar.x+14,bar.y+50);await page.mouse.down();await page.mouse.move(bar.x+130,bar.y+40);await page.mouse.up();
    assert.ok(Number(await q('#divider').getAttribute('aria-valuenow'))>50);
    await click('.layer.selected .choose');
    await page.locator('#opacity').fill('66');
    assert.equal(await q('.layer.selected .amount').innerText(),'66%');
    await page.locator('#blend').selectOption('multiply');
    await page.locator('#color').fill('#dd9900');
    await page.locator('#tones').selectOption('lights');
    await click('#backLayer');
    await click('.layer.selected .icon');assert.equal(await page.locator('.layer.off').count(),1);
    await click('#undo');assert.equal(await page.locator('.layer.off').count(),0);
    await click('#addLayer');assert.equal(await page.locator('.layer').count(),8);
    assert.equal(await q('#flow').inputValue(),'25');assert.equal(await q('#softness').inputValue(),'95');
    await q('#flow').fill('19');await q('#softness').fill('125');
    const photo=await q('#photo').boundingBox();
    await page.mouse.move(photo.x+260,photo.y+280);await page.mouse.down();
    await page.mouse.move(photo.x+295,photo.y+365,{steps:6});await page.mouse.up();
    await click('#files');
    const [brushFile]=await Promise.all([page.waitForEvent('download'),click('#dialogBody .entry')]);
    const brush=JSON.parse(fs.readFileSync(await brushFile.path(),'utf8')).plan.layers.flatMap(l=>l.regions).find(r=>r.shape==='brush'&&r.points[0].flow===19);
    assert.ok(brush?.points.length>1,'A freehand brush keeps the sampled path');
    assert.equal(brush.brushVersion,2);
    for(const point of brush.points){
      assert.equal(point.flow,19);
      assert.equal(point.feather,point.radius*1.25);
      assert.equal(point.featherLeft,point.feather);
    }
    await click('#mask');
    const painted=await q('#after').evaluate(c=>c.getContext('2d').getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4===0&&v>35));
    assert.ok(painted);
    await click('[data-tool=erase]');await click('#deleteLayer');assert.equal(await page.locator('.layer').count(),7);
    await click('#reset');await click('#files');
    const [download]=await Promise.all([page.waitForEvent('download'),click('#dialogBody .entry')]);
    const saved=JSON.parse(fs.readFileSync(await download.path(),'utf8'));
    assert.equal(saved.plan.layers.length,7);
    assert.equal(saved.format,'OysterLightLab/LightPaint/1');assert.equal(saved.image,undefined);
    await click('#files');
    const [blueHour]=await Promise.all([page.waitForEvent('filechooser'),page.locator('#dialogBody .entry').nth(2).click()]);
    await blueHour.setFiles(path.join(__dirname,'../examples/blue-hour.lightpaint.json'));
    await button('载入方案');await closed();
    await page.waitForFunction(()=>document.querySelectorAll('.layer').length===3);
    assert.ok((await q('#sceneTitle').innerText()).includes('蓝调暮光'));
    assert.equal(await page.locator('.layer .details small').allTextContents().then(x=>x.join('/')),'柔光 · 光源3/柔光 · 光源2/柔光 · 光源1');
    await q('#message').fill('改成新灯光');
    assert.ok(await q('#pendingInput').isVisible());assert.ok(await q('#notice').isVisible());
    await click('#apply');assert.equal(await q('#dialogButtons .primary').innerText(),'仅写入当前预览');
    await button('取消');assert.equal(written,null);
    await click('#read');await button('继续读取');await page.waitForFunction(()=>document.getElementById('fileTitle').textContent==='读取测试.png');
    assert.equal(await page.locator('.layer').count(),0);
    assert.equal(await q('#message').inputValue(),'改成新灯光');
    assert.ok(await q('#clip').isChecked());
    assert.ok(await q('#apply').isDisabled());
    await click('#files');
    const [plans]=await Promise.all([page.waitForEvent('filechooser'),click('#dialogBody .entry')]);
    await plans.setFiles({name:'proof.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(saved))});
    await button('载入方案');await closed();await q('.layer').waitFor();
    assert.equal(await page.locator('.layer').count(),7);
    const [stagePage]=await Promise.all([page.waitForEvent('popup'),click('#openStage')]);
    await stagePage.locator('#toPaint').waitFor({timeout:9000});
    await stagePage.evaluate(()=>window.Oyster3D.command({op:'preset',id:'preset_multi_classic_three_point'}));
    await stagePage.locator('#toPaint').click();
    await page.waitForFunction(()=>document.getElementById('sceneTitle').textContent.includes('3 盏'));
    assert.equal(sent,null);assert.equal(written,null);
    assert.equal(await q('#sceneKind').innerText(),'联动');
    assert.ok(await q('#followStage').isVisible());await page.bringToFront();
    await q('#followStage').check();
    await click('#clearPrompt');assert.ok(await q('#generate').isEnabled());
    const changeStage=async change=>{
      const [response]=await Promise.all([
        stagePage.waitForResponse(r=>r.url().endsWith('/api/scene')&&r.request().method()==='PUT'),
        stagePage.evaluate(arg=>arg?window.Oyster3D.setScene(arg):window.Oyster3D.command({op:'reset'}),change)
      ]);
      assert.equal(response.status(),200);
      const saved=(await response.json()).scene;
      assert.equal(saved.lights.length,change?change.lights.length:1);
    };
    await changeStage(null);
    await page.waitForFunction(()=>document.querySelectorAll('.lamp').length===1);
    assert.equal(sent,null);assert.equal(written,null);
    await changeStage(require('../../3DLight/examples/blue-hour.agent.json'));
    const [sceneDownload]=await Promise.all([stagePage.waitForEvent('download'),stagePage.locator('#exportJson').click()]);
    const downloaded=fs.readFileSync(await sceneDownload.path(),'utf8');
    assert.equal(sceneDownload.suggestedFilename(),'OysterLightLab-3DLight.json');
    assert.equal(JSON.parse(downloaded).format,'OysterLightLab/3DLight/1');
    const files=await page.evaluateHandle(text=>{
      const data=new DataTransfer();
      data.items.add(new File([text],'OysterLightLab-3DLight.json',{type:'application/json'}));return data;
    },downloaded);
    await page.locator('#photo').dispatchEvent('dragover',{dataTransfer:files});
    assert.ok(await q('#dropHint').isVisible());
    await page.locator('#photo').dispatchEvent('drop',{dataTransfer:files});
    await page.waitForFunction(()=>document.getElementById('sceneKind').innerText==='JSON');
    assert.equal(await page.locator('.lamp').count(),3);
    assert.equal(await q('#followStage').isChecked(),false);
    assert.ok(await q('#dropHint').isHidden());assert.ok(await q('#followLine').isHidden());
    assert.match(await q('.lamp').innerText(),/QR-P90/);await click('.lamp');
    assert.match(await q('#dialogBody').innerText(),/5100 K/);await click('#close');await closed();
    await changeStage(null);
    await stagePage.close();
    assert.equal(await page.locator('.lamp').count(),3);
    await click('#pickScene');
    const [live]=await Promise.all([page.waitForResponse(r=>r.url().endsWith('/api/scene')),click('#dialogBody .entry')]);
    await closed();
    const current=await live.json();assert.equal(current.lights?.length,1,current.error||'expected reset stage');
    await page.waitForFunction(()=>document.getElementById('sceneTitle').textContent.includes('1 盏'));
    await click('#pickScene');
    const [scenes]=await Promise.all([page.waitForEvent('filechooser'),page.locator('#dialogBody .entry').nth(1).click()]);
    await scenes.setFiles(path.join(__dirname,'../../3DLight/examples/blue-hour.agent.json'));
    await page.waitForFunction(()=>document.getElementById('sceneTitle').textContent.includes('蓝调暮光'));
    assert.equal(await q('#refs').isChecked(),false);
    await q('#message').fill('取消测试');await click('#generate');await click('#cancel');
    await page.waitForFunction(()=>document.getElementById('progress').hidden);
    await q('#message').fill('保留轮廓');await click('#generate');
    await page.waitForFunction(()=>document.querySelector('#model i').className==='verified');
    assert.equal(sent.message,'保留轮廓');assert.deepEqual(sent.pixels,pixels);assert.equal(sent.references.length,0);
    assert.ok(await q('#pendingInput').isHidden());
    assert.equal(sent.scene.cinematicStyle,'蓝调暮光');assert.equal(written,null);
    await click('#openReview');await click('[data-panel=history]');
    assert.ok(await page.locator('#labBody .labCard').count()>=1);
    await click('[data-panel=library]');await q('#studyPortrait').waitFor();
    assert.ok(await q('#studyPortrait').isChecked());
    await click('#addLesson');await q('#lessonScope').selectOption('portrait');
    await q('#lesson-problem').fill('侧光过宽');await q('#lesson-action').fill('按遮挡中断');
    await q('#lesson-evidence').fill('仅本地证据');await click('#saveLesson');
    await q('#exportExperience').waitFor();
    const [profileFile]=await Promise.all([page.waitForEvent('download'),click('#exportExperience')]);
    const profile=JSON.parse(fs.readFileSync(await profileFile.path(),'utf8'));
    assert.equal(await q('#modelGuide').isVisible(),false);
    assert.equal(profile.lessons[0].action,'按遮挡中断');assert.equal(profile.trials,undefined);
    const branches=page.locator('.labBranches img');
    assert.equal(await branches.count(),4);
    assert.deepEqual(await branches.evaluateAll(els=>Promise.all(els.map(async el=>{
      await el.decode();return el.src.split('/').pop();
    }))),['odin.svg','sif.svg','thor.svg','loki.svg']);
    await click('#studyPortrait');await page.waitForFunction(()=>!document.querySelector('#labBody').inert);
    assert.equal(await q('#studyPortrait').isChecked(),false);
    const [choose]=await Promise.all([page.waitForEvent('filechooser'),click('#importExperience')]);
    await choose.setFiles({name:'experience.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(profile))});
    await page.locator('#labBody button',{hasText:'确认导入'}).click();
    await q('#studyPortrait').waitFor();assert.ok(await q('#studyPortrait').isChecked());
    await click('[data-panel=check]');await q('#reviewScope').selectOption('portrait');
    await q('#nextFeedback').fill('本轮减弱侧光');await click('#closeLab');await click('#generate');
    await page.waitForFunction(()=>document.getElementById('progress').hidden);
    assert.equal(sent.feedback,'本轮减弱侧光');assert.equal(sent.experience.lessons[0].action,'按遮挡中断');
    assert.equal(sent.experience.lessons[0].evidence,undefined);
    assert.ok(sent.experience.portraitStudy);
    assert.equal(await q('#modelGuide').isVisible(),true);
    assert.equal(await q('#modelGuide').textContent(),'Guided by Yggdrasil');
    await click('#openReview');await click('#portraitReading summary');
    assert.equal(await q('#nextFeedback').inputValue(),'');
    const logo=q('#portraitReading summary img');await logo.evaluate(el=>el.decode());
    assert.equal(await logo.evaluate(el=>el.naturalWidth),128);
    assert.equal(await page.locator('#portraitReading .labBranch img').count(),2);
    const tables=page.locator('#portraitReading table');
    assert.equal(await tables.count(),2);
    assert.equal(await tables.nth(0).locator('tr').count(),8);
    assert.equal(await tables.nth(1).locator('tr').count(),6);
    for(const width of [390,328,1400]){
      await page.setViewportSize({width,height:820});
      assert.ok(await q('#lab').evaluate(e=>e.scrollWidth<=e.clientWidth+1),'review overflow '+width);
    }
    await click('#closeLab');
    await page.locator('#gain').fill('81');await page.locator('#clip').check();
    await click('#apply');await button('取消');assert.equal(written,null);
    await click('#apply');await button('确认写入');
    await button('完成');await closed();
    assert.equal(written.gain,81);assert.equal(written.clip,true);assert.equal(written.plan.layers.length,7);
    assert.ok(await q('#apply').isDisabled());
    for(const [width,height] of [[1460,950],[1280,760],[820,750],[560,850],[390,780],[328,520]]){
      await page.setViewportSize({width,height});
      const layout=await page.evaluate(()=>({
        overflow:document.documentElement.scrollWidth>innerWidth+1,
        controls:[...document.querySelectorAll('.actions button,.tools,.switcher,.titlebar,.bottomline')].filter(t=>t.scrollWidth>t.clientWidth+1).map(t=>t.className)
      }));
      assert.deepEqual(layout,{overflow:false,controls:[]},JSON.stringify({width,layout}));
    }
    assert.deepEqual(errors,[]);
    await page.reload();
    await q('#loading').waitFor({state:'hidden'});
    await page.locator('#photo').dispatchEvent('drop',{dataTransfer:await page.evaluateHandle(text=>{
      const data=new DataTransfer();data.items.add(new File([text],'light.json',{type:'application/json'}));return data;
    },downloaded)});
    await page.waitForFunction(()=>document.querySelectorAll('.lamp').length===3);
    assert.equal(await q('#message').inputValue(),'');
    assert.equal(await page.locator('.layer').count(),0);
    assert.ok(await q('#apply').isDisabled());assert.ok(await q('#generate').isEnabled());
    sent=null;await click('#generate');
    await page.waitForFunction(()=>document.querySelector('#model i').className==='verified');
    assert.equal(sent.message,require('../paint').sceneInstruction);
    assert.equal(sent.scene.lights[1].model,'SB-FW-35160');
    assert.deepEqual(sent.scene,JSON.parse(downloaded));
    await click('#files');
    const [from3D]=await Promise.all([page.waitForEvent('filechooser'),page.locator('#dialogBody .entry').nth(2).click()]);
    await from3D.setFiles(path.join(__dirname,'../examples/blue-hour-json-only.lightpaint.json'));
    await button('载入方案');await closed();
    await page.waitForFunction(()=>document.querySelectorAll('.layer').length===8);
    assert.equal(await page.locator('.lampEye:visible').count(),3);
    await click('.lampEye');assert.equal(await page.locator('.layer.off').count(),4);
    await click('#undo');assert.equal(await page.locator('.layer.off').count(),0);
    await q('#message').fill('光向微调');
    assert.equal(await page.locator('.lampEye:visible').count(),0);
    await q('#message').fill('');assert.equal(await page.locator('.lampEye:visible').count(),3);
    for(const width of [328,390,750,1100]){
      await page.setViewportSize({width,height:850});
      assert.equal(await q('#lampList').evaluate(x=>x.scrollWidth>x.clientWidth+1),false);
    }
    assert.deepEqual(errors,[]);
    console.log('LightPaint browser OK (6 widths, edits, undo, real 3D export, drop, live follow, scene-only input, cancel, write confirmation)');
  }finally{await browser?.close();await server.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
