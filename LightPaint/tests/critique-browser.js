'use strict';
// Run with Playwright. A detached in-memory document exercises the full
// consent and review sequence. No image leaves this process or local browser.
const {strict:assert}=require('node:assert');
const {chromium}=require('playwright');
const fs=require('node:fs'),path=require('node:path');
const png=require('../lib/png'),P=require('../paint');
const {start}=require('../server'),demo=require('../assets/example.json');
const pixels=fs.readFileSync(path.join(__dirname,'../assets/studio.png'));
const image=png.decode(pixels);
const fake={token:'test-document',document:{id:45,width:image.width,height:image.height,
  name:'光影练习.psd',depth:8,history:777,selection:false},image,pixels};
let checked=0,applies=0,proofs=0;
const studio={
  client:{connect:async()=>({name:'fixture'})},close(){},status:()=>({count:1}),
  async capture(){return fake;},snapshot(token){assert.equal(token,fake.token);return fake;},
  async apply(){applies++;throw Error('Unexpected write');},
  async overview({token,plan,gain}){
    assert.equal(token,fake.token);
    proofs++;
    const data=P.composite(image,plan.layers,plan.layers.map(l=>P.mask(l,image)),gain);
    return {engine:'photoshop',pixels:png.encode({...image,data}).toString('base64'),
      native:{...require('../review').evaluate(image,data,plan.probes),grid:{width:image.width,height:image.height,bits:8}},
      layers:plan.layers.length,width:image.width,height:image.height};
  }
};
async function run(){
  const root=process.env.OYSTER_UI_CAPTURE;
  let browser;
  const server=await start(0,{studio,
    generate:async()=>({model:'fixture',plan:{...structuredClone(demo.plan),
       probes:[{role:'lit',x:406,y:510,radius:21},{role:'background',x:586,y:779,radius:19}]}}),
    critique:async input=>{
      checked++;
      assert.equal(input.reading.grid.width,image.width);
      assert.ok(input.reading.localImpact.some(r=>r.role==='lit'));
      assert.equal(input.allowWindow,checked===1);
      assert.ok(input.after.length>0&&input.pixels.length>0);
      assert.equal(input.detail,'保留眼睛和投影');
      if(checked===3)return {summary:'当前色温已经合适。',edits:[]};
      return {summary:'左侧亮面可以稍暖一些。面颊与投影交界处保持原来的软硬过渡。',edits:[
        {action:'strength',layer:2,opacity:45,name:'左脸亮面',purpose:'降低高光强度，保留眼部轮廓。',settings:null},
        {action:'add',layer:2,opacity:37,name:'左侧暖反射',purpose:'仅让靠近灯的一侧获得暖色环境反射。',settings:{
          adjustment:P.adjustments.create('colorBalance'),curve:[],luminosity:false,blend:'normal',color:'#FFFFFF'}}
      ]};
    }
  });
  try{
    browser=await chromium.launch({executablePath:process.env.OYSTER_CHROME||undefined,headless:true,chromiumSandbox:true});
    const page=await browser.newPage({viewport:{width:1440,height:944}});
    page.setDefaultTimeout(13000);
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    const q=id=>page.locator('#'+id),click=id=>q(id).click(),idle=()=>q('progress').waitFor({state:'hidden'});
    const capture=async name=>{if(root)await page.screenshot({path:path.join(root,name+'.png')});};
    await page.goto(server.address);await page.locator('.layer.selected').first().waitFor();await idle();
    await click('read');await page.waitForFunction(()=>document.querySelector('#fileTitle').textContent.includes('光影练习'));
    await idle();await q('message').fill('保留暗部，微调冷暖。');
    await click('generate');await page.locator('.layer.selected').first().waitFor();await idle();
    assert.ok(await q('openCritique').isEnabled());
    await click('verifyPS');await idle();
    assert.match(await q('proofQuality').innerText(),/原尺寸已校样/);
    await click('openReview');
    assert.match(await q('labBody').innerText(),/Photoshop 原尺寸测量/);
    await click('closeLab');
    assert.match(await q('proofQuality').innerText(),/已校样/);
    await click('openCritique');await q('critiqueDetail').fill('保留眼睛和投影');
    await page.keyboard.press('Escape');
    assert.equal(checked,0);assert.equal(proofs,1);
    const initial=await page.locator('.layer').count();
    async function request(){
      await click('openCritique');await page.locator('#critiqueRequest [value="ok"]').click();
      await q('critiqueDialog').waitFor({state:'visible'});
    }
    assert.equal(await q('critiqueWindow').isChecked(),false);
    await q('critiqueWindow').evaluate(c=>{c.checked=true;});
    await request();
    assert.equal(await page.locator('#critiqueLog section').count(),2);
    await q('critiqueWindow').evaluate(c=>{c.checked=false;});
    await q('critiqueSplit').fill('36');await capture('critique');
    assert.ok(await q('critiqueImpact').isVisible());
    assert.match(await q('critiqueStats').innerText(),/按原尺寸合成测量/);
    await page.locator('#critiqueImpact summary').click();
    assert.match(await q('impactList').innerText(),/目标受光面/);
    await capture('impact');
    for(const width of [790,640,390,320,1440]){
      await page.setViewportSize({width,height:900});
      const over=await page.evaluate(()=>['critiqueDialog','critiqueLog','critiqueCompare'].filter(id=>{
        const n=document.getElementById(id);return n.scrollWidth>n.clientWidth+2;}));
      assert.deepEqual(over,[],width+'px width overflow '+over.join(', '));
      if(width===390)await capture('critique-mobile');
    }
    await click('quitCritique');await idle();
    assert.equal(await page.locator('.layer').count(),initial);
    await request();await click('takeCritique');await idle();
    assert.equal(await page.locator('.layer').count(),initial+1);
    assert.match(await q('proofQuality').innerText(),/已校样/);
    await click('openReview');await page.locator('#labBody').getByText('Photoshop 原尺寸测量',{exact:false}).waitFor();
    await click('closeLab');
    await click('undo');assert.equal(await page.locator('.layer').count(),initial);
    assert.match(await q('proofQuality').innerText(),/快速/);
    await request();assert.ok(await q('takeCritique').isHidden());
    await page.keyboard.press('Escape');await idle();
    assert.equal(checked,3);assert.equal(applies,0);
    await q('message').fill('全新灯位描述');assert.ok(await q('openCritique').isDisabled());
    assert.deepEqual(errors,[]);
    console.log('OK: PS overview, consent, before/after, decline, accept, undo, no-op, stale drafts and mobile');
  }finally{await browser?.close();await server.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
