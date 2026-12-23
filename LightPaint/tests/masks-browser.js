'use strict';
// The browser starts on the bundled practice scene. No Photoshop or model call.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const path=require('node:path'),fs=require('node:fs');
const {start}=require('../server');
const P=require('../paint');
(async()=>{
  const studio={close(){},client:{connect:async()=>({name:'fixture'})}};
  const server=await start(0,{studio});
  let browser;
  try{
    browser=await chromium.launch({executablePath:process.env.OYSTER_CHROME||undefined,headless:true,chromiumSandbox:true});
    const page=await browser.newPage({locale:'zh-CN',viewport:{width:1376,height:906}});
    const q=s=>page.locator(s).first(),click=s=>q(s).click(),problems=[];
    page.on('pageerror',e=>problems.push(e.message));
    page.setDefaultTimeout(7200);
    const savePlan=async()=>{
      await click('#files');
      const [file]=await Promise.all([page.waitForEvent('download'),click('#dialogBody .entry')]);
      return P.validate(JSON.parse(fs.readFileSync(await file.path(),'utf8')).plan);
    };
    await page.goto(server.address);
    await q('#loading').waitFor({state:'hidden',timeout:13000}).catch(async e=>{console.error(problems,await q('#toast').textContent());throw e;});
    assert.ok(await page.locator('.layer').count());
    await click('#addLayer');
    await q('#brushKind').selectOption('linear');
    await q('#midpoint').fill('68');await q('#flow').fill('51');
    const rect=await q('#photo').boundingBox();
    const x=rect.x+rect.width*.19,y=rect.y+rect.height*.32;
    await page.mouse.move(x,y);
    await page.mouse.down();
    await page.mouse.move(x+.54*rect.width,y+.29*rect.height,{steps:5});
    assert.ok(await q('#gradientLine').isVisible());
    await page.mouse.up();
    await q('#gradientLine').waitFor({state:'hidden'});
    await click('#mask');
    const maskValue=()=>q('#after').evaluate(c=>{
      const get=(x,y)=>c.getContext('2d').getImageData(Math.round(c.width*x),Math.round(c.height*y),1,1).data[0];
      return [get(.17,.3),get(.45,.46),get(.77,.65)];
    });
    const [a,b,c]=await maskValue();
    assert.ok(a>b&&b>c&&a>120&&c<3,JSON.stringify({a,b,c}));
    await click('#undo');
    assert.deepEqual(await maskValue(),[0,0,0]);
    await click('#redo');
    assert.deepEqual(await maskValue(),[a,b,c]);
    await page.mouse.click(x,y);
    await click('#rangePanel summary');
    await q('#sampleMode').selectOption('protect');
    await click('#samplePick');
    assert.equal(await q('#samplePick').getAttribute('aria-pressed'),'true');
    await page.mouse.click(x,y);
    await q('#sampleColors input').waitFor();
    const color=await q('#sampleColors input').inputValue();
    assert.match(color,/^#[a-f0-9]{6}$/);
    await q('#sampleTolerance').fill('6.5');
    await q('#sampleTolerance').press('Tab');
    await q('#sampleLight').fill('35');
    await q('#sampleLight').press('Tab');
    assert.equal(await q('#sampleMode').inputValue(),'protect');
    await click('#samplePick');await page.mouse.click(x+.4*rect.width,y+.31*rect.height);
    assert.equal(await page.locator('#sampleColors input').count(),2);
    await click('#sampleColors button');
    assert.equal(await page.locator('#sampleColors input').count(),1);
    await click('#undo');
    assert.equal(await page.locator('#sampleColors input').count(),2);
    const plan=await savePlan(),layer=plan.layers.find(l=>l.colorRange);
    assert.equal(layer.colorRange.colors[0],color.toUpperCase());
    assert.equal(layer.colorRange.lightness,35);
    assert.equal(layer.colorRange.tolerance,6.5);
    const g=layer.regions.filter(r=>r.shape==='gradient');
    assert.equal(g.length,1);assert.equal(g[0].midpoint,68);assert.equal(g[0].flow,51);
    await click('#tracePanel summary');
    await click('#tracePick');
    await page.mouse.click(x,y);
    await q('#traceRows>div').waitFor();
    assert.match(await q('#traceRows').innerText(),/颜色范围/);
    assert.match(await q('#traceTotal').innerText(),/0%/);
    assert.ok(await q('#traceMarker').isVisible());
    await click('#tracePick');await page.keyboard.press('Escape');
    assert.equal(await q('#tracePick').getAttribute('aria-pressed'),'false');
    if(process.env.OYSTER_UI_CAPTURE){
      await q('#tracePanel').scrollIntoViewIfNeeded();
      await page.screenshot({path:path.join(process.env.OYSTER_UI_CAPTURE,'trace.png')});
    }
    const again=await savePlan();
    assert.deepEqual(again,plan);
    await click('#tracePanel summary');
    await q('#traceMarker').waitFor({state:'hidden'});
    await click('[data-tool=erase]');
    await q('#brushKind').selectOption('radial');
    for(const width of [1670,1510,1376,1200,910,815,768,400,360]){
      await page.setViewportSize({width,height:906});
      await page.waitForTimeout(100);
      const sizes=await page.evaluate(()=>{
        const tools=document.querySelector('.brushTools'),rect=tools.getBoundingClientRect();
        const stage=document.getElementById('stage').getBoundingClientRect();
        const overlaps=['.tools','#zoomTools'].some(sel=>{
          const r=document.querySelector(sel).getBoundingClientRect();
          return rect.left<r.right&&rect.right>r.left&&rect.top<r.bottom&&rect.bottom>r.top;
        });
        return {width:innerWidth,overflow:document.documentElement.scrollWidth-innerWidth,
          out:Math.max(0,stage.left-rect.left,rect.right-stage.right,tools.scrollWidth-tools.clientWidth),overlaps};
      });
      if(process.env.OYSTER_UI_CAPTURE&&[1376,400].includes(width)){
        await q('#rangePanel').scrollIntoViewIfNeeded();
        await page.screenshot({path:path.join(process.env.OYSTER_UI_CAPTURE,'mask-'+width+'.png')});
      }
      assert.ok(sizes.overflow<2&&sizes.out<2&&!sizes.overlaps,JSON.stringify(sizes));
    }
    await click('#sampleReset');
    assert.equal(await q('#sampleSettings').isVisible(),false);
    assert.deepEqual(problems,[]);
    console.log('Directional gradients, taps, source colors, undo, export and layout passed.');
  }finally{await browser?.close();await server.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
