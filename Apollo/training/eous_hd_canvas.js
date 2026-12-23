'use strict';
// A private, offline Chromium canvas. Read one public A2D2 development PNG
// from stdin and return only the normalized RGBA-compatible PNG on stdout.
// No profile or existing browser session is attached to this experiment.
const {chromium}=require('playwright');
const fs=require('node:fs');

async function preview(input){
  if(input.length<24||input.length>10*1024*1024||input.readUInt32BE(0)!==0x89504E47||
     input.readUInt32BE(16)!==1920||input.readUInt32BE(20)!==1208)throw Error('A2D2 PNG expected');
  const browser=await chromium.launch({headless:true,channel:'chrome',args:['--disable-gpu','--disable-background-networking','--disable-sync']});
  try{
    const context=await browser.newContext({offline:true,serviceWorkers:'block'});
    await context.route('**/*',route=>route.abort());
    const page=await context.newPage();
    await page.setContent('<input id="original" type="file" accept="image/png">');
    await page.setInputFiles('#original',{name:'frame.png',mimeType:'image/png',buffer:input});
    const result=await page.evaluate(async()=>{
      const file=document.querySelector('#original').files[0];
      const bitmap=await createImageBitmap(file,{imageOrientation:'from-image'});
      try{
        const c=document.createElement('canvas');
        const scale=Math.min(1,1800/Math.max(bitmap.width,bitmap.height));
        c.width=Math.round(bitmap.width*scale);c.height=Math.round(bitmap.height*scale);
        const ctx=c.getContext('2d',{alpha:false});
        ctx.fillStyle='white';ctx.fillRect(0,0,c.width,c.height);
        ctx.imageSmoothingQuality='high';ctx.drawImage(bitmap,0,0,c.width,c.height);
        const blob=await new Promise(resolve=>c.toBlob(resolve,'image/png'));
        const bytes=new Uint8Array(await blob.arrayBuffer());
        let binary='';
        for(let i=0;i<bytes.length;i+=32768)binary+=String.fromCharCode(...bytes.subarray(i,i+32768));
        return {width:c.width,height:c.height,base64:btoa(binary)};
      }finally{bitmap.close();}
    });
    if(result.width!==1800||result.height!==1133)throw Error('Unexpected canvas dimensions');
    return {png:Buffer.from(result.base64,'base64'),engine:browser.version()};
  }finally{await browser.close();}
}
if(require.main===module)preview(fs.readFileSync(0)).then(({png,engine})=>{
  process.stderr.write(JSON.stringify({engine,playwright:require('playwright/package.json').version}));
  process.stdout.write(png);
}).catch(err=>{console.error(err.message);process.exitCode=1;});
