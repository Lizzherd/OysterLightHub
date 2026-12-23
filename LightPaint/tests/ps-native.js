'use strict';
// Opt-in Photoshop integration check. Only documents created from the included
// studio sample may be touched. Preserve any document that was initially active.
const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {Studio,temporary}=require('../lib/photoshop');
const {PhotoshopMCP}=require('../lib/ps-client');
const png=require('../lib/png'),P=require('../paint'),N=require('../lib/native');
const vertex=(x,y,radius,flow,feather,featherLeft)=>({x,y,radius,flow,feather,featherLeft});
const plans=P.validate({summary:'原尺寸明度与细笔触',layers:[
  {name:'局部提亮',source:1,color:'#FFFFFF',opacity:75,blend:'normal',tones:'all',
   finish:{...P.precision.defaultFinish(),luminosity:true,curve:[7,19,6]},
   regions:[{shape:'ellipse',op:'paint',points:[{x:180,y:180},{x:815,y:825}],radius:0,feather:92,flow:74}]},
  {name:'微光',source:1,color:'#FFE09F',opacity:88,blend:'screen',tones:'all',
   regions:[{shape:'brush',op:'paint',points:[vertex(305,485,.32,26,.25,.1),
     vertex(455,475,1.8,90,.4,2),vertex(535,510,.67,74,.1,1),vertex(693,510,.16,5,.08,.05)]}]}
]});
async function main(depth,withSelection){
  const client=new PhotoshopMCP(),studio=new Studio(client);
  let created=null;
  async function jsx(code){
    await client.connect();
    const answer=await client.rpc('tools/call',{name:'photoshop_run_jsx',arguments:{
      jsx:'(function(){'+code+'})();',progId:'Photoshop.Application',timeoutSeconds:120}},130000);
    if(answer.isError)throw Error(String(answer.content[0].text).slice(0,420));
    return JSON.parse(answer.content[0].text).photoshopResult;
  }
  try{
    await temporary(async folder=>{
      const photo=path.join(folder,'check.png');
      await fs.copyFile(path.join(__dirname,'../assets/studio.png'),photo);
      const escaped=f=>JSON.stringify(f.replaceAll('\\','/')).replace(/[^\x00-\x7f]/g,c=>'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'));
      const answer=await jsx('var prior=app.documents.length?app.activeDocument.id:0,s=app.open(new File('+escaped(photo)+'));'+
        'var mode=app.displayDialogs,units=app.preferences.rulerUnits;'+
        'try{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;'+
        's.resizeImage(UnitValue(3200,"px"),UnitValue(2480,"px"));'+
        (depth===16?'s.bitsPerChannel=BitsPerChannelType.SIXTEEN;':'')+
        (withSelection?'s.selection.select([[0,0],[1600,0],[1600,2480],[0,2480]]);':'')+
        'return String(s.id)+","+String(prior);'+
        '}catch(e){s.close(SaveOptions.DONOTSAVECHANGES);throw e;}finally{app.displayDialogs=mode;app.preferences.rulerUnits=units;}');
      const [id,previous]=answer.split(',').map(Number);
      assert.ok(id>0);created={id,previous};
      const src=await studio.capture();
      assert.equal(src.document.id,id);assert.equal(src.document.depth,depth);
      assert.equal(src.image.width,1800);assert.equal(src.document.width,3200);
      assert.equal(src.document.selection,withSelection);
      const rect=N.rectFor(src.document,{x:500,y:500,size:768});
      const request={token:src.token,plan:plans,clip:withSelection,gain:95};
      const view=await studio.proof({...request,rect,index:1});
      assert.equal(view.engine,'photoshop');
      const preview=N.localRender(src,src.native,plans,rect,1,95,withSelection);
      let difference=0,changed=0,protectedChange=0,largest=0;
      for(let i=0;i<view.after.data.length;i++){
        if(i%4===3)continue;
        const a=view.after.data[i],b=view.before.data[i],diff=Math.abs(a-b);
        changed+=diff;difference+=Math.abs(a-preview.after.data[i]);largest=Math.max(largest,diff);
        if(withSelection&&(i>>2)%rect.width>=384)protectedChange+=diff;
      }
      const pixels=rect.width*rect.height*3;
      const out=await studio.apply(request);
      assert.deepEqual(out.maskSize,[3200,2480]);assert.equal(out.maskDepth,depth);
      assert.deepEqual(out.layers.map(r=>r.adjustment),['curves','solid']);
      assert.ok(out.layers.every(r=>r.mask&&r.nativeSize));
      const file=path.join(folder,'final.png');
      const actual=await jsx('var s=app.activeDocument;if(s.id!=='+id+')throw Error("Document changed");'+
        'var d=s.duplicate("Oyster sample audit",true);try{d.bitsPerChannel=BitsPerChannelType.EIGHT;'+
        'try{d.convertProfile("sRGB IEC61966-2.1",Intent.RELATIVECOLORIMETRIC,true,false);}catch(e){}'+
        'd.saveAs(new File('+escaped(file)+'),new PNGSaveOptions(),true,Extension.LOWERCASE);'+
        '}finally{d.close(SaveOptions.DONOTSAVECHANGES);app.activeDocument=s;}'+
        'var g=s.layerSets[0];var ok=g.layers.length==2&&g.layers[1].kind==LayerKind.CURVES&&g.layers[0].kind==LayerKind.SOLIDFILL;'+
        's.activeHistoryState=s.historyStates[s.historyStates.length-2];return ok&&s.layerSets.length===0?"ok":"fail";');
      assert.equal(actual,'ok');
      const final=N.crop(png.decode(await fs.readFile(file),src.document),rect);
      let error=0;
      for(let i=0;i<final.data.length;i++)if(i%4!==3)error+=Math.abs(final.data[i]-view.after.data[i]);
      console.log(JSON.stringify({depth,withSelection,meanChange:changed/pixels,maxChange:largest,
        meanLocalPreviewDifference:difference/pixels,proofVsWrite:error/pixels,protectedChange}));
      if(process.env.OYSTER_SAVE_TEST){
        for(const [key,img] of Object.entries({before:view.before,proof:view.after,after:final,
          mask:{width:rect.width,height:rect.height,data:Uint8ClampedArray.from(view.after.data,(_,i)=>i%4===3?255:view.mask[i>>2])}})){
          await fs.writeFile(path.join(process.env.OYSTER_SAVE_TEST,'native-'+depth+'-'+key+'.png'),png.encode(img));
        }
      }
      assert.ok(changed/pixels>.5&&largest>=8,'Missing adjustment');
      assert.ok(error/pixels<.6,'Proof diverged from final PS document');
      assert.ok(difference/pixels<3,'Unexpected PS / display difference');
      if(withSelection)assert.ok(protectedChange/pixels<.03,'Selection changed');
    });
  }finally{
    if(created)await jsx('var d,prior;for(var i=0;i<app.documents.length;i++){var doc=app.documents[i];'+
      'if(doc.id==='+created.id+')d=doc;if(doc.id==='+created.previous+')prior=doc;}'+
      'if(d&&d.name==="check.png")d.close(SaveOptions.DONOTSAVECHANGES);if(prior)app.activeDocument=prior;return "ok";');
    studio.close();
  }
}
(async()=>{for(const d of (process.argv.length>2?process.argv.slice(2).map(Number):[8,16]))await main(d,d===16);})()
  .catch(e=>{console.error(e);process.exitCode=1;});
