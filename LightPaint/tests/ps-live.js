'use strict';
// Explicit interactive test. It creates only synthetic scratch documents and restores the frontmost document.
const assert=require('node:assert/strict');
const fs=require('node:fs/promises'),path=require('node:path');
const {PhotoshopMCP}=require('../lib/ps-client');
const {temporary}=require('../lib/photoshop');
const P=require('../paint'),png=require('../lib/png');
const practice=P.validate(require('../assets/example.json').plan);
const from3D=P.validate(require('../examples/blue-hour-json-only.lightpaint.json').plan);
class Fixture extends PhotoshopMCP{
  script(job){
    const call=super.script(job).trim().replace(/;$/,'');
    const folder=path.dirname(job.preview).replaceAll('\\','/');
    const saveProof=process.env.OYSTER_SAVE_TEST&&['full','scene'].includes(job.test)?
      'var opts=new PhotoshopSaveOptions();opts.layers=true;opts.embedColorProfile=true;scratch.saveAs(new File(tmp+"/example.psd"),opts,true,Extension.LOWERCASE);':'';
    return '(function(){var preserved=app.documents.length?app.activeDocument:null;'+
      'var scratch,answer,mode='+JSON.stringify(job.test)+',before,after,guard,oldId,prev,output;'+
      'var tmp='+JSON.stringify(folder)+';'+
      'function hist(){var r=new ActionReference();r.putEnumerated(stringIDToTypeID("historyState"),stringIDToTypeID("ordinal"),stringIDToTypeID("targetEnum"));return executeActionGet(r).getInteger(stringIDToTypeID("ID"));}'+
      'function save(d,p){var c=d.duplicate("Oyster scratch comparison",true);try{c.bitsPerChannel=BitsPerChannelType.EIGHT;c.saveAs(new File(tmp+"/"+p+".png"),new PNGSaveOptions(),true,Extension.LOWERCASE);}finally{c.close(SaveOptions.DONOTSAVECHANGES);app.activeDocument=d;}}'+
      'try{scratch=app.open(new File(tmp+"/input.png"));'+
      'scratch.bitsPerChannel=mode==="selection"?BitsPerChannelType.SIXTEEN:BitsPerChannelType.EIGHT;'+
      'if(mode==="selection"){var u=app.preferences.rulerUnits;try{app.preferences.rulerUnits=Units.PIXELS;scratch.selection.select([[0,0],[800,0],[800,1240],[0,1240]]);}finally{app.preferences.rulerUnits=u;}}'+
      'oldId=hist();before=scratch.layers.length;'+
      'var grab='+call+';'+
      'if(decodeURIComponent(grab).indexOf(\'"ok":true\')<0){answer=grab;}else{'+
      'if(mode==="conflict")scratch.artLayers.add();'+
      'var applied='+call.replace('"action":"capture"','"action":"apply"').replace('"document":null',
        '"document":{id:scratch.id,history:oldId,width:1600,height:1240,selection:mode==="selection",depth:mode==="selection"?16:8}')+';'+
      'after=scratch.layers.length;var changed=hist()!==oldId;'+
      'if(mode==="conflict"||mode==="rollback"){answer=encodeURIComponent(\'{"ok":true,"failed":\'+(decodeURIComponent(applied).indexOf(\'"ok":false\')>=0)+\',"changed":\'+changed+\',"count":\'+after+\'}\');}'+
      'else if(decodeURIComponent(applied).indexOf(\'"ok":true\')<0){answer=applied;}else{'+
      'var group=scratch.layerSets[0],n=group.layers.length,valid=true,selected=false;'+
      // Keep the wrapper ASCII like the production transport through Windows PowerShell 5.
      'for(var k=0;k<n;k++){var l=group.layers[k];valid=valid&&(l.kind===LayerKind.SOLIDFILL);'+
      'if(mode==="scene"&&l.name.indexOf(String.fromCharCode(0x5149,0x6e90))!==0)throw Error("source ID missing");}'+
      'try{selected=!!scratch.selection.bounds;}catch(ignored){}'+
      saveProof+'save(scratch,"after");scratch.activeHistoryState=scratch.historyStates[scratch.historyStates.length-2];'+
      'answer=encodeURIComponent(\'{"ok":true,"count":\'+n+\',"original":\'+before+\',"after":\'+after+\',"fill":\'+valid+\',"selection":\'+selected+\',"undo":\'+(scratch.layers.length===before&&hist()===oldId)+\'}\');}}'+
      '}catch(err){answer=encodeURIComponent(\'{"ok":false,"error":"JSX check failed at \'+err.line+\'"}\');}finally{if(scratch)scratch.close(SaveOptions.DONOTSAVECHANGES);if(preserved)app.activeDocument=preserved;}return answer;})();';
  }
}
async function main(mode){
  const client=new Fixture();
  const demo=mode==='scene'?from3D:practice;
  try{
    await temporary(async dir=>{
      const src=path.join(dir,'input.png');
      await fs.copyFile(path.join(__dirname,'../assets/studio.png'),src);
      const img=png.decode(await fs.readFile(src)),layers=[],masks=[];
      const small=mode==='scaled';
      // Exercise Photoshop's real document-size mask resampling with half-resolution preview masks.
      const working=small?{width:800,height:620,data:new Uint8ClampedArray(800*620*4)}:img;
      if(small)for(let y=0;y<620;y++)for(let x=0;x<800;x++){
        const p=(y*2*img.width+x*2)*4;
        working.data.set(img.data.subarray(p,p+4),(y*800+x)*4);
      }
      for(const l of demo.layers){
        const mask=P.mask(l,img),file=path.join(dir,'mask-'+masks.length+'.png');
        masks.push(mask);await fs.writeFile(file,png.encode(working,small?P.mask(l,working):mask));
        layers.push({file,name:P.photoshopName(l),opacity:l.opacity,blend:l.blend,color:l.color});
      }
      if(mode==='rollback')layers[1].file=path.join(dir,'intentionally-missing.png');
      const preview=path.join(dir,'preview.png'),selectionFile=path.join(dir,'sel.png');
      const gain=small?63:100;
      const result=await client.run({action:'capture',test:mode,preview,selectionFile,document:null,edge:small?800:1800,
        groupName:mode==='scene'?'OysterLight · 蓝调暮光三灯':'OysterLight · 绘光练习',layers,gain,clip:mode==='selection'});
      console.log(mode,result);
      if(mode==='conflict'||mode==='rollback'){
        assert.equal(result.failed,true);assert.equal(result.count,mode==='conflict'?2:1);
        assert.equal(result.changed,mode==='conflict');return;
      }
      assert.equal(result.count,demo.layers.length);
      assert.equal(result.fill,true);assert.equal(result.after,2);assert.equal(result.undo,true);
      assert.equal(result.selection,mode==='selection');
      const real=png.decode(await fs.readFile(path.join(dir,'after.png')));
      const previewImg=png.decode(await fs.readFile(preview));
      assert.equal(previewImg.width,working.width);assert.equal(previewImg.height,working.height);
      const photo=small?img:previewImg;
      let clip;
      if(mode==='selection'){
        const channel=png.decode(await fs.readFile(selectionFile));
        clip=channel.data.filter((_,i)=>i%4===0);
        assert.equal(clip[345],255);assert.equal(clip[1245],0);
      }
      const expected=P.composite(photo,demo.layers,masks,gain,clip);
      let delta=0,original=0;
      for(let i=0;i<expected.length;i++)if(i%4!==3){
        delta+=Math.abs(real.data[i]-expected[i]);original+=Math.abs(real.data[i]-photo.data[i]);
      }
      console.log('RGB error',delta/(img.width*img.height*3),'vs original',original/(img.width*img.height*3));
      assert.ok(original>100000&&delta<original*.42);
      if(process.env.OYSTER_SAVE_TEST){
        await fs.copyFile(path.join(dir,'after.png'),path.join(process.env.OYSTER_SAVE_TEST,'ps-'+mode+'.png'));
        if(mode==='full'||mode==='scene')await fs.copyFile(path.join(dir,'example.psd'),
          path.join(process.env.OYSTER_SAVE_TEST,mode==='scene'?'OysterLightLab-BlueHour.psd':'OysterLightLab-LightPaint.psd'));
      }
    });
  }finally{client.close();}
}
(async()=>{
  for(const mode of process.argv.length>2?process.argv.slice(2):['full','scene','selection','scaled','conflict','rollback'])await main(mode);
})().catch(e=>{console.error(e);process.exitCode=1});
