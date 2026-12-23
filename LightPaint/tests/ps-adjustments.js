'use strict';
// Opt-in live integration with a synthetic gray/color chart. No active file
// is rendered, saved or read. Every Photoshop action runs inside one call
// between opening a unique temporary PNG and closing only that document.
const test=require('node:assert/strict'),path=require('node:path'),fs=require('node:fs/promises');
const {randomUUID}=require('node:crypto');
const P=require('../paint'),png=require('../lib/png'),N=require('../lib/native');
const {PhotoshopMCP}=require('../lib/ps-client'),{temporary}=require('../lib/photoshop');
const width=512,height=256;
function chart(){
  const data=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const v=x%256,i=(y*width+x)*4;
    data.set(x<256?[v,v,v,255]:[v,y,(17*x+13*y)%256,255],i);
  }
  return {width,height,data};
}
function common(index){
  return {name:'Control '+index,source:0,color:'#FFD390',blend:'normal',tones:'all',opacity:38,
    regions:[{op:'paint',shape:'gradient',points:[{x:0,y:0},{x:0,y:1000}],style:'linear',
      midpoint:50,smoothness:0,flow:100}],
    finish:{...P.precision.defaultFinish(),rangeSource:'underlying',range:[35,75,182,224]}};
}
function makePlan(mixed){
  const fill=common(0);
  if(!mixed){
    fill.opacity=100;fill.color='#FFFFFF';
    fill.regions=[{op:'paint',shape:'polygon',radius:0,feather:0,flow:100,
      points:[{x:-10,y:-10},{x:1010,y:-10},{x:1010,y:1010},{x:-10,y:1010}]}];
  }
  const c=common(11);
  const layers=[fill,...(mixed?controls.map((adjustment,i)=>({...common(i+1),adjustment})):[])];
  if(mixed)layers.push({...c,finish:{...c.finish,curve:[-5,12,3],luminosity:true},
    colorRange:{mode:'protect',colors:['#FBF3DE'],tolerance:4,feather:7,lightness:75},
    regions:[...c.regions,{shape:'brush',op:'erase',points:[
      {x:150,y:320,radius:35,flow:65,feather:62,featherLeft:5},
      {x:840,y:440,radius:15,flow:78,feather:25,featherLeft:2}
    ]}]});
  return P.validate({summary:'控制图检查',layers});
}
function escape(s){
  return JSON.stringify(s.replaceAll('\\','/')).replace(/[^\x00-\x7f]/g,c=>'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'));
}
async function render(client,depth,mixed,range){
  return temporary(async dir=>{
    const file=path.join(dir,'oyster-chart-'+randomUUID()+'.png');
    const out=path.join(dir,'result.png'),image=chart();
    await fs.writeFile(file,png.encode(image),{flag:'wx'});
    image.depth=depth;
    const plan=makePlan(mixed);
    if(range)plan.layers[0].finish.range=range;
    const layers=await N.renderFiles({document:{depth},image},{image},plan,dir,false);
    test.equal(layers.length,mixed?12:1);
    test.ok(layers.every(l=>l.blendIf.length===4));
    const job={action:'apply',layers,gain:100,clip:false,groupName:'Oyster chart'};
    const marker='var d=active(),info=describe(d);';
    const base=client.script(job);
    test.equal(base.split(marker).length,2);
    const script=base.slice(base.indexOf('(function(job)')).replace(marker,marker+
      'if(d.id!==chartDoc.id||info.width!==512||info.height!==256||info.depth!=='+depth+
      '||d.layers.length!==1)fail("Wrong test target");job.document=info;');
    test.ok(script.startsWith('(function(job)'));
    const jsx='(function(){var prev=app.documents.length?app.activeDocument:null,old=app.displayDialogs,'+
     'f=new File('+escape(file)+'),chartDoc=null,rendered=null;try{app.displayDialogs=DialogModes.NO;'+
     'for(var k=0;k<app.documents.length;k++)if(app.documents[k].name===f.name)throw Error("Chart already open");'+
     'chartDoc=app.open(f);if(chartDoc.fullName.fsName!==f.fsName)throw Error("Wrong path");'+
     (depth===16?'chartDoc.bitsPerChannel=BitsPerChannelType.SIXTEEN;':'')+
     'var result='+script+'\n'+
     'if(chartDoc.layerSets.length===1){rendered=chartDoc.duplicate("Oyster proof chart",true);'+
     'if(rendered.bitsPerChannel!==BitsPerChannelType.EIGHT)rendered.bitsPerChannel=BitsPerChannelType.EIGHT;'+
     'var save=new PNGSaveOptions();save.compression=1;'+
     'rendered.saveAs(new File('+escape(out)+'),save,true,Extension.LOWERCASE);}return result;'+
     '}finally{try{if(rendered)rendered.close(SaveOptions.DONOTSAVECHANGES);}finally{'+
     'try{if(chartDoc)chartDoc.close(SaveOptions.DONOTSAVECHANGES);}finally{'+
     'app.displayDialogs=old;if(prev)app.activeDocument=prev;}}}})();';
    await client.connect();
    const answer=await client.rpc('tools/call',{name:'photoshop_run_jsx',
      arguments:{jsx,progId:'Photoshop.Application',timeoutSeconds:140}},150000);
    if(answer.isError)throw Error(answer.content[0].text.slice(0,420));
    const result=JSON.parse(decodeURIComponent(JSON.parse(answer.content[0].text).photoshopResult));
    test.ok(result.ok,result.error);
    test.deepEqual(result.layers.map(l=>l.adjustment),
      layers.map(l=>l.adjustment?.kind||(l.curve?'curves':'solid')));
    test.ok(result.layers.every(l=>l.mask&&l.nativeSize));
    const actual=png.decode(await fs.readFile(out),image).data;
    const expected=P.composite(image,plan.layers,plan.layers.map(l=>P.mask(l,image)));
    const sample=[],mae=[0,0],max=[0,0];
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){
      const i=(y*width+x)*4,col=x>=256?1:0;
      for(let k=0;k<3;k++){
        const d=Math.abs(actual[i+k]-expected[i+k]);
        mae[col]+=d/(256*height*3);
        max[col]=Math.max(max[col],d);
      }
    }
    for(const x of [0,25,55,110,180,203,238,255])sample.push(actual[(width*85+x)*4]);
    console.log(JSON.stringify({depth,range:plan.layers[0].finish.range,methods:layers.length,mae:mae.map(v=>+v.toFixed(4)),max,sample}));
    if(!mixed){
      test.ok(max[0]<=2&&mae[0]<.5,'Check gray Blend If positions');
      test.ok(max[1]<=3&&mae[1]<.5,'Check colored Blend If response');
    }else{
      test.ok(mae[0]<2&&mae[1]<2.5,'Recheck the combined adjustment stack');
      test.ok(sample[3]>111&&sample[6]<=239,'The group should affect middle tones only');
    }
  });
}
async function main(){
  const client=new PhotoshopMCP();
  try{
    const items=process.argv.slice(2);
    for(const spec of items.length?items:['8','8x12','16','16x12']){
      if(!/^(8|16)(x12)?$/.test(spec))throw Error('Expected 8, 16, 8x12 or 16x12');
      const depth=Number(spec.split('x')[0]),mixed=spec.includes('x');
      await render(client,depth,mixed);
      if(!mixed)for(const range of [[11,106,143,245],[55,55,160,160]])
        await render(client,depth,mixed,range);
    }
  }finally{client.close();}
}
const controls=[
  {
    "kind": "levels",
    "black": 5,
    "white": 247,
    "gamma": 1.12,
    "floor": 2,
    "ceiling": 251
  },
  {
    "kind": "exposure",
    "stops": 0.52,
    "offset": 0.004,
    "gamma": 1.04
  },
  {
    "kind": "brightnessContrast",
    "brightness": 17,
    "contrast": 14
  },
  {
    "kind": "colorBalance",
    "shadows": [
      -14,
      2,
      12
    ],
    "midtones": [
      12,
      -3,
      -5
    ],
    "highlights": [
      8,
      1,
      -9
    ],
    "preserveLuminosity": true
  },
  {
    "kind": "hueSaturation",
    "hue": 13,
    "saturation": 17,
    "lightness": -4
  },
  {
    "kind": "vibrance",
    "vibrance": 22,
    "saturation": 8
  },
  {
    "kind": "photoFilter",
    "density": 24,
    "preserveLuminosity": true
  },
  {
    "kind": "channelCurves",
    "red": [
      5,
      10,
      2
    ],
    "green": [
      -2,
      3,
      4
    ],
    "blue": [
      12,
      3,
      -8
    ]
  },
  {
    "kind": "selectiveColor",
    "group": "neutrals",
    "cyan": 18,
    "magenta": -11,
    "yellow": -8,
    "black": 6
  },
  {
    "kind": "gradientMap",
    "shadows": "#10244B",
    "midtones": "#83634E",
    "highlights": "#FFF1CC"
  }
];
if(require.main===module)main().catch(e=>{console.error(e.message);process.exitCode=1;});
else module.exports={chart,makePlan};
