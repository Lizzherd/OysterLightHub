'use strict';
// Verify the in-memory path up to prompt serialization. No model or external calls.
const root=require('node:path').resolve(__dirname,'../..');
const assert=require('node:assert/strict');
const png=require(root+'/LightPaint/lib/png');
const {Experience}=require(root+'/LightPaint/lib/experience');
const Astra=require(root+'/LightPaint/lib/astra');
const Apollo=require(root+'/Apollo/bridge');
const sampler=require(root+'/LightPaint/training/sif_observation_io');
const {cheek,edge}=require(root+'/LightPaint/training/sif-observation-validation.json').confirmation.checks;
async function check(entry){
  const {face,report}=entry;
  if(!face||!report)return {state:'noLocator'};
  const {width,height,signature,nodes,materials}=report;
  const {data}=png.decode(Buffer.from(report.mask,'base64'),{width,height});
  const img={width,height,data:Buffer.from(entry.rgba,'base64'),apollo:{data,nodes,materials,signature,sifFace:face}};
  const advice=Apollo.guidance(report);
  const input={width,height,message:'核对面颊和发缘',references:[],apollo:advice};
  const memory=new Experience(null);
  const ctx=await memory.prepare(input,'probe',{scope:'portrait',apollo:{signature}},{image:img});
  const prompt=Astra.buildPrompt(input);
  const decoded=JSON.parse(prompt.split('\n').at(-1)).experience.portraitStudy;
  const local=ctx.experience.portraitStudy?.sif;
  assert.deepEqual(decoded?.sif?.imageCheck,local?.imageCheck);
  if(local) for(const values of Object.values(local.bands))assert.ok(values.every(Number.isFinite));
  // JSON serializes -0 as 0. Only allow this representation change in
  // legacy predictions. Image measurements must match exactly.
  const normal=local?{...local,bands:Object.fromEntries(Object.entries(local.bands).map(([k,v])=>[k,v.map(n=>Object.is(n,-0)?0:n)]))}:undefined;
  assert.deepEqual(decoded?.sif,normal);
  if(!decoded)return {state:'noApplicableScene'};
  const raw=sampler.inspect(entry);
  if(!decoded.sif){
    assert.equal(raw.state,'noGeometry');
    return {state:'noGeometry'};
  }
  const actual=decoded.sif.imageCheck;
  const expected=raw.readings;
  assert.deepEqual(actual?.cheeks,cheek&&Object.keys(expected?.cheeks||{}).length?expected.cheeks:undefined);
  assert.deepEqual(actual?.edges,edge&&Object.keys(expected?.edges||{}).length?expected.edges:undefined);
  assert.deepEqual(actual?.review,expected?.review?.length?expected.review:undefined);
  if(!actual)return {state:'abstained'};
  assert.doesNotMatch(JSON.stringify(actual),/landmark|sifFace|points|pixels|offsets|signature/);
  return {state:'checked',cheek:Number(!!actual.cheeks),edge:Number(!!actual.edges),review:Number(!!actual.review)};
}
async function main(){
  const lines=require('node:readline').createInterface({input:process.stdin,crlfDelay:Infinity});
  for await(const line of lines)console.log(JSON.stringify(await check(JSON.parse(line))));
}
main().catch(e=>{console.error('Unexpected portrait summary',e.name);process.exitCode=1;process.stdin.destroy()});
