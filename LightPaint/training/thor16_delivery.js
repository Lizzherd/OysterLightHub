'use strict';
// Private integration check. One live Apollo worker response, one matching
// overview and the local trial enter through stdin. Return aggregate flags only.
const fs=require('node:fs');
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {attach}=require('./thor16_trial');
const png=require('../lib/png');
const Apollo=require('../../Apollo/bridge');
const fields=['relativeLuma','highlightSpan','shadowSpan','relativeRB','vsPerson'];

async function check(){
  process.env.OYSTER_THOR_SPATIAL='1';
  process.env.OYSTER_THOR_TREE='0';
  const baseline=require('../lib/thor');
  delete require.cache[require.resolve('../lib/thor')];
  process.env.OYSTER_THOR_TREE='1';
  const thor=require('../lib/thor');
  const {Experience}=require('../lib/experience');
  const {pixels,report,trial,record}=JSON.parse(fs.readFileSync(0,'utf8'));
  assert.equal(thor.summary.treeVersion,'1.6.0');
  const preview=attach(baseline,Buffer.from(trial,'base64'),record);
  assert.deepEqual(preview.active,['tree']);
  const image=png.decode(Buffer.from(pixels,'base64'));
  const decoded=png.decode(Buffer.from(report.mask,'base64'),image);
  const signature=createHash('sha256').update(pixels+report.signature).digest('hex');
  image.apollo={signature,data:decoded.data,nodes:report.nodes,materials:report.materials};
  const apollo=Apollo.guidance(report);
  const simple=baseline.prepare(image);
  const context=thor.prepare(image,undefined,apollo);
  const tree=thor.inspect(context,'tree');
  const building=thor.inspect(context,'building');
  assert.deepEqual(building,baseline.inspect(simple,'building'));
  const input={message:'校对人像与背景的自然受光。',references:[],apollo};
  const ctx=await new Experience(null).prepare(input,'integration',{scope:'portrait'},{image});
  const out=ctx.experience.surfaceStudy;
  const row=out?.background.find(n=>['树木','棕榈树'].includes(report.nodes[n.id-1].label));
  const delivered=row?.conditionalVersion==='1.6.0';
  const match=tree?.version==='1.6.0';
  if(match){
    const candidate=preview.inspect(preview.prepare(image,report,decoded.data),'tree');
    assert.equal(candidate.version,'1.6.0-research');
    for(const k of fields)for(let j=0;j<3;j++){
      assert.ok(Math.abs(candidate.bands[k][j]-tree.bands[k][j])<1e-8);
      if(delivered)assert.equal(row.bands[k][j],Math.round(tree.bands[k][j]*10)/10);
    }
  }else assert.deepEqual(tree,baseline.inspect(simple,'tree'));
  if(delivered)assert.ok(match);
  if(out)assert.doesNotMatch(JSON.stringify(out),/"(votes|owner|signature|mask|nodes|grid|data)"\s*:/);
  return {
    person:apollo.regions.some(n=>n.kind==='person'&&!n.review&&n.confidence>=.56&&n.coverage>=1.8),
    treeInSummary:!!row,localCorrection:match,delivered,buildingPreserved:true
  };
}

check().then(result=>process.stdout.write(JSON.stringify(result))).catch(()=>{
  process.stderr.write('Thor delivery check failed. No source data or image retained.\n');
  process.exitCode=1;
});
