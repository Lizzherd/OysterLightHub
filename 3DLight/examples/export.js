'use strict';
// Rebuild the example consumed by an Agent. No running panel or MCP process is required.
const fs=require('node:fs');
const path=require('node:path');
const {exportScene}=require('../optics');
const scene=require('./portrait.json');
for(const [file,style] of [['portrait.agent.json','无'],['blue-hour.agent.json','蓝调暮光']]){
  const result=exportScene({...scene,cinematicStyle:style});
  fs.writeFileSync(path.join(__dirname,file),JSON.stringify(result,null,2)+'\n');
}
