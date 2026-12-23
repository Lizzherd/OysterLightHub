'use strict';
// Rebuild Agent exports and the three importable steps illustrated in the project README.
const fs=require('node:fs');
const path=require('node:path');
const {exportScene}=require('../optics');
const scene=require('./portrait.json');
const M=require('../light');
const names=['01-key','02-rim','03-fill'];
const tutorial=path.join(__dirname,'tutorial');
fs.mkdirSync(tutorial,{recursive:true});
for(const [selected,step] of names.entries()){
  const lights=scene.lights.slice(0,selected+1).map((input,index)=>{
    const light={...input,name:'光源'+(index+1)};
    // Match the panel's inactive temperature slider when an RGB color is selected.
    if(input.lightColor){
      light.colorMode='color';
      light.colorTemperature=M.nearestTemperature(M.catalogue.types[input.lightType].color);
    }
    return light;
  });
  const sample=M.scene({lights,selected,metersPerUnit:scene.metersPerUnit});
  fs.writeFileSync(path.join(tutorial,step+'.json'),JSON.stringify(sample,null,2)+'\n');
}
for(const [file,style] of [['portrait.agent.json','无'],['blue-hour.agent.json','蓝调暮光']]){
  const result=exportScene({...scene,cinematicStyle:style});
  fs.writeFileSync(path.join(__dirname,file),JSON.stringify(result,null,2)+'\n');
}
const spot=exportScene(require('./right-spot.json'));
fs.writeFileSync(path.join(__dirname,'right-spot.agent.json'),JSON.stringify(spot,null,2)+'\n');
