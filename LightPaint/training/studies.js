// Authored lighting studies. Each light is [name, modifier, horizontal, vertical,
// distance in scene units, relative intensity, Kelvin or color]. Not flash power.
// Angles, distances and levels are starting values. Re-check the actual subject.
'use strict';
const O=require('../../3DLight/optics'),L=require('../../3DLight/light');
const presets={
  '01-overcast-rim':[
    ['面部天空散射，保留眼窝', 'sky',326,45,10,62,6900],
    ['右后暖光，限发缘与花叶', 'hard',131,62,8,76,4100]
  ],
  '02-white-studio':[
    ['白棚人像，高位塑形', 'octa90',323,61,5.2,88,5500],
    ['侧向条形柔光，接衣褶暗侧', 'strip',255,75,6,27,5700],
    ['近轴轻补，只托暗颊与颈侧', 'deep',24,84,6.4,21,5450],
    ['白背景单独照明，保护发缘', 'hard',184,60,9,61,5650]
  ],
  '03-mixed-night':[
    ['夜景低位暖光，只照受光面', 'square',49,111,6,68,3500],
    ['偏高冷逆光，分离发束与肩线', 'square',249,45,7.4,37,6900],
    ['脸部微弱回光，眼窝不过亮', 'deep',346,76,5,14,5250]
  ],
  '04-editorial-pool':[
    ['杂志人像，高位主光塑颧骨', 'dish',329,58,6,80,5300],
    ['长条柔光勾轮廓，避开地面', 'strip',116,74,6,43,6300],
    ['后景光斑，主体遮挡处断开', 'spot',204,63,9,48,'#A0BBC5']
  ],
  '05-hall-rims':[
    ['漫展人像，近轴柔补保肤色', 'octa90',8,78,5.2,32,5350],
    ['左后轮廓，切开深色服装', 'strip',228,70,6.5,72,6500],
    ['右后较低轮廓，分离小腿衣摆', 'octa55',132,103,5.8,45,5800],
    ['顶上发光，保护浅色发束', 'square',184,22,7.3,52,6100]
  ],
  '06-warm-sun':[
    ['仿日光人像，偏硬主光形成投影', 'hard',319,55,10.6,87,4550],
    ['仿天光，羽化后只补阴影', 'octa90',42,61,5,26,6000],
    ['环境暖反射，限制远景和墙面', 'bounce',150,89,9,32,3000]
  ],
  '07-cool-shadow':[
    ['后上窄光，透过发丝照肩线', 'hard',174,29,7.9,93,6250],
    ['低位面部微补，保留冷色暗部', 'octa55',5,99,4.7,17,'#B5DED4']
  ],
  '08-color-backdrop':[
    ['暖中性人像主光，避开背景', 'dish',22,57,6.3,81,5050],
    ['上方条形轮廓，只照头肩', 'strip',244,52,7.2,54,6300],
    ['染色背景，禁止大面积染肤', 'hard',171,81,10,62,'#CD244C']
  ]
};
const fixtures={
  sky:{lightType:'soft_daylight'},
  hard:{lightType:'studio_key',model:'RFT-13'},
  spot:{lightType:'spot_light',model:'FLS8',beamAngle:30},
  strip:{lightType:'softbox',model:'UL-BOX-30x120',diffusion:'double',grid:true},
  square:{lightType:'softbox',model:'SB-FW-9090',sizeCm:80,diffusion:'double',grid:true},
  octa90:{lightType:'softbox',model:'UL-Octa-BOX-90',diffusion:'double',grid:true},
  octa55:{lightType:'softbox',model:'UL-Octa-BOX-60',sizeCm:55,grid:true},
  dish:{lightType:'ring_light',model:'BDR-W55',grid:true},
  deep:{lightType:'studio_fill',model:'QR-P90',diffusion:'double'},
  bounce:{lightType:'softbox',model:'SB-FW-80120',diffusion:'double'}
};
function build(){
  return Object.entries(presets).map(([id,source])=>{
    const lights=source.map(([name,type,horizontalAngle,verticalAngle,distance,intensity,color])=>{
      const tint=typeof color==='string'?{lightColor:color}:{colorMode:'temperature',colorTemperature:color};
      return {...fixtures[type],name,horizontalAngle,verticalAngle,distance,intensity,...tint};
    });
    const state=L.scene({lights,metersPerUnit:.3});
    return {id,scene:O.exportScene(state)};
  });
}
if(require.main===module){
  const path=require('node:path'),fs=require('node:fs'),dir=path.join(__dirname,'../examples/studies');
  fs.mkdirSync(dir,{recursive:true});
  for(const {id,scene} of build())
    fs.writeFileSync(path.join(dir,id+'.3dlight.json'),JSON.stringify(scene,null,2)+'\n','utf8');
}
module.exports={build};
