'use strict';
// Keep the decision guide paired with the actual descriptors sent to Photoshop.
const A=require('../adjustments');
const uses={
  levels:'压缩或拉开一段输入明度。black<white，floor<ceiling。通常先保持端点不动，gamma 大于 1 提亮中间调。避免两端剪切。',
  exposure:'有明确曝光差才按 stops 调整，先考虑 ±0.1 至 0.35 EV。offset 默认 0，gamma 默认 1。用亮部保护避免皮肤和白布溢出。',
  brightnessContrast:'小范围均匀提亮或恢复雾中反差。不要用整体加对比替代光位，不与同位置曝光重复叠加。',
  colorBalance:'分别调阴影、中间调、高光。每组依次是青→红、洋红→绿、黄→蓝，正向靠右。通常保留明度。适合局部冷暖分离和反射染色。',
  hueSaturation:'限制过饱和或修正局部色偏。优先很小的 saturation 增减，hue 和 lightness 无需改变时置 0。保护唇、腮红和服饰固有色。',
  vibrance:'弱色需要恢复、强色宜保留时小幅使用。注意彩色环境反射，避免浓妆和肤色失真。',
  photoFilter:'用本层 color 指定模拟色片的 #RRGGBB。以低 density 局部模拟冷暖入射，通常保留明度。',
  channelCurves:'三条通道各给三个整数，依次是输入 64、128、192 的增量。用其分离暗反光和亮边色温。中性物上检查是否染色。',
  selectiveColor:'相对可选颜色。按 group 针对一种色域，在该层蒙版内微调 CMYK 墨量，增青减红、增黄减蓝。慎动黑版和肤色红黄。',
  gradientMap:'shadows、midtones、highlights 均为 #RRGGBB。仅确有多段光色关系时用 color 混合，低不透明度保留反差。不能把电影参考图当整张滤镜。'
};
function limits(f){
  if(f.type==='number')return f.min+'…'+f.max+(f.step===1?' 整数':'');
  if(f.type==='triple')return '3 个整数 '+f.min+'…'+f.max;
  if(f.type==='choice')return Object.keys(f.choices).join('/');
  return f.type==='color'?'#RRGGBB':'true/false';
}
function guide(){
  const options=Object.entries(A.kinds).map(([kind,{fields}])=>{
    const keys=Object.entries(fields).map(([k,f])=>k+'('+limits(f)+')').join(' ');
    return kind+' '+keys+'。'+uses[kind];
  });
  return [
    '从原片诊断局部需求，区分塑造明暗、调整光色、强调材质。下列工具按需选用，禁止为展示工具堆层。purpose 简短说明该工具作用于哪块表面并保护什么。',
    '每层三选一。① 纯色填充，adjustment=null 且 finish.curve=[]。② 明度或 RGB 曲线，adjustment=null 且 finish.curve 为三个整数。③ Photoshop 调整层，adjustment 填含 kind 和其全部参数的对象，finish.curve=[]，finish.luminosity=false，color 通常 #FFFFFF。无论哪种，蒙版和 opacity 都生效。场景 lossless=true 时只能用①的柔光模式。',
    '暗房加深减淡可用两条独立保色曲线，上提迎光面、压低相邻背光面，顺着颧骨、鼻翼、布料折面收笔。通过低流量叠加和局部擦回控制过渡。平光照片先拉开受光与背光差，再看是否需要着色。已有自然反差时保留主次，避免提亮整张脸。',
    '局部亮度变化约为工具在当前明度的作用量×该处蒙版权重×图层不透明度×整体强度。涂抹一半、明度渐出再削弱一半、高光保护仅余三成、图层七成时，工具效果只剩约 5%。若变化太弱，先找是几何没覆盖、保护重叠还是底图已接近极值。白发紧邻受光脸颊时优先保护发丝和已有反光，别把脸颊也同时排除。若亮侧没有余量，用背光侧塑形。禁止靠大面积刷白抵消保护。',
    '调整层优先 normal，纯亮度变化可选 luminosity，纯色温可选 color。softlight 或 overlay 以中性灰为中心控制对比。只在物理上有强反射时用 linearDodge 或 colorDodge，避免截断。lighten、darken 仅按通道择亮或择暗，hardlight 容易改变饱和度。不要把高强度混合模式当曝光。',
    '多层从底到顶相互作用。用不同 role 的取样点检查受光侧、原高光、背光面和保护区。必要时把染色和明暗拆开。眼白、牙齿、深色发根、皮肤毛孔、衣料纹理不要被覆盖。以下各行先列 kind 名称和字段范围，再给选用条件。',
    ...options
  ].join('\n');
}
module.exports={uses,guide};