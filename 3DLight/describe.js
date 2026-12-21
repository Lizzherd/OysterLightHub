(function(root, factory) {
  if (typeof module==='object') module.exports=factory(require('./light'),require('./optics'));
  else root.OysterDescribe=factory(root.OysterLight,root.OysterOptics);
})(globalThis, function(M,O){
  'use strict';
  const {types}=M.catalogue;
  const {environment,appearance}=O;
  function lightText(l,index,full,s) {
    const type=types[l.lightType], geo=M.geometry(l), {x,y,z}=geo.position;
    const label = type.label.slice(type.label.indexOf(' ')+1);
    const parts=[
      `${l.name} · ${label}`,
      `水平角 ${M.round(M.turn(l.horizontalAngle),2)}°，垂直角 ${M.round(l.verticalAngle,2)}°，面板距离 ${l.distance.toFixed(2)}`
    ];
    if(!l.intensity)return (full?`[${index+1}] `:'')+parts[0]+'，亮度为零，跳过此灯。';
    const analysis=O.analyze(l,s);
    parts.push(analysis.lightingEffectDescription);
    if(full) {
      parts.push(`坐标 (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)})`);
      const shadow = Math.hypot(x,z)<0.01 ? '投影位于遮挡物正下方' :
        '水平面上的投影朝向'+M.catalogue.directions[M.direction({horizontalAngle:l.horizontalAngle+(l.verticalAngle>180?0:180),verticalAngle:90})];
      parts.push(y<=2?'从侧面或下方入射，按实际受光面与遮挡关系计算投影。':shadow+'，接触处最实，远端按光源大小柔化。');
    }
    return (full?`[${index+1}] `:'')+parts.join(full?'\n':'，');
  }
  function describe(input) {
    const s=M.scene(input), env=environment(s), style=appearance(s), active=s.lights[s.selected];
    const prompt=[
      '按以下布光调整照片。以主体为中心，前方朝镜头，右方指画面右侧。水平角从正前向右旋转，垂直角从正上方起算。灯光均指向 (0, 2, 0)。',
      env.join('\n'),
      ...s.lights.map((l,i)=>lightText(l,i,true,s)),
      !s.lights.length?'不添加独立光源。':'',
      '保持原构图、物体结构和空间关系。依据表面朝向、材质与距离分配光量，遮挡面不透光，多灯的投影与补光分别计算。',
      ...style
    ].filter(Boolean).join('\n\n');
    const chat=[
      active?lightText(active,s.selected,false,s):'不添加独立光源',...env,...style
    ].join('\n');
    return {prompt,chat,geometry:s.lights.map(M.geometry),target:{x:0,y:2,z:0}};
  }
  return {describe,environment};
});
