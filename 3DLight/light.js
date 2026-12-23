// Shared deterministic scene model. No WebGL, DOM or network dependency.
(function (root, factory) {
  if (typeof module === 'object') module.exports = factory(require('./catalogue'), require('./lighting.json'),require('./cinema'));
  else root.OysterLight = factory(root.OysterCatalogue,root.OysterEquipment,root.OysterCinema);
})(globalThis, function (catalogue, equipment, cinema) {
  'use strict';
  const {types, textures, quick, directions, modes, effects, presets} = catalogue;
  const maxLights = 8;
  const limits = {
    horizontalAngle: [0, 360], verticalAngle: [0, 360], distance: [3, 12],
    intensity: [0, 150], colorTemperature: [2000, 11000]
  };
  const defaults = {skylight:'noon_12', fog:'mist', cloud:'soft', weather:'drizzle', dispersion:'prism'};
  const effectKeys = Object.keys(defaults);
  const own = (obj, k) => Object.prototype.hasOwnProperty.call(obj,k);
  const clamp = (v,a,b) => Math.max(a, Math.min(b,v));
  const turn = a => ((a % 360) + 360) % 360;
  const rad = a => a * Math.PI / 180;
  const round = (n,d=2) => Number(n.toFixed(d)) || 0;
  const clone = obj => JSON.parse(JSON.stringify(obj));

  function check(ok, message) {
    if (!ok) throw new TypeError(message);
  }
  function object(o, label) {
    check(o !== null && typeof o === 'object' && !Array.isArray(o), label + ' 需要对象');
    return o;
  }
  function fields(o, keys, label) {
    object(o, label);
    for (const k of Object.keys(o)) check(keys.includes(k), `${label} 不支持字段 ${k}`);
  }
  function choice(key, dict, label) {
    check(typeof key === 'string' && own(dict,key), `${label} 选项无效`);
    return key;
  }
  function num(x, key, range=limits[key]) {
    check(Number.isFinite(x), key + ' 需要有限数值');
    return clamp(x, ...range);
  }
  function flag(x,k) {
    check(typeof x === 'boolean',k+' 需要布尔值');
    return x;
  }
  function hex(v) {
    check(typeof v === 'string' && /^#?[\da-f]{6}$/i.test(v), '颜色需要六位 RGB 色值，如 #FFF9EF');
    return '#' + v.slice(-6).toUpperCase();
  }
  function temperatureToHex(k) {
    const t = num(k,'colorTemperature')/100;
    const r = t<=66 ? 255 : 329.698727446 * (t-60)**-0.1332047592;
    const g = t<=66 ? 99.4708025861*Math.log(t)-161.1195681661 : 288.1221695283*(t-60)**-0.0755148492;
    const b = t>=66 ? 255 : 138.5177312231 * Math.log(t-10) - 305.0447927307;
    return '#' + [r,g,b].map(v=>clamp(Math.round(v),0,255).toString(16).padStart(2,'0')).join('').toUpperCase();
  }
  const rgb = c => hex(c).slice(1).match(/../g).map(s=>parseInt(s,16));
  const reference = Array.from({length:91}, (_,i) => rgb(temperatureToHex(2000+100*i)));
  function nearestTemperature(color) {
    const c = rgb(color);
    let best = Infinity, index = 0;
    reference.forEach((v,i)=>{
      const error = v.reduce((n,x,j)=>n+(x-c[j])**2,0);
      if(error < best) { best=error; index=i; }
    });
    return 2000+index*100;
  }

  // Angles start at +Z (azimuth) and +Y (polar). The target is above the floor.
  function position({horizontalAngle:h, verticalAngle:v, distance:r}) {
    const plane = r * Math.sin(rad(v));
    return {x:plane*Math.sin(rad(h)), y:2+r*Math.cos(rad(v)), z:plane*Math.cos(rad(h))};
  }
  // The eight sectors and the elevation thresholds are our interpretation
  // of the panel's direction vocabulary. Coordinates remain continuous.
  function direction({horizontalAngle:h,verticalAngle:v}) {
    const polar = v>180 ? 360-v : v;
    const yaw = turn(h+(v>180 ? 180 : 0));
    const sides = ['front','front-right','right','back-right','back','back-left','left','front-left'];
    if (polar<15 || polar>165) {
      const prefix = polar<15 ? 'top-down-' : 'bottom-up-';
      return prefix + sides[2*(Math.round(yaw/90)%4)];
    }
    const suffix = polar<75 ? '-upper' : polar>105 ? '-lower' : '';
    return sides[Math.round(yaw/45)%8] + suffix;
  }
  function geometry(l) {
    const p = position(l), key = direction(l);
    return {
      position: {x:round(p.x,6), y:round(p.y,6), z:round(p.z,6)},
      direction:key, directionZh:directions[key],
      toTarget:{x:round(-p.x/l.distance,6),y:round((2-p.y)/l.distance,6),z:round(-p.z/l.distance,6)},
      penumbra:types[l.lightType].penumbra, distanceFactor:round(1-l.distance/24,6)
    };
  }
  const modifiers=['model','sizeCm','heightCm','beamAngle','focus','rotationDeg','grid','diffusion','fillPercent'];
  const lightKeys=['name','relight','lightType','lightColor','texture','colorMode',...modifiers,...Object.keys(limits)];
  // sizeCm is the side, diameter or width. heightCm exists only for two-axis panels.
  const sizeLimits=[0.1,10000];
  function validDimension(value) {
    check(Number.isFinite(value)&&value>=sizeLimits[0]&&value<=sizeLimits[1],'尺寸范围为 0.1 至 10000 cm');
    return round(value,2);
  }
  function features(p) {
    const s=equipment.shapes[p?.shape],panel=s?.measurement==='pair';
    return {
      sizing:s?.measurement, pair:panel, rotate:panel||s?.measurement==='side'||!!p?.lengthCm,
      focus:p?.shape==='focus',
      grid:['square','rect','octa','strip','deep','shallow','beauty','focus','reflector'].includes(p?.shape),
      diffusion:['square','rect','octa','strip','deep','shallow','beauty','focus','bounce'].includes(p?.shape),
      surface:!!s
    };
  }
  // The photo aim is a receiver in image coordinates. It must never change
  // the orbit, scene scale or the projection of a light in the 3D preview.
  function relight(value) {
    fields(value,['mode','subject','target'],'造光');
    check(['auto','create'].includes(value.mode),'造光模式需要 auto 或 create');
    if(value.mode==='auto'){
      check(Object.keys(value).length===1,'自动模式无需指定造光目标');
      return null;
    }
    const result={mode:'create'};
    if(own(value,'subject')){
      check(typeof value.subject==='string'&&/^[^\x00-\x1f\x7f]{1,80}$/u.test(value.subject)&&value.subject.trim(),'受光对象应为 1 到 80 个字符');
      result.subject=value.subject.trim();
    }
    if(own(value,'target')){
      fields(value.target,['x','y'],'受光点');
      const {x,y}=value.target;
      check([x,y].every(n=>Number.isFinite(n)&&n>=0&&n<=1000),'受光点的 X、Y 需要在 0 到 1000 之间');
      result.target={x,y};
    }
    return result;
  }
  function light(input={}, previous=null, number=1) {
    fields(input, [...lightKeys,'widthCm'],'光源');
    const lightType = choice(input.lightType ?? previous?.lightType ?? 'daylight', types, '光源类型');
    const t = types[lightType];
    const changesType = !previous || previous.lightType!==lightType;
    let base = {
      name:'光源'+number, horizontalAngle:45, verticalAngle:45, distance:7, texture:'none',
      colorMode:'color', colorTemperature:5600, ...previous
    };
    if (changesType) Object.assign(base,{lightColor:t.color,intensity:t.intensity});
    const l = {...base,...input, lightType};
    if(own(l,'relight')){
      const intent=relight(l.relight);
      if(intent)l.relight=intent;
      else delete l.relight;
    }
    const profile=equipment.profiles[lightType];
    const model = own(input,'model') ? input.model : (changesType ? profile.models[0] : previous.model);
    for(const k of [...modifiers,'widthCm']) delete l[k];
    const productChanged=changesType || previous?.model!==model;
    const value=(key,fallback)=>own(input,key)?input[key]:productChanged?fallback:previous[key]??fallback;
    if(profile.models.length) {
      check(profile.models.includes(model),'型号和光源类型不匹配');
      l.model=model;
      const product=equipment.products[model],f=features(product);
      if(f.sizing) {
        const width=own(input,'widthCm')?input.widthCm:value('sizeCm',product.sizeCm??product.estimateSize);
        check(!own(input,'widthCm')||f.pair,'widthCm 适用于双轴尺寸，直径或边长请使用 sizeCm');
        check(!own(input,'widthCm')||!own(input,'sizeCm')||input.sizeCm===width,'请指定一致的 widthCm 与 sizeCm');
        l.sizeCm=validDimension(width);
        if(f.pair)l.heightCm=validDimension(value('heightCm',product.heightCm));
      }
      if(f.rotate) {
        const rot=value('rotationDeg',0);
        check(Number.isFinite(rot),'旋转角需要有限数值');
        l.rotationDeg=round(turn(round(rot,2)),2);
      }
      if(f.surface) {
        const fill=value('fillPercent',100);
        check(Number.isFinite(fill)&&fill>=1&&fill<=100,'发光面使用比例范围为 1 到 100%');
        l.fillPercent=round(fill,2);
      }
      if(f.grid)l.grid=flag(value('grid',product.grid??false),'grid');
      if(f.diffusion){
        l.diffusion=value('diffusion',product.defaultDiffusion??(['beauty','focus','bounce'].includes(product.shape)?'open':'front'));
        check(['open','front','double'].includes(l.diffusion),'扩散设置无效');
      }
      if(product.angleRange){
        const a=value('beamAngle',clamp(20,...product.angleRange));
        check(Number.isFinite(a) && a>=product.angleRange[0] && a<=product.angleRange[1],
          model+' 角度范围 '+product.angleRange.join('–')+'°');
        l.beamAngle=round(a,2);
      }
      if(f.focus){
        l.focus=value('focus','balanced');
        check(['spot','balanced','flood'].includes(l.focus),'调焦档位无效');
      }
    }
    check(!own(input,'widthCm')||own(l,'heightCm'),'该光源不支持 widthCm');
    for(const k of modifiers) {
      if(own(input,k) && !own(l,k)) throw new TypeError(lightType+' 不支持 '+k);
    }
    check(typeof l.name==='string' && /^[^\x00-\x1f]{1,48}$/u.test(l.name) && l.name.trim(), '光源名应为 1 到 48 个字符');
    choice(l.texture,textures,'纹理');
    check(['color','temperature'].includes(l.colorMode),'colorMode 需要 color 或 temperature');
    l.lightColor = hex(l.lightColor);
    if (!own(input,'colorMode')) {
      if (own(input,'lightColor')) l.colorMode='color';
      else if (own(input,'colorTemperature')) l.colorMode='temperature';
    }
    if (l.colorMode==='temperature' && !own(input,'colorTemperature') &&
        (changesType || previous?.colorMode!=='temperature')) l.colorTemperature=nearestTemperature(l.lightColor);
    for (const field of Object.keys(limits)) l[field]=num(l[field],field);
    l.colorTemperature = 50*Math.round(l.colorTemperature/50);
    if (l.colorMode==='temperature') l.lightColor=temperatureToHex(l.colorTemperature);
    l.intensity = Math.round(l.intensity);
    return l;
  }
  function effect(key,input={},previous) {
    object(input,key);
    const preset = choice(input.preset ?? previous?.preset ?? defaults[key],effects[key],key);
    const {label,kind, ...values} = effects[key][preset];
    const parameters = key==='skylight' ? {} : values;
    fields(input,['preset','enabled',...Object.keys(parameters)],key);
    const source = previous && !own(input,'preset') ? previous : parameters;
    const item = {enabled:flag(input.enabled ?? previous?.enabled ?? false,key),preset};
    for (const k of Object.keys(parameters)) {
      const value = own(input,k) ? input[k] : source[k];
      item[k] = k==='color' ? hex(value) : Math.round(num(value,k,[0,k==='angle'?360:100]));
    }
    return item;
  }
  function settings(input,prev={}) {
    const result={};
    for (const key of effectKeys) result[key]=effect(key,input[key],prev[key]);
    for (const key of ['darken','lossless']) {
      result[key]=flag(own(input,key) ? input[key] : (prev[key]??false), key);
    }
    // The named style is authoritative. A legacy switch alone never opts into a look.
    if(own(input,'cinematic'))flag(input.cinematic,'cinematic');
    const style=own(input,'cinematicStyle')?input.cinematicStyle:
      input.cinematic===false?cinema.none:prev.cinematicStyle??cinema.none;
    result.cinematicStyle=style;
    result.cinematic=!!cinema.find(style);
    result.renderMode = input.renderMode ?? prev.renderMode ?? '无';
    check(modes.includes(result.renderMode),'渲染模式无效');
    return result;
  }
  const sceneFields=['lights','selected','darken','cinematic','cinematicStyle','lossless','renderMode','metersPerUnit',...effectKeys];
  function scene(input={},prev) {
    fields(input,sceneFields,'场景');
    const source = own(input,'lights') ? input.lights : prev?.lights ?? [{}];
    check(Array.isArray(source) && source.length<=maxLights, 'lights 需要 0 到 8 盏灯的数组');
    const lights = source.map((l,i)=>light(l,null,i+1));
    const selected = own(input,'selected') ? input.selected :
      (lights.length ? (!own(input,'lights') && prev ? prev.selected : 0) : -1);
    check(Number.isInteger(selected) && (lights.length ? selected>=0 && selected<lights.length : selected===-1),'选中光源索引无效');
    const metersPerUnit=num(input.metersPerUnit??prev?.metersPerUnit??0.3,'metersPerUnit',[0.01,10]);
    return {lights, selected, metersPerUnit,...settings(input,prev)};
  }
  function fromPreset(id) {
    const preset = presets.find(c=>c.id===id || c.name===id);
    check(preset,'找不到灯光配置');
    return scene({lights:preset.lights,skylight:preset.skylight});
  }
  function indexFor(s,i) {
    const index = i ?? s.selected;
    check(Number.isInteger(index) && index>=0 && index<s.lights.length,'请先选择有效光源');
    return index;
  }
  function dispatch(current,cmd) {
    object(cmd,'指令');
    const s=clone(current);
    switch (cmd.op) {
      case 'reset': return scene();
      case 'replace': return scene(object(cmd.scene,'scene'));
      case 'patch': return scene(object(cmd.patch,'patch'),s);
      case 'preset': {
        const {darken,cinematic,cinematicStyle,lossless,renderMode,metersPerUnit}=s;
        return {...fromPreset(cmd.id),darken,cinematic,cinematicStyle,lossless,renderMode,metersPerUnit};
      }
      case 'select': s.selected=indexFor(s,cmd.index); break;
      case 'add': {
        const n=s.lights.length+1;
        check(n<=maxLights,'最多可同时使用 8 盏灯');
        const input = cmd.light===undefined ? {} : object(cmd.light,'light');
        let nameIndex=n;
        while (s.lights.some(l=>l.name==='光源'+nameIndex)) nameIndex++;
        s.lights.push(light({horizontalAngle:turn(45+36*n),...input},null,nameIndex));
        s.selected=n-1;
        break;
      }
      case 'remove': {
        const i=indexFor(s,cmd.index);
        s.lights.splice(i,1);
        s.selected=s.lights.length ? Math.max(0,s.selected-(i<=s.selected?1:0)) : -1;
        break;
      }
      case 'light':
      case 'quick': {
        const i=indexFor(s,cmd.index);
        const next = cmd.op==='light' ? object(cmd.patch,'patch') : quick[choice(cmd.key,quick,'快捷角度')];
        s.lights[i]=light(next,s.lights[i],i+1);
        break;
      }
      case 'effect': {
        const k=choice(cmd.key,effects,'场景效果');
        s[k]=effect(k,object(cmd.patch,'patch'),s[k]);
        break;
      }
      default: throw new TypeError('未知操作');
    }
    return s;
  }
  return {catalogue, equipment, cinema, maxLights, limits, features, lightKeys, sizeLimits, effectKeys, turn, clamp, rad, round, clone, scene, light,
    position, geometry, direction, fromPreset, temperatureToHex, nearestTemperature, dispatch};
});
