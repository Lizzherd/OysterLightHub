(function(root,factory){
  if(typeof module==='object')module.exports=factory(require('./light'));
  else root.OysterOptics=factory(root.OysterLight);
})(globalThis,function(M) {
  'use strict';
  const {profiles,products,shapes}=M.equipment;
  const {rad,round}=M;
  const {effects}=M.catalogue;
  const masks={
    none:'无遮挡图案',
    leaves:'树叶投影，大小不一的斑驳光斑，边缘随投射距离柔化',
    water:'海底水波，在受光表面形成交错的波纹焦散',
    window1:'百叶窗投影，等距明暗条纹随表面透视变化',
    window2:'格栅窗投影，窗框投下纵横交错的阴影',
    church:'教堂窗户投影，拱形花窗透过带有玻璃色彩的光'
  };
  const skyNotes={
    dawn_6:'微冷晨曦，低对比',morning_8:'清透的晨间漫射光',morning_10:'中性偏冷的自然日光',
    noon_12:'明快的天顶光',afternoon_15:'略暖的下午日光',golden_hour:'暖琥珀色的落日反射',
    blue_hour:'蓝紫色暮光',night_21:'微弱的深蓝夜空补光'
  };
  function environment(s) {
    const lines=[];
    if(s.skylight.enabled) {
      const key=s.skylight.preset, sky=effects.skylight[key];
      lines.push(`环境光 · ${sky.label}，${skyNotes[key]}，天空 ${sky.skyColor}，地面反射 ${sky.groundColor}，补光 ${sky.fillColor}`);
    }
    const {fog:f,cloud:c,weather:w,dispersion:d}=s;
    if(f.enabled)lines.push(`场景雾效 · ${effects.fog[f.preset].label}，雾色 ${f.color}，密度 ${f.density}%，范围 ${f.range}%，高度 ${f.height}%`);
    if(c.enabled)lines.push(`场景云层 · ${effects.cloud[c.preset].label}，云色 ${c.color}，云量 ${c.amount}%，范围 ${c.range}%，高度 ${c.height}%`);
    if(w.enabled)lines.push(`场景雨雪沙 · ${effects.weather[w.preset].label}，颜色 ${w.color}，粒量 ${w.amount}%，风感 ${w.wind}%，景深 ${w.depth}%`);
    if(d.enabled)lines.push(`光的色散 · ${effects.dispersion[d.preset].label}，强度 ${d.amount}%，扩散 ${d.spread}%，偏移角 ${M.turn(d.angle)}°`);
    if(s.renderMode!=='无')lines.push('渲染风格 · '+s.renderMode);
    return lines;
  }
  function appearance(s) {
    const lines=[];
    if(s.cinematic)lines.push(M.cinema.prompt(s.cinematicStyle));
    if(s.lossless) {
      lines.push('仅输出与原图配准、适于柔光混合的无纹理光照层。'+
        (s.darken?'以暗灰为底，保留受光区与压暗区的明暗变化。':'以中性灰为底，只给受光区补光。')+
        '不要复制人物、物体纹理、轮廓线或文字。');
    } else if(s.darken) lines.push('先压低原画面亮度，再以指定光源塑造主体，避免阴影死黑。');
    return lines;
  }

  const focusName={spot:'聚焦',balanced:'中间',flood:'散焦'};
  const focusScale={spot:0.22,balanced:0.55,flood:0.9};
  const diffusionNames={open:'无前布',front:'单层扩散',double:'双层扩散'};
  const mainNames={reflector:'Standard Reflector',focus:'Deep Parabolic',beauty:'Beauty Dish'};
  // The threshold is an editing heuristic. Both continuous angles and penumbrae are retained.
  const classify=a=>a>=12?'软光':'硬光';
  const extent=(sizeCm,d)=>2*Math.atan(sizeCm/(200*d))*180/Math.PI;
  const penumbra=angle=>round(200*Math.tan(rad(angle/2)),3);
  function dimensions(p,l=p) {
    const shape=shapes[p?.shape];
    if(!shape||!l.sizeCm)return null;
    const side=shape.measurement==='side', pair=shape.measurement==='pair';
    const width=l.sizeCm, height=pair?l.heightCm:width;
    return {widthCm:width,heightCm:height,...(!side&&!pair?{diameterCm:width}:{}),
      label:(pair||side?width+' × '+height:'Ø '+width)+' cm'};
  }
  function quality(l,d) {
    const profile=profiles[l.lightType],p=products[l.model];
    if(l.lightType==='soft_daylight')return {
      classification:'软光',summary:'软光',reason:'大面积天空产生漫射。按可见天空或窗洞大小调整，狭缝进入的光在窄轴上可能较硬。',
      apparentAngleDeg:null,penumbraAt10cmMm:null,method:'diffuse-sky'
    };
    let angle=profile.angularDeg, basis='', w=null,h=null;
    if(angle)basis='远场天体按约 '+angle+'° 视直径处理，面板距离仅定位方向。';
    else {
      w=l.sizeCm??p?.sizeCm??profile.estimateSize;
      h=l.heightCm??w;
      let fraction=(l.fillPercent??100)/100;
      if(l.focus) {
        const base=focusScale[l.focus];
        const factor=l.diffusion==='double'?1:l.diffusion==='front'?(1+base)/2:base;
        fraction*=factor;
        basis=`调焦深抛处于${focusName[l.focus]}档，按口径的 ${round(factor*100)}% 近似当前调焦与扩散效果。`;
      } else if(p?.lengthCm) {
        w=p.lengthCm; h=p.widthCm;
        basis='以灯管外形近似发光面，宽轴沿管长。';
      } else if(['candlelight','firelight'].includes(l.lightType)) {
        basis='按模拟火面宽度估算，实际灯头和附件可能改变阴影。';
      } else if(p?.estimateSize && p.estimateSize===w) {
        basis='厂商未列有效口径。默认直径是布光假设，请按实物调整。';
      } else if(profile.estimateSize&&!p?.sizeCm)basis='按假设的有效发光宽度估算，缺少实测数据。';
      else if(l.diffusion==='open'&&['deep','square','rect','strip','shallow','octa'].includes(p?.shape)) {
        fraction*=0.5;
        basis='移除前布后中心可能更亮，默认按各边一半估计亮面，需按实际反射校准。';
      } else if(p?.sizeBasis==='outer')basis='以柔光片外形估计上限。扩散不足或没有照满时应减小发光比例。';
      else basis='假定出光面正对主体，按实际受照范围估算。';
      if(l.fillPercent!==undefined&&l.fillPercent!==100)basis+='两轴另按设定的 '+l.fillPercent+'% 线性比例缩放。';
      w*=fraction;h*=fraction;
      angle=extent(Math.min(w,h),d);
    }
    const a=angle,kind=classify(a),axis=angle=>({angleDeg:round(angle,3),classification:classify(angle),penumbraAt10cmMm:penumbra(angle)});
    const two=w!==null&&w!==h, widthAxis=axis(w===null?a:extent(w,d)), heightAxis=axis(h===null?a:extent(h,d));
    const long=two?Math.max(widthAxis.angleDeg,heightAxis.angleDeg):null;
    const mixed=two&&widthAxis.classification!==heightAxis.classification;
    const transition=a<6?'清晰':a<12?'偏硬':a<24?'偏软':'宽柔';
    const summary=mixed?'宽轴'+widthAxis.classification+' · 高轴'+heightAxis.classification:kind;
    if(w!==null) {
      basis+=`光距约 ${round(d,3)} m。`;
      if(two)basis+=`有效发光面约 ${round(w)} × ${round(h)} cm，宽轴视角 ${widthAxis.angleDeg}°（${widthAxis.classification}），高轴视角 ${heightAxis.angleDeg}°（${heightAxis.classification}）。遮挡物离承影面 10 cm 时，两轴半影约 ${widthAxis.penumbraAt10cmMm} 和 ${heightAxis.penumbraAt10cmMm} mm。`;
      else basis+=`有效宽度约 ${round(w)} cm，视角 ${round(a)}°。遮挡物离承影面 10 cm 时，半影宽约 ${penumbra(a)} mm。`;
    }
    return {
      classification:kind,summary,transition,anisotropic:two,
      method:profile.angularDeg?'distant-disc':'estimated-apparent-size',apparentAngleDeg:round(a,3),
      effectiveWidthCm:w!==null?round(w,3):null,effectiveHeightCm:h!==null?round(h,3):null,
      longAxisAngleDeg:long,longAxisClassification:long===null?null:classify(long),
      widthAxis,heightAxis,rotationDeg:l.rotationDeg??0,penumbraAt10cmMm:penumbra(a),reason:basis
    };
  }
  function customSize(l,p) {
    return !!(l.sizeCm&&(l.sizeCm!==(p?.sizeCm??p?.estimateSize)||l.heightCm!==p?.heightCm));
  }
  function coverage(l,d) {
    const profile=profiles[l.lightType],p=products[l.model],shape=shapes[p?.shape];
    let angle=l.beamAngle??p?.angleDeg??null;
    let basis=angle?(p.angleRange?'within-manufacturer-range':'manufacturer-nominal'):'qualitative';
    if(customSize(l,p)&&angle)basis='custom-reference-estimate';
    if(!angle||l.grid) {
      const spreads={square:100,rect:100,strip:100,panel:110,shallow:105,octa:100,round:105,deep:75,bounce:110,shoot:135,beauty:65};
      if(l.focus)angle={spot:25,balanced:55,flood:85}[l.focus];
      else angle=angle??spreads[p?.shape]??profile.estimateBeam??null;
      if(l.grid)angle=Math.min(50,(angle??80)*0.7);
      if(angle)basis='layout-estimate';
    }
    const planeWidth=p?.shape!=='lantern'&&angle&&angle<180?round(2*d*Math.tan(rad(angle/2)),3):null;
    const inferred=basis.endsWith('estimate');
    let note;
    if(p?.shape==='lantern'){
      note=(angle?(inferred?'参考约 ':'标称 ')+angle+'°，':'')+'按球面向周围扩散，不将环绕光换算成正前方的圆斑。';
    } else if(planeWidth!==null){
      const source=inferred?'构图估计':p?.angleRange?'当前设定':'厂商标称';
      note=`${source}全角 ${round(angle,2)}°。在距离 ${round(d,3)} m、垂直于光轴的平面上，光锥宽约 ${planeWidth} m。${inferred?'角度未作厂商标定。':''}`;
      if(shape&&!['focus','reflector'].includes(p.shape))note+='面光源的边缘会继续扩散，实际覆盖不受此圆斑硬性限制。';
    } else note=profile.group==='自然光'?'按远场照明处理，没有固定的近场圆斑。':'未给定固定光束角，按遮挡与距离控制受光范围。';
    return {beamAngleDeg:angle===null?null:round(angle,2),angleBasis:basis,normalPlaneWidthM:planeWidth,
      description:(shape||profile).coverage+note};
  }
  function analyze(l,s) {
    const profile=profiles[l.lightType],p=products[l.model],d=l.distance*s.metersPerUnit;
    const distant=profile.group==='自然光', shape=shapes[p?.shape],meta=shape||profile;
    const q=quality(l,d),c=coverage(l,d),geo=M.geometry(l);
    const custom=customSize(l,p),actual=dimensions(p,l),nominal=dimensions(p);
    const warning=[];
    if(p?.cct&&l.colorMode==='temperature'&&(l.colorTemperature<p.cct[0]||l.colorTemperature>p.cct[1]))warning.push('设定色温超出该设备 CCT 范围，仅作为目标色处理。');
    if(l.intensity===0)warning.push('亮度为零，跳过此灯的受光、反射、投影与散射。');
    if(l.intensity>100)warning.push('亮度为面板相对值，超过 100% 表示创作增益。');
    if(l.lightType==='godray'&&!s.fog.enabled)warning.push('场景未设雾效。仅在原图已有悬浮介质时表现可见光束。');
    if(l.texture!=='none'&&(q.classification==='软光'||q.longAxisClassification==='软光'))warning.push('大面积光源会柔化遮片投影，保留图案时需控制遮片与承影面间距。');
    if(p?.shape==='lantern'&&l.sizeCm>=200*d)warning.push('灯笼罩半径达到主体距离，需核对物理位置。');
    if(l.heightCm&&p?.shape==='strip'&&Math.max(l.sizeCm,l.heightCm)/Math.min(l.sizeCm,l.heightCm)<2)warning.push('实际宽高比接近方形，减弱长条轮廓特征。');
    const setup=[];
    if(actual)setup.push((custom?'自定义':nominal?'使用':'假设')+'尺寸 '+actual.label+'。');
    if(l.rotationDeg!==undefined)setup.push('从主体看向灯面，绕光轴顺时针旋转 '+l.rotationDeg+'°。'+(q.anisotropic?(l.rotationDeg%90===0?(l.rotationDeg%180===0?'宽轴水平，高轴竖直。':'宽轴竖直，高轴水平。'):'按旋转后的两轴放置高光和投影。'):''));
    if(l.diffusion)setup.push(diffusionNames[l.diffusion]+({open:'，直射或镜面反射的热点更明显。',front:'，扩散面缓和中心亮斑。',double:'，内外两层使前布受光更均匀，中心热点减弱，亮度损失以实际曝光为准。'}[l.diffusion]));
    if(l.grid!==undefined)setup.push(l.grid?'加格栅压制侧向溢光，保留发光面的柔度。':'未加格栅，注意边缘溢光。');
    if(p?.finish==='金面')setup.push('金色内壁偏暖，已指定色值时避免二次染黄。');
    else if(p?.finish==='银面')setup.push('银色内壁使局部反射更集中。');
    else if(p?.finish==='白面')setup.push('白色内壁使反射更均匀。');
    const setupDescription=setup.join('');
    const characteristic=meta.lightingEffectDescription;
    const request=l.relight;
    const aim=request?.target;
    const creation=request&&l.intensity>0?'主动造光。即使照片中没有这盏灯，也要按灯位重塑'+
      (request.subject?'「'+request.subject+'」':'可见受光面')+'的明暗与色温。'+
      (aim?'原片受光点 ('+aim.x+', '+aim.y+')，左上为 (0,0)，右下为 (1000,1000)。来光方向另由三维灯位决定。':''):'';
    const description=[
      creation,
      p?(custom?`自定义${meta.name}，外观参考 ${p.manufacturer} ${p.modelName}，以自定义尺寸计算。`:`${p.manufacturer} ${p.modelName}。${p.specification}`):'',
      setupDescription,characteristic,
      `从${geo.directionZh}入射，颜色 ${l.lightColor}${l.colorMode==='temperature'?`（${l.colorTemperature} K）`:''}，相对亮度 ${l.intensity}%。${q.summary||q.classification}。${q.reason}`,
      c.description,meta.shadows,meta.reflection,l.texture!=='none'?masks[l.texture]+'。':'',...warning
    ].filter(Boolean).join('');
    const equip=p?{
      manufacturer:p.manufacturer,referenceModel:p.id,modelName:p.modelName,modifierShape:p.shape??null,
      shapeName:shape?.name??null,customSize:custom,nominalDimensions:nominal,activeDimensions:actual,
      sizeBasis:custom?'user':p.sizeBasis??(actual&&!nominal?'layout-estimate':actual?'reference':null),
      specification:p.specification,productImage:p.image,imageCaption:p.imageCaption,sourceUrls:p.sourceUrls
    }:null;
    return {
      group:profile.group,typeName:mainNames[p?.shape]??(shape?shape.name:profile.name),
      lightingEffectDescription:description,equipment:equip,setupDescription,characteristic,
      textureDescription:masks[l.texture],
      geometry:geo,active:l.intensity>0,subjectDistanceM:distant?null:round(d,4),
      lightQuality:q,coverage:c,shadowGuidance:meta.shadows,reflectionGuidance:meta.reflection,
      // Direction in the photo frame, before considering surface orientation and occlusion.
      paintIntent:{
        ...(request?{relight:request}:{}),
        towardLight:{right:round(-geo.toTarget.x,6)||0,down:round(geo.toTarget.y,6)||0,towardCamera:round(-geo.toTarget.z,6)||0},
        angularSizeDeg:[q.widthAxis?.angleDeg??q.apparentAngleDeg,q.heightAxis?.angleDeg??q.apparentAngleDeg],
        rotationDeg:q.rotationDeg??0,beamWidthAtSubjectM:c.normalPlaneWidthM??null,
        diffusion:l.diffusion??null,grid:l.grid??null,texture:l.texture,
        edgeCue:q.transition??q.summary,active:l.intensity>0
      },
      warnings:warning,referenceUrls:profile.sources
    };
  }
  function exportScene(s) {
    s=M.scene(s);
    return {format:'OysterLightLab/3DLight/1',...s,lights:s.lights.map(l=>({...l,...analyze(l,s)})),
      ...(s.cinematic?{cinematicReference:M.cinema.reference(s.cinematicStyle)}:{}),
      agentGuidance:{
        target:{x:0,y:2,z:0},
        sourceImage:'场景只定义布光意图。须另读原始照片和用户要求，识别主体、可见表面、遮挡和原有光影。禁止把预览中的模型、底座、银河背景或辅助线带入原图。',
        environment:environment(s),outputRequirements:appearance(s),
        skylight:s.skylight.enabled?{...effects.skylight[s.skylight.preset]}:null,
        lightOrder:'仅使用 active 为 true 的灯。selected 只代表面板选择。按灯位重塑受光，不要求照片已有同向光源。可合并或拆分光层。主动造光须保留相应灯号并核对实际贡献，不能因原片缺少光源而省略。',
        relight:'relight.mode 为 create 时主动造光。subject 描述受光对象，target 是可选的原片受光点，左上 (0,0)，右下 (1000,1000)。它不表示发光体位置或蒙版边界。遵循灯位、光色、照射范围和软硬，重算遮挡、投影、反射与衰减。不要凭空画灯具。',
        paintIntent:'towardLight 是朝向灯的相机坐标单位向量，画面向右、向下、朝相机为正。两轴视角和格栅提示光质与范围。须根据局部法线、介质、材质和遮挡判断受光，不直接换算笔宽、流量或图层数量。',
        coordinateFrame:'主体中心 (0,2,0)，+X 向画面右，+Y 向上，+Z 向相机。水平角从 +Z 向 +X 增加，垂直角从 +Y 起算。位置单位为场景单位。',
        scale:'metersPerUnit 是用户可校准的比例，默认每单位 0.30 m。自然光距离不参与物理衰减。亮度为相对创作值。',
        lightQuality:'以有效光源视角 12° 为软硬分界的绘光经验规则。主分类取较窄一轴。两轴不同时优先按 widthAxis 和 heightAxis 各自的视角与半影处理。rotationDeg 表示从主体看向灯面时顺时针角度，0° 时高轴向上。半影宽度是假设遮挡物与平行承影面相距 10 cm 的几何近似，须按真实间距调整。',
        modifiers:'配件、扩散与照满比例采用当前设定。activeDimensions 是实际设定的正面尺寸，nominalDimensions 和 specification 是参考产品信息。fillPercent 是每一轴的发光比例。自定义尺寸和组合不表示有同款成品。',
        coverage:'beamAngleDeg 是光束全角。layout-estimate 和 custom-reference-estimate 是布光假设。锥宽不等于阴影软硬，也不是实测照度边界。',
        masking:'依次检查每盏有效灯与表面之间的遮挡。用表面朝向决定明暗，沿 toTarget 方向投影。接触处最实，悬空处按距离过渡。按原图材质与观察方向安排高光，再合并各灯，避免叠加后剪裁。',
        preview:'geometry.penumbra 表示三维预览光束羽化，distanceFactor 是面板距离系数。二者不代表实物阴影宽度或能量衰减。'
      }};
  }
  function importScene(data) {
    if(!data || data.format===undefined)return M.scene(data);
    if(data.format!=='OysterLightLab/3DLight/1'||!Array.isArray(data.lights))throw Error('不支持的场景格式');
    const {format,agentGuidance,cinematicReference,lights,...rest}=data;
    // Regenerate derived text and measurements from the editable settings only.
    const keys=M.lightKeys;
    const source=lights.map(l=>Object.fromEntries(Object.entries(l).filter(([k])=>keys.includes(k))));
    return M.scene({...rest,lights:source});
  }
  return {analyze,environment,appearance,dimensions,diffusionNames,quality,coverage,exportScene,importScene,focusName};
});
