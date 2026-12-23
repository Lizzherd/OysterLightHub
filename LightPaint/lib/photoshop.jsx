// Fixed ExtendScript for the Photoshop MCP. All variable values come from JSON literals.
(function(job) {
  function quote(v) {
    return '"'+String(v).replace(/\\/g,'\\\\').replace(/"/g,'\\"').replace(/[\u0000-\u001f]/g,' ')+'"';
  }
  function json(v) {
    if(v===null||typeof v==='undefined')return 'null';
    if(typeof v==='string')return quote(v);
    if(typeof v!=='object')return String(v);
    var arr=v instanceof Array,res=[],k;
    if(arr){for(k=0;k<v.length;k++)res.push(json(v[k]));}
    else {for(k in v)if(v.hasOwnProperty(k))res.push(quote(k)+':'+json(v[k]));}
    return arr?'['+res.join(',')+']':'{'+res.join(',')+'}';
  }
  function fail(t){throw new Error(t);}
  function historyId() {
    var ref=new ActionReference();
    ref.putEnumerated(stringIDToTypeID('historyState'),stringIDToTypeID('ordinal'),stringIDToTypeID('targetEnum'));
    return executeActionGet(ref).getInteger(stringIDToTypeID('ID'));
  }
  function selected(d){
    try{var b=d.selection.bounds;return !!(b&&b.length===4);}catch(e){return false;}
  }
  function profile(d){
    try{
      var key=String(d.colorProfileName);
      if(key==='Adobe RGB (1998)')return 'a98';
      if(key==='sRGB IEC61966-2.1')return 'srgb';
    }catch(ignore){}
    return 'other';
  }
  function describe(d){
    return {id:d.id,name:d.name,width:Math.round(d.width.as('px')),height:Math.round(d.height.as('px')),
      depth:d.bitsPerChannel===BitsPerChannelType.EIGHT?8:16,profile:profile(d),
      rgb:d.mode===DocumentMode.RGB,selection:selected(d),history:historyId()};
  }
  function active(){
    if(!app.documents.length)fail('请先在 Photoshop 中打开照片，或使用示例图。');
    var d=app.activeDocument;
    if(d.mode!==DocumentMode.RGB||d.bitsPerChannel===BitsPerChannelType.THIRTYTWO)
      fail('目前支持 RGB 8 位和 16 位。请先在副本中转换图像模式。');
    return d;
  }
  function savePNG(d,file){
    var o=new PNGSaveOptions();o.interlaced=false;o.compression=2;
    d.saveAs(new File(file),o,true,Extension.LOWERCASE);
  }
  function solid(hex){var col=new SolidColor();col.rgb.hexValue=hex;return col;}
  function capture(d,info){
    var temp=null,alpha=null;
    try {
      temp=d.duplicate('OysterLight • Preview',true);
      if(info.selection){
        // Photoshop does not copy the selection when duplicating. Store it directly
        // into the temporary document so the original history stays untouched.
        alpha=temp.channels.add();
        app.activeDocument=d;
        d.selection.store(alpha);
        app.activeDocument=temp;
        temp.activeChannels=temp.componentChannels;
      }
      if(temp.bitsPerChannel!==BitsPerChannelType.EIGHT)temp.bitsPerChannel=BitsPerChannelType.EIGHT;
      try{temp.convertProfile('sRGB IEC61966-2.1',Intent.RELATIVECOLORIMETRIC,true,false);}catch(ignore){}
      var k=Math.min(1,job.edge/Math.max(info.width,info.height));
      if(k<1)temp.resizeImage(UnitValue(Math.max(1,Math.round(info.width*k)),'px'),
        UnitValue(Math.max(1,Math.round(info.height*k)),'px'),null,ResampleMethod.BICUBIC);
      savePNG(temp,job.preview);
      if(info.selection) {
        temp.activeChannels=temp.componentChannels;
        var selLayer=temp.artLayers.add();
        temp.selection.selectAll();temp.selection.fill(solid('000000'));
        temp.selection.load(alpha);temp.selection.fill(solid('FFFFFF'));
        temp.selection.deselect();alpha.remove();
        savePNG(temp,job.selectionFile);
      }
      return {ok:true,document:info,version:app.version};
    } finally {
      if(temp)temp.close(SaveOptions.DONOTSAVECHANGES);
      app.activeDocument=d;
    }
  }
  function groupMask(){
    var desc=new ActionDescriptor(),ref=new ActionReference();
    desc.putClass(charIDToTypeID('Nw  '),charIDToTypeID('Chnl'));
    ref.putEnumerated(charIDToTypeID('Chnl'),charIDToTypeID('Chnl'),charIDToTypeID('Msk '));
    desc.putReference(charIDToTypeID('At  '),ref);
    desc.putEnumerated(charIDToTypeID('Usng'),charIDToTypeID('UsrM'),charIDToTypeID('RvlS'));
    executeAction(charIDToTypeID('Mk  '),desc,DialogModes.NO);
  }
  function loadTransparency(){
    var d=new ActionDescriptor(),r=new ActionReference(),a=new ActionReference();
    r.putProperty(charIDToTypeID("Chnl"),charIDToTypeID("fsel"));d.putReference(charIDToTypeID("null"),r);
    a.putEnumerated(charIDToTypeID("Chnl"),charIDToTypeID("Chnl"),charIDToTypeID("Trsp"));d.putReference(charIDToTypeID("T   "),a);
    executeAction(charIDToTypeID("setd"),d,DialogModes.NO);
  }
  function colorFill(red,green,blue) {
    var make=new ActionDescriptor(),ref=new ActionReference(),layer=new ActionDescriptor(),type=new ActionDescriptor(),color=new ActionDescriptor();
    ref.putClass(stringIDToTypeID("contentLayer"));
    make.putReference(charIDToTypeID("null"),ref);
    color.putDouble(charIDToTypeID("Rd  "),red);
    color.putDouble(charIDToTypeID("Grn "),green);
    color.putDouble(charIDToTypeID("Bl  "),blue);
    type.putObject(charIDToTypeID("Clr "),charIDToTypeID("RGBC"),color);
    layer.putObject(charIDToTypeID("Type"),stringIDToTypeID("solidColorLayer"),type);
    make.putObject(charIDToTypeID("Usng"),stringIDToTypeID("contentLayer"),layer);
    executeAction(charIDToTypeID("Mk  "),make,DialogModes.NO);
    return app.activeDocument.activeLayer;
  }
  /*OYSTER_ADJUSTMENTS*/
  function curveLayer(points){
    var id=charIDToTypeID;
    var make=new ActionDescriptor(),ref=new ActionReference(),using=new ActionDescriptor();
    ref.putClass(id("AdjL"));
    make.putReference(id("null"),ref);
    var type=new ActionDescriptor(),items=new ActionList(),curve=new ActionDescriptor(),channel=new ActionReference();
    channel.putEnumerated(id("Chnl"),id("Chnl"),id("Cmps"));
    curve.putReference(id("Chnl"),channel);
    var list=new ActionList();
    for(var i=0;i<points.length;i++){
      var p=new ActionDescriptor();
      p.putDouble(id("Hrzn"),points[i][0]);p.putDouble(id("Vrtc"),points[i][1]);
      list.putObject(id("Pnt "),p);
    }
    curve.putList(id("Crv "),list);items.putObject(id("CrvA"),curve);
    type.putList(id("Adjs"),items);
    using.putObject(id("Type"),id("Crvs"),type);
    make.putObject(id("Usng"),id("AdjL"),using);
    executeAction(id("Mk  "),make,DialogModes.NO);
    var layer=app.activeDocument.activeLayer;
    if(layer.kind!==LayerKind.CURVES)fail('曲线图层创建失败。');
    return layer;
  }
  // Gray Blend If, Underlying Layer. Photoshop names the high split
  // endpoint 'desaturate' in this descriptor. Preserve This Layer.
  function underlying(range) {
    var s=stringIDToTypeID,command=new ActionDescriptor(),target=new ActionReference();
    var scope=new ActionDescriptor(),items=new ActionList(),row=new ActionDescriptor(),channel=new ActionReference();
    target.putEnumerated(s('layer'),s('ordinal'),s('targetEnum'));
    command.putReference(s('null'),target);
    channel.putEnumerated(s('channel'),s('channel'),s('gray'));
    row.putReference(s('channel'),channel);
    var keys=['srcBlackMin','srcBlackMax','srcWhiteMin','srcWhiteMax',
              'destBlackMin','destBlackMax','destWhiteMin','desaturate'];
    var vals=[0,0,255,255].concat(range);
    if(range.length!==4)fail('明度范围无效。');
    for(var k=0;k<keys.length;k++){
      var n=vals[k];
      if(typeof n!=='number'||!isFinite(n)||n<0||n>255||Math.floor(n)!==n||
         (k>4&&n<vals[k-1]))fail('明度范围无效。');
      row.putInteger(s(keys[k]),n);
    }
    items.putObject(s('blendRange'),row);
    scope.putList(s('blendRange'),items);
    command.putObject(s('to'),s('layer'),scope);
    executeAction(s('set'),command,DialogModes.NO);
  }
  function layerHasMask() {
    var r=new ActionReference();
    r.putEnumerated(charIDToTypeID('Lyr '),charIDToTypeID('Ordn'),charIDToTypeID('Trgt'));
    return executeActionGet(r).getBoolean(stringIDToTypeID('hasUserMask'));
  }
  function verify(info){
    var ref=job.document;
    if(info.id!==ref.id||info.history!==ref.history||info.width!==ref.width||info.height!==ref.height||
      info.depth!==ref.depth||info.selection!==ref.selection||(ref.profile&&info.profile!==ref.profile))fail('文档或选区已改变，请重新读取 Photoshop，确认画面后再写入。');
  }
  function apply(d,info,onCopy){
    if(!onCopy)verify(info);
    if(job.clip&&!info.selection)fail('没有可用的 Photoshop 选区。');
    var saved=d.activeHistoryState,group,ids=[],failure='',attempted=false;
    var blend={screen:BlendMode.SCREEN,multiply:BlendMode.MULTIPLY,softlight:BlendMode.SOFTLIGHT,
      normal:BlendMode.NORMAL,linearDodge:BlendMode.LINEARDODGE,overlay:BlendMode.OVERLAY,
      darken:BlendMode.DARKEN,lighten:BlendMode.LIGHTEN,colorDodge:BlendMode.COLORDODGE,
      hardlight:BlendMode.HARDLIGHT,color:BlendMode.COLORBLEND,luminosity:BlendMode.LUMINOSITY};
    function paint(){
      var sel=null,t=null,transport=null;
      try{
        attempted=true;
        if(info.selection){
          sel=d.channels.add();sel.name='Oyster • Temporary selection';
          d.selection.store(sel);d.selection.deselect();
        }
        d.activeChannels=d.componentChannels;
        d.activeLayer=d.layers[0];
        group=d.layerSets.add();group.name=job.groupName;
        group.blendMode=BlendMode.PASSTHROUGH;
        if(job.clip){d.selection.load(sel);groupMask();d.activeChannels=d.componentChannels;d.selection.deselect();}
        for(var i=0;i<job.layers.length;i++){
          var spec=job.layers[i];
          t=app.open(new File(spec.file));
          if(t.width.as('px')!==info.width||t.height.as('px')!==info.height){
            if(spec.nativeSize)fail('原尺寸蒙版尺寸不匹配，未执行缩放。');
            t.resizeImage(UnitValue(info.width,'px'),UnitValue(info.height,'px'),null,ResampleMethod.BICUBIC);
          }
          if(t.bitsPerChannel!==d.bitsPerChannel)t.bitsPerChannel=d.bitsPerChannel;
          if(t.activeLayer.isBackgroundLayer)t.activeLayer.isBackgroundLayer=false;
          transport=t.activeLayer.duplicate(d,ElementPlacement.PLACEATBEGINNING);
          t.close(SaveOptions.DONOTSAVECHANGES);t=null;app.activeDocument=d;
          d.activeLayer=transport;
          loadTransparency();
          var c=spec.color,layer;
          if(spec.adjustment)layer=adjustmentLayer(spec.adjustment,c);
          else if(spec.curve)layer=curveLayer(spec.curve);
          else layer=colorFill(parseInt(c.substr(1,2),16),parseInt(c.substr(3,2),16),parseInt(c.substr(5,2),16));
          if(!layerHasMask())fail('未创建有效蒙版，已停止写入。');
          transport.remove();transport=null;
          layer.move(group,ElementPlacement.INSIDE);
          layer.name=spec.name;
          if(spec.curve)layer.blendMode=spec.luminosity?BlendMode.LUMINOSITY:BlendMode.NORMAL;
          else layer.blendMode=blend[spec.blend];
          layer.opacity=spec.opacity;
          if(spec.blendIf)underlying(spec.blendIf);
          var method=spec.curve?'curves':'solid';
          if(spec.adjustment)method=spec.adjustment.kind;
          ids.push({id:layer.id,name:layer.name,opacity:layer.opacity,mask:true,
            adjustment:method,nativeSize:!!spec.nativeSize});
          d.selection.deselect();
        }
        group.opacity=job.gain;
        d.activeLayer=group;
        if(sel){d.selection.load(sel);sel.remove();}
        if(group.layers.length!==job.layers.length)fail('图层数量校验失败。');
      }catch(err){
        failure=String(err.message||err)+' (JSX '+err.line+', layer '+(i+1)+')';
      }finally{
        if(t)t.close(SaveOptions.DONOTSAVECHANGES);
        app.activeDocument=d;
      }
    }
    // Photoshop evaluates suspendHistory callbacks in the global ExtendScript scope.
    var key='__oysterPaint'+String(new Date().getTime());
    $.global[key]=paint;
    try{
      d.suspendHistory('OysterLightLab · 语义绘光',key+'()');
      if(failure||!ids.length)fail(failure||'Photoshop 没有完成绘光。');
      return {ok:true,document:describe(d),groupId:group.id,groupName:group.name,layers:ids};
    }catch(e){
      if(attempted){
        try{d.activeHistoryState=saved;}
        catch(undoError){fail('写入中断且无法自动还原。请在 Photoshop 历史记录中检查刚才的操作。');}
      }
      fail('绘光未完成，已恢复原状态。'+e.message);
    }finally{delete $.global[key];}
  }
  // Proof on an isolated merged duplicate. Neither source pixels, the source
  // selection nor the original history are modified, even on exceptions.
  function proof(d,info){
    verify(info);
    var temp=null,render=null,alpha=null;
    try{
      temp=d.duplicate('OysterLight • Proof',true);
      if(job.clip){
        if(!info.selection)fail('原图选区已改变。');
        alpha=temp.channels.add();
        app.activeDocument=d;d.selection.store(alpha);app.activeDocument=temp;
        temp.activeChannels=temp.componentChannels;
      }
      var r=job.rect;
      if(r.left||r.top||r.width!==info.width||r.height!==info.height){
        temp.crop([UnitValue(r.left,'px'),UnitValue(r.top,'px'),
          UnitValue(r.left+r.width,'px'),UnitValue(r.top+r.height,'px')]);
      }
      if(alpha){
        temp.selection.load(alpha);
        alpha.remove();alpha=null;
      }
      if(job.layers.length)apply(temp,describe(temp),true);
      render=temp.duplicate('OysterLight • Render',true);
      if(render.bitsPerChannel!==BitsPerChannelType.EIGHT)render.bitsPerChannel=BitsPerChannelType.EIGHT;
      try{render.convertProfile('sRGB IEC61966-2.1',Intent.RELATIVECOLORIMETRIC,true,false);}catch(ignore){}
      // Capture the unscaled merged duplicate first. Only the local service
      // reads this optional file. It never becomes a model attachment.
      if(job.nativeOutput)savePNG(render,job.nativeOutput);
      if(job.resize)render.resizeImage(UnitValue(job.resize.width,'px'),UnitValue(job.resize.height,'px'),null,ResampleMethod.BICUBIC);
      savePNG(render,job.output);
      return {ok:true,proof:true};
    }finally{
      if(render)render.close(SaveOptions.DONOTSAVECHANGES);
      if(temp)temp.close(SaveOptions.DONOTSAVECHANGES);
      app.activeDocument=d;
    }
  }
  function run(){
    if(job.action==='status')return {ok:true,version:app.version,count:app.documents.length};
    if(job.action==='sample'){
      var original=app.open(new File(job.file)),practice;
      try{practice=original.duplicate('OysterLight · 绘光练习',true);}
      finally{original.close(SaveOptions.DONOTSAVECHANGES);}
      app.activeDocument=practice;
      if(app.activeDocument.id!==practice.id)fail('请切换到示例文档后重新读取。');
    }
    var d=active(),info=describe(d);
    if(job.action==='verify'){verify(info);return {ok:true};}
    if(job.action==='source')verify(info);
    if(job.action==='proof')return proof(d,info);
    if(job.action==='apply')return apply(d,info);
    return capture(d,info);
  }
  var dialogs=app.displayDialogs;
  try{
    app.displayDialogs=DialogModes.NO;
    return encodeURIComponent(json(run()));
  }catch(e){
    return encodeURIComponent(json({ok:false,error:String(e.message||e)}));
  }finally{app.displayDialogs=dialogs;}
})(/*OYSTER_INPUT*/);
