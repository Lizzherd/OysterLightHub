  // Fixed Photoshop Action Manager descriptors. Only numeric controls, validated
  // colours and known method names cross the model/MCP boundary.
  function adjustmentLayer(a,hex){
    var c=charIDToTypeID,s=stringIDToTypeID;
    var t=new ActionDescriptor(),type,expected;
    function numbers(v){
      var list=new ActionList();
      for(var z=0;z<v.length;z++)list.putInteger(v[z]);
      return list;
    }
    function rgb(hex){
      var col=new ActionDescriptor();
      col.putDouble(c("Rd  "),parseInt(hex.substr(1,2),16));
      col.putDouble(c("Grn "),parseInt(hex.substr(3,2),16));
      col.putDouble(c("Bl  "),parseInt(hex.substr(5,2),16));
      return col;
    }
    function composite(v){
      var ch=new ActionReference();
      ch.putEnumerated(c("Chnl"),c("Chnl"),c("Cmps"));v.putReference(c("Chnl"),ch);
    }
    var v=new ActionDescriptor(),l=new ActionList(),u,i;
    if(a.kind==='levels'){
      type=c("Lvls");expected=LayerKind.LEVELS;
      composite(v);
      v.putList(c("Inpt"),numbers([a.black,a.white]));
      v.putDouble(c("Gmm "),a.gamma);
      v.putList(c("Otpt"),numbers([a.floor,a.ceiling]));
      l.putObject(c("LvlA"),v);t.putList(c("Adjs"),l);
    }else if(a.kind==='exposure'){
      type=s("exposure");expected=LayerKind.EXPOSURE;
      t.putDouble(s("exposure"),a.stops);
      t.putDouble(s("offset"),a.offset);
      t.putDouble(s("gammaCorrection"),a.gamma);
    }else if(a.kind==='brightnessContrast'){
      type=c("BrgC");expected=LayerKind.BRIGHTNESSCONTRAST;
      t.putInteger(c("Brgh"),a.brightness);
      t.putInteger(c("Cntr"),a.contrast);
      t.putBoolean(s("useLegacy"),false);
    }else if(a.kind==='colorBalance'){
      type=c("ClrB");expected=LayerKind.COLORBALANCE;
      t.putList(c("ShdL"),numbers(a.shadows));
      t.putList(c("MdtL"),numbers(a.midtones));
      t.putList(c("HghL"),numbers(a.highlights));
      t.putBoolean(c("PrsL"),a.preserveLuminosity);
    }else if(a.kind==='hueSaturation'){
      type=c("HStr");expected=LayerKind.HUESATURATION;
      t.putBoolean(c("Clrz"),false);
      v.putInteger(c("H   "),a.hue);v.putInteger(c("Strt"),a.saturation);v.putInteger(c("Lght"),a.lightness);
      l.putObject(c("Hst2"),v);t.putList(c("Adjs"),l);
    }else if(a.kind==='vibrance'){
      type=s("vibrance");expected=LayerKind.VIBRANCE;
      t.putInteger(s("vibrance"),a.vibrance);
      t.putInteger(c("Strt"),a.saturation);
    }else if(a.kind==='photoFilter'){
      type=s("photoFilter");expected=LayerKind.PHOTOFILTER;
      t.putObject(c("Clr "),c("RGBC"),rgb(hex));
      t.putInteger(c("Dnst"),a.density);t.putBoolean(c("PrsL"),a.preserveLuminosity);
    }else if(a.kind==='channelCurves'){
      type=c("Crvs");expected=LayerKind.CURVES;
      var channel=["Rd  ","Grn ","Bl  "],curves=[a.red,a.green,a.blue];
      for(i=0;i<3;i++){
        v=new ActionDescriptor();
        var ref=new ActionReference();ref.putEnumerated(c("Chnl"),c("Chnl"),c(channel[i]));
        v.putReference(c("Chnl"),ref);
        var points=new ActionList();
        for(var j=0;j<5;j++){
          u=new ActionDescriptor();
          var x=j===4?255:j*64;
          u.putDouble(c("Hrzn"),x);
          u.putDouble(c("Vrtc"),j===0||j===4?x:x+curves[i][j-1]);
          points.putObject(c("Pnt "),u);
        }
        v.putList(c("Crv "),points);l.putObject(c("CrvA"),v);
      }
      t.putList(c("Adjs"),l);
    }else if(a.kind==='selectiveColor'){
      type=c("SlcC");expected=LayerKind.SELECTIVECOLOR;
      t.putEnumerated(c("Mthd"),c("Mthd"),c("Rltv"));
      var keys={reds:"Rds ",yellows:"Ylws",greens:"Grns",cyans:"Cyns",blues:"Blus",magentas:"Mgnt",whites:"Whts",neutrals:"Ntrl",blacks:"Blks"};
      v.putEnumerated(c("Clrs"),c("Clrs"),c(keys[a.group]));
      v.putUnitDouble(c("Cyn "),c("#Prc"),a.cyan);
      v.putUnitDouble(c("Mgnt"),c("#Prc"),a.magenta);
      v.putUnitDouble(c("Ylw "),c("#Prc"),a.yellow);
      v.putUnitDouble(c("Blck"),c("#Prc"),a.black);
      l.putObject(c("ClrC"),v);
      t.putList(c("ClrC"),l);
    }else if(a.kind==='gradientMap'){
      type=c("GdMp");expected=LayerKind.GRADIENTMAP;
      var grad=new ActionDescriptor(),colors=new ActionList(),alpha=new ActionList();
      grad.putString(c("Nm  "),"OysterLight");
      grad.putEnumerated(c("GrdF"),c("GrdF"),c("CstS"));
      grad.putDouble(c("Intr"),4096);
      var stops=[a.shadows,a.midtones,a.highlights];
      for(i=0;i<3;i++){
        v=new ActionDescriptor();
        v.putObject(c("Clr "),c("RGBC"),rgb(stops[i]));
        v.putEnumerated(c("Type"),c("Clry"),c("UsrS"));
        v.putInteger(c("Lctn"),2048*i);v.putInteger(c("Mdpn"),50);
        colors.putObject(c("Clrt"),v);
      }
      grad.putList(c("Clrs"),colors);
      for(i=0;i<2;i++){
        v=new ActionDescriptor();v.putUnitDouble(c("Opct"),c("#Prc"),100);
        v.putInteger(c("Lctn"),4096*i);v.putInteger(c("Mdpn"),50);
        alpha.putObject(c("TrnS"),v);
      }
      grad.putList(c("Trns"),alpha);t.putObject(c("Grad"),c("Grdn"),grad);
      t.putBoolean(c("Rvrs"),false);t.putBoolean(c("Dthr"),false);
    }else fail('不能创建未知类型的调整图层。');
    var make=new ActionDescriptor(),r=new ActionReference(),using=new ActionDescriptor();
    r.putClass(c("AdjL"));make.putReference(c("null"),r);
    using.putObject(c("Type"),type,t);make.putObject(c("Usng"),c("AdjL"),using);
    executeAction(c("Mk  "),make,DialogModes.NO);
    var layer=app.activeDocument.activeLayer;
    if(layer.kind!==expected)fail(a.kind+' 调整图层不匹配 '+layer.kind+' / '+expected);
    return layer;
  }
