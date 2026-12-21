(function(root) {
  'use strict';
  const M=root.OysterLight, T=root.THREE;
  const {rad,clamp,turn,round}=M;
  const {types,effects}=M.catalogue;

  function create(stage, change) {
    const canvas=stage.querySelector('#viewport');
    const drawAtmosphere=root.OysterAtmosphere.create(stage.querySelector('#atmosphere'));
    const renderer = new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:'high-performance'});
    renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
    renderer.shadowMap.enabled=true;
    renderer.shadowMap.type=T.PCFShadowMap;
    renderer.toneMapping=T.ACESFilmicToneMapping;
    renderer.toneMappingExposure=1.06;
    const world=new T.Scene();
    const vec=(x,y,z)=>new T.Vector3(x,y,z);
    const center=vec(0,2,0), up=vec(0,1,0);
    const camera=new T.PerspectiveCamera(28,1,0.1,1000);
    camera.position.set(0,28,62); camera.lookAt(center);
    const halfHeight=camera.position.distanceTo(center)*Math.tan(rad(14));
    const hemisphere=new T.HemisphereLight(), skyFill=new T.DirectionalLight();
    skyFill.position.set(-6,8,4);
    // Low diffuse bounce from the plinth keeps the neutral material legible in shadow.
    const bounce=new T.HemisphereLight(0xe8ebef,0xc5c3bf,0);
    world.add(hemisphere,skyFill,bounce);
    const target=new T.Object3D();
    target.position.copy(center); world.add(target);

    function model(geometry, y, color, roughness, metalness, parent=world) {
      const mesh=new T.Mesh(geometry,new T.MeshStandardMaterial({color,roughness,metalness}));
      mesh.position.y=y;
      mesh.castShadow=mesh.receiveShadow=true;
      parent.add(mesh);
      return mesh;
    }
    const cylinder=(a,b,h)=>new T.CylinderGeometry(a,b,h,64);
    model(cylinder(3.3,3.8,0.65),0.3,0xa5abb1,0.82,0.08);
    const figure=root.OysterFigure.create(T);world.add(figure);

    const guide=new T.Group(); world.add(guide);
    const plain=(color,opacity=1)=>new T.MeshBasicMaterial({color,transparent:true,opacity,depthWrite:false,toneMapped:false});
    function ring(r,thickness,color,opacity) {
      const m=new T.Mesh(new T.TorusGeometry(r,thickness,12,160),plain(color,opacity));
      m.position.copy(center); m.rotation.x=Math.PI/2; guide.add(m);
      return m;
    }
    ring(3,0.018,0x7389a7,0.19); ring(12,0.018,0x7389a7,0.19);
    const horizontal=ring(1,0.0115,0x79b3dc,0.55);
    const vertical=ring(1,0.010,0x77dce6,0.72);
    const markerGeometry=new T.SphereGeometry(0.15,24,20);
    const knobs=[0,1,2].map(i=>{
      const obj=new T.Mesh(markerGeometry,plain(i===2?0x39d3e7:0x7cc5fd));
      guide.add(obj); return obj;
    });
    const arrowPath=new T.Shape();
    [[-0.63,0],[-0.35,0.36],[-0.35,0.09],[0.35,0.09],[0.35,0.36],[0.63,0],
      [0.35,-0.36],[0.35,-0.09],[-0.35,-0.09],[-0.35,-0.36]].forEach(([x,y],i)=>i?arrowPath.lineTo(x,y):arrowPath.moveTo(x,y));
    arrowPath.closePath();
    const arrow=new T.Mesh(new T.ShapeGeometry(arrowPath),plain(0x8abfec,0.8));
    arrow.material.side=T.DoubleSide; arrow.material.depthTest=false; arrow.renderOrder=12;
    arrow.quaternion.copy(camera.quaternion); guide.add(arrow);

    const bulbGeometry=new T.SphereGeometry(0.28,32,24);
    const disc=document.createElement('canvas');disc.width=disc.height=128;
    const ctx=disc.getContext('2d'), paint=ctx.createRadialGradient(64,64,1,64,64,64);
    paint.addColorStop(0,'white'); paint.addColorStop(0.4,'#ffffff63');paint.addColorStop(1,'#ffffff00');
    ctx.fillStyle=paint; ctx.fillRect(0,0,128,128);
    const glowMap=new T.CanvasTexture(disc), masks=new Map();
    function mask(key) {
      if(key==='none')return null;
      if(!masks.has(key)) {
        const map=new T.CanvasTexture(root.OysterTextures.makeMask(key));
        map.colorSpace=T.NoColorSpace; masks.set(key,map);
      }
      return masks.get(key);
    }
    const pool=[];
    function makeSource() {
      const spot=new T.SpotLight(0xffffff,100,50,Math.PI/5,0.35,1.5);
      spot.target=target; spot.castShadow=true;
      spot.shadow.camera.near=0.1;
      spot.shadow.normalBias=0.008; spot.shadow.bias=-0.00012;
      const bulb=new T.Mesh(bulbGeometry,plain(0xffffff));
      const glow=new T.Sprite(new T.SpriteMaterial({map:glowMap,opacity:0.25,transparent:true,depthWrite:false,toneMapped:false}));
      bulb.add(glow);
      const ray=new T.ArrowHelper(vec(0,-1,0),center,2,0xff6868,0.3,0.2);
      ray.line.material.toneMapped=ray.cone.material.toneMapped=false;
      world.add(spot,bulb,ray);
      return {spot,bulb,ray,glow};
    }
    let scene, w=1, h=1, scale=1, frame=0, hovered='', drag=null;
    let handles=[], zoom=1, inspect=false, orbit=null, yaw=0, pitch=9, closeZoom=1;
    const inspectBtn=document.getElementById('inspect');
    function inspectModel(value) {
      inspect=!!value;orbit=null;drag=null;yaw=0;pitch=9;closeZoom=1;
      stage.classList.toggle('inspecting',inspect);
      inspectBtn.querySelector('span').textContent=inspect?'返回布光':'放大模型';
      inspectBtn.setAttribute('aria-pressed',inspect);canvas.style.cursor='';
      request();
    }
    inspectBtn.onclick=()=>inspectModel(!inspect);
    const radial=h=>vec(Math.sin(rad(h)),0,Math.cos(rad(h)));
    function project(pt) {
      const v=pt.clone().project(camera);
      return {x:(v.x+1)*w/2,y:(1-v.y)*h/2};
    }
    function setSource(view,light,active,count) {
      const {spot,bulb,ray,glow}=view;
      const p=M.position(light);
      spot.position.set(p.x,p.y,p.z);
      // Use a stable up vector when the light points straight down or up.
      spot.shadow.camera.up.set(0,1,0);
      if(Math.hypot(p.x,p.z)<1e-5) spot.shadow.camera.up.set(0,0,-1);
      spot.color.set(light.lightColor);
      spot.intensity=light.intensity; spot.penumbra=types[light.lightType].penumbra;
      const beam=root.OysterOptics.analyze(light,scene);
      const spread=beam.coverage.beamAngleDeg;
      spot.angle=rad(Math.min(spread||72,155)/2);
      // Preserve nominal cone coverage while varying the shadow filtering
      // independently with source size. This is a preview, not an area integrator.
      spot.map=mask(light.texture);
      const size=Math.min(renderer.capabilities.maxTextureSize,count<=2?2048:count<=4?1024:512);
      spot.shadow.radius=clamp((beam.lightQuality.apparentAngleDeg??42)/1.6,1,22)*size/2048;
      if(spot.shadow.mapSize.x!==size) {
        spot.shadow.map?.dispose(); spot.shadow.map=null; spot.shadow.mapSize.set(size,size);
      }
      bulb.position.copy(spot.position); bulb.material.color.copy(spot.color);
      bulb.material.opacity=active?0.88:0.65;
      const diffusion=scene.dispersion.enabled?scene.dispersion.amount/100:0;
      glow.material.color.copy(spot.color);
      glow.material.opacity=(active?0.32:0.16)+0.18*diffusion;
      glow.scale.setScalar(1.4*(1+0.35*diffusion));
      ray.position.copy(spot.position);
      ray.setDirection(center.clone().sub(spot.position).normalize());
      ray.setLength(Math.min(light.distance*0.8,3),0.3,0.2);
      ray.setColor(active?0xff6868:0x956c79);
    }
    function placeControls(l) {
      const basis=radial(l.horizontalAngle), dist=l.distance, radius=dist*0.98;
      horizontal.scale.set(radius,radius,1);
      vertical.scale.set(dist,dist,1);
      vertical.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(basis,up,basis.clone().cross(up)));
      knobs[0].position.copy(center).addScaledVector(basis,radius);
      knobs[1].position.copy(center).addScaledVector(basis,-radius);
      knobs[2].position.copy(pool[scene.selected].bulb.position);
      const offset=Math.min(dist+1.28,(w/2-20)/scale);
      arrow.position.copy(center).add(vec(offset,0,0));
      arrow.scale.setScalar(Math.max(1,20/scale));
      const kind=drag?.kind||hovered;
      arrow.material.opacity=kind==='distance'?1:0.77;
      horizontal.material.opacity=kind==='h'?0.92:0.55;
      vertical.material.opacity=kind==='v'?0.96:0.72;
      for (let i=0;i<2;i++) knobs[i].scale.setScalar(kind==='h'?1.4:1);
      handles=[
        {kind:'distance',...project(arrow.position)},
        ...knobs.slice(0,2).map((k,i)=>({kind:'h',side:i,...project(k.position)})),
        {kind:'v',...project(knobs[2].position)}
      ];
    }
    function draw() {
      if(!scene || !stage.clientWidth || !stage.clientHeight) return;
      if (w!==stage.clientWidth || h!==stage.clientHeight) {
        w=stage.clientWidth; h=stage.clientHeight;
        renderer.setSize(w,h,false); camera.aspect=w/h;
      }
      const l=scene.lights[scene.selected];
      const far=Math.max(0,...scene.lights.map(light=>light.distance));
      if(inspect){
        const a=rad(yaw),v=rad(pitch),r=28;
        camera.position.set(r*Math.sin(a)*Math.cos(v),2.05+r*Math.sin(v),r*Math.cos(a)*Math.cos(v));
        camera.lookAt(0,2.05,0);
      }else{camera.position.set(0,28,62);camera.lookAt(center);}
      const illumination=scene.lights.reduce((sum,item)=>sum+item.intensity/(item.distance**1.5),0);
      bounce.intensity=0.95*(1-Math.exp(-illumination*.19));
      const fit=(w-20)*halfHeight/(h*(far+0.25));
      camera.zoom=inspect?3.49*Math.min(1,w/h)*closeZoom:zoom*Math.min(1.38,fit);
      camera.updateProjectionMatrix(); camera.updateMatrixWorld();
      scale=camera.zoom*h/(2*halfHeight);
      const sky=effects.skylight[scene.skylight.preset];
      hemisphere.visible=skyFill.visible=scene.skylight.enabled;
      hemisphere.color.set(sky.skyColor); hemisphere.groundColor.set(sky.groundColor);
      skyFill.color.set(sky.fillColor);
      hemisphere.intensity=sky.hemiIntensity*0.5; skyFill.intensity=sky.fillIntensity*0.5;
      stage.style.setProperty('--sky',sky.skyColor);
      stage.style.setProperty('--ground',sky.groundColor);
      stage.classList.toggle('lit-sky',scene.skylight.enabled);
      while(pool.length<scene.lights.length) pool.push(makeSource());
      pool.forEach((item,i)=>{
        const light=scene.lights[i];
        item.spot.visible=!!light;
        item.ray.visible=item.bulb.visible=!!light&&!inspect;
        if(light) setSource(item,light,i===scene.selected,scene.lights.length);
      });
      guide.visible=!!l&&!inspect; handles=[];
      if(l&&!inspect) placeControls(l);
      const points=scene.lights.map((_,i)=>project(pool[i].bulb.position));
      if(!inspect)points.forEach((p,i)=>{if(i!==scene.selected) handles.push({kind:'select',index:i,...p});});
      renderer.render(world,camera);
      drawAtmosphere(scene,w,h,points);
    }
    function request() {
      if (!frame) frame=requestAnimationFrame(()=>{frame=0;draw();});
    }

    // Pointer manipulation: intersect each pointer ray with its control plane.
    const caster=new T.Raycaster();
    function point(e) {
      const box=canvas.getBoundingClientRect();
      return {x:e.clientX-box.left,y:e.clientY-box.top};
    }
    function onPlane(p,normal) {
      caster.setFromCamera({x:p.x/w*2-1,y:1-p.y/h*2},camera);
      if(Math.abs(caster.ray.direction.dot(normal))<0.016) return null;
      const plane=new T.Plane().setFromNormalAndCoplanarPoint(normal,center);
      return caster.ray.intersectPlane(plane,vec(0,0,0))?.sub(center);
    }
    function angle(p,d) {
      const v=onPlane(p,d.normal);
      if(!v || v.length()<0.02) return null;
      return (d.kind==='h'? Math.atan2(v.x,v.z):Math.atan2(v.dot(d.axis),v.y))*180/Math.PI;
    }
    function hit(p) {
      let found=null, score=Infinity;
      for(const hit of handles) {
        const dx=Math.abs(p.x-hit.x), dy=Math.abs(p.y-hit.y);
        const radius=hit.kind==='distance'?Math.max(17,scale*0.74):Math.max(12,scale*0.4);
        const distance=Math.hypot(dx,dy*(hit.kind==='distance'?1.28:1));
        if(distance<radius && distance<score){found=hit;score=distance;}
      }
      return found;
    }
    function hover(item) {
      const kind=item?.kind||'';
      if(kind===hovered)return;
      hovered=kind;
      canvas.style.cursor=({distance:'ew-resize',h:'grab',v:'grab',select:'pointer'})[kind]||'default';
      canvas.title=({distance:'向内拖近，向外拖远',h:'拖动调整水平角',v:'拖动调整垂直角',select:'点击切换光源'})[kind]||'滚轮缩放，双击恢复视图';
      request();
    }
    canvas.addEventListener('pointerdown',e=>{
      if(e.button!==0 || drag || !scene)return;
      if(inspect) {
        const p=point(e); orbit={...p,id:e.pointerId,yaw,pitch};
        canvas.setPointerCapture(e.pointerId);return;
      }
      const p=point(e), handle=hit(p);
      if(!handle)return;
      e.preventDefault();
      if(handle.kind==='select'){change({op:'select',index:handle.index}); return;}
      const l=scene.lights[scene.selected], axis=radial(l.horizontalAngle);
      drag={kind:handle.kind,id:e.pointerId,p,l,scale,axis,index:scene.selected,
        normal:handle.kind==='h'?up:axis.clone().cross(up)};
      drag.start=angle(p,drag);
      canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor=drag.kind==='distance'?'ew-resize':'grabbing';
      request();
    });
    canvas.addEventListener('pointermove',e=>{
      const p=point(e);
      if(inspect){
        if(orbit&&e.pointerId===orbit.id){
          yaw=orbit.yaw-(p.x-orbit.x)*.4;pitch=clamp(orbit.pitch+(p.y-orbit.y)*.22,1,80);request();
        }
        return;
      }
      if(!drag){hover(hit(p)); return;}
      if(e.pointerId!==drag.id || scene.selected!==drag.index)return;
      const {kind,l}=drag;
      const dx=p.x-drag.p.x, dy=p.y-drag.p.y;
      let patch;
      if(kind==='distance') patch={distance:round(clamp(l.distance+dx/drag.scale,3,12),2)};
      else {
        const a=angle(p,drag), key=kind==='h'?'horizontalAngle':'verticalAngle';
        // At an edge-on orbit, a plane intersection has no unique solution.
        const delta=a!==null && drag.start!==null ? a-drag.start : (dy+dx)*0.45;
        patch={[key]:round(turn(l[key]+delta),3)};
      }
      change({op:'light',patch});
    });
    function end(e) {
      if(orbit)orbit=null;
      if(!drag || (e.pointerId!=null && drag.id!==e.pointerId))return;
      const id=drag.id; drag=null;
      if(canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
      hovered=''; canvas.style.cursor='default'; request();
    }
    for(const type of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(type,end);
    canvas.addEventListener('pointerleave',()=>{if(!drag) hover(null);});
    window.addEventListener('blur',end);
    canvas.addEventListener('wheel',e=>{
      if(drag)return;
      e.preventDefault();
      if(inspect)closeZoom=clamp(closeZoom*Math.exp(-e.deltaY*0.001),0.3,3.5);
      else zoom=clamp(zoom*Math.exp(-e.deltaY*0.001),0.5,4);
      request();
    },{passive:false});
    canvas.addEventListener('dblclick',()=>{zoom=1;inspectModel(false);});
    new ResizeObserver(request).observe(stage);
    return {
      set(s){scene=s;request();},
      resetView(){zoom=1;inspectModel(false);},
      inspect:inspectModel,
      controls(){draw();return M.clone(handles);},
      png(){
        draw();
        const output=document.createElement('canvas');
        output.width=canvas.width; output.height=canvas.height;
        const c=output.getContext('2d');
        c.fillStyle=scene.skylight.enabled?effects.skylight[scene.skylight.preset].groundColor:'#101620';
        c.fillRect(0,0,output.width,output.height);
        c.drawImage(canvas,0,0);c.drawImage(stage.querySelector('#atmosphere'),0,0,output.width,output.height);
        return output.toDataURL('image/png');
      }
    };
  }
  root.OysterStage={create};
})(globalThis);
