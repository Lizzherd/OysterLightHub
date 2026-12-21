(function(root) {
  'use strict';
  const {random}=root.OysterTextures;
  const {rad}=root.OysterLight;
  const tau=Math.PI*2;
  // Screen-space atmosphere is separate so it never changes the light geometry.
  function create(canvas) {
    const ctx=canvas.getContext('2d');
    let width=0, height=0;
    const smoke=document.createElement('canvas');
    smoke.width=512; smoke.height=256;
    const noise=smoke.getContext('2d'), rnd=random(7301);
    // Build one soft noise field once and color it per atmospheric layer.
    for(let i=0;i<900;i++){
      const x=rnd()*512,y=rnd()*256,r=3+30*rnd();
      const grad=noise.createRadialGradient(x,y,0,x,y,r);
      grad.addColorStop(0,`rgba(255,255,255,${rnd()*0.7})`);grad.addColorStop(1,'rgba(255,255,255,0)');
      noise.fillStyle=grad; noise.fillRect(x-r,y-r,r*2,r*2);
    }
    const paint=document.createElement('canvas');
    paint.width=512; paint.height=256;
    function veil(item, fog) {
      const y=height*(1-item.height/100);
      const scale=item.range/100, alpha=(fog?item.density:item.amount)/100;
      const layer=paint.getContext('2d');
      layer.globalCompositeOperation='source-over'; layer.clearRect(0,0,512,256);
      layer.drawImage(smoke,0,0);
      layer.globalCompositeOperation='source-in';
      layer.fillStyle=item.color; layer.fillRect(0,0,512,256);
      const fade=layer.createLinearGradient(0,0,0,256);
      for(const [p,v] of [[0,0],[0.48,1],[1,0]]) fade.addColorStop(p,`rgba(0,0,0,${v})`);
      layer.globalCompositeOperation='destination-in'; layer.fillStyle=fade; layer.fillRect(0,0,512,256);
      const h=height*(0.12+scale)*(item.preset==='ground'?0.34:item.preset==='layered'?0.58:1);
      ctx.save(); ctx.globalAlpha=alpha*(fog?0.86:1);
      ctx.drawImage(paint,0,y-h/2,width,h);
      if(item.preset==='storm' || item.preset==='stage') ctx.drawImage(paint,-0.3*width,y-h*0.76,1.6*width,h);
      ctx.restore();
    }
    function weather(item) {
      const r=random(3765), {kind}=root.OysterLight.catalogue.effects.weather[item.preset];
      const depth=item.depth/100, wind=item.wind/100;
      const count=width*height*item.amount/56000;
      ctx.save(); ctx.fillStyle=item.color; ctx.strokeStyle=item.color;
      if(kind==='sand'){
        ctx.globalAlpha=item.amount/480;
        ctx.fillRect(0,0,width,height);
      }
      for(let i=0;i<count;i++){
        const x=r()*width, y=r()*height, z=0.3+r()*(0.5+depth*2);
        ctx.globalAlpha=Math.min(0.88,0.06+z*r()*0.42);
        ctx.beginPath();
        if(kind==='rain'){
          const len=z*(3+item.amount/5);
          ctx.lineWidth=0.4+z*0.46;
          ctx.moveTo(x,y);ctx.lineTo(x-len*wind,y+len);ctx.stroke();
        } else {
          const size=(kind==='sand'?0.45:1.3)*z;
          ctx.ellipse(x,y,size*(1+wind*1.5),size,-0.6,0,tau);ctx.fill();
        }
      }
      ctx.restore();
    }
    function dispersion(item,x,y) {
      const a=rad(item.angle), extent=12+item.spread*0.8;
      ctx.save(); ctx.translate(x,y);ctx.rotate(a);
      ctx.globalCompositeOperation='screen';
      ctx.globalAlpha=item.amount/160;
      const colors=['#7554ff','#417eff','#46edcb','#ffeb58','#ff975d','#ff4149'];
      colors.forEach((color,i)=>{
        const shift=(i-2.5)*extent/9;
        ctx.save();ctx.translate(shift,0);
        ctx.strokeStyle=ctx.fillStyle=color;
        ctx.shadowColor=color;ctx.shadowBlur=extent/5;ctx.lineWidth=2;
        if(item.preset==='halo'){
          ctx.beginPath();ctx.arc(0,0,extent+shift,0,tau);ctx.stroke();
        } else if(item.preset==='crystal'){
          ctx.rotate(i*tau/6);ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(8,extent*0.9);ctx.lineTo(19,extent*0.42);ctx.fill();
        } else if(item.preset==='neon'){
          ctx.fillRect(0,-extent*1.25,5,extent*2.5);
        } else {
          const gradient=ctx.createLinearGradient(0,0,0,extent*2);
          gradient.addColorStop(0,color);gradient.addColorStop(1,color+'00');
          ctx.fillStyle=gradient;ctx.rotate(-shift*0.008);
          ctx.fillRect(-extent/12,0,extent/6,2*extent);
        }
        ctx.restore();
      });
      ctx.restore();
    }
    function update(scene,w,h,points) {
      if(width!==w || height!==h) {width=canvas.width=w; height=canvas.height=h;}
      ctx.clearRect(0,0,w,h);
      if(scene.cloud.enabled) veil(scene.cloud,false);
      if(scene.fog.enabled){
        const fog=scene.fog;
        veil(fog,true);
        if(fog.preset==='volumetric' || fog.preset==='stage'){
          points.forEach(({x,y},i)=>{
            const dx=w/2-x, dy=h/2-y, d=Math.hypot(dx,dy);
            ctx.save(); ctx.translate(x,y);ctx.rotate(Math.atan2(dy,dx));
            const g=ctx.createLinearGradient(0,0,d*1.5+1,0);
            g.addColorStop(0,scene.lights[i].lightColor);g.addColorStop(1,fog.color+'00');
            ctx.globalAlpha=Math.min(0.7,fog.density*scene.lights[i].intensity/29000);
            ctx.fillStyle=g;ctx.beginPath();ctx.moveTo(0,0);
            ctx.lineTo(d*1.5,-d*0.42);ctx.lineTo(d*1.5,d*0.42);ctx.fill();ctx.restore();
          });
        }
      }
      if(scene.weather.enabled) weather(scene.weather);
      if(scene.dispersion.enabled) {
        const sources=points.length?points:[{x:w/2,y:h/2}];
        for(const p of sources) dispersion(scene.dispersion,p.x,p.y);
      }
    }
    return update;
  }
  root.OysterAtmosphere={create};
})(globalThis);
