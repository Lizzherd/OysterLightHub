// Projector masks are generated locally at startup. White transmits light.
(function(root){
  'use strict';
  function random(seed) {
    return function() {
      seed = (Math.imul(1664525,seed)+1013904223)>>>0;
      return seed/4294967296;
    };
  }
  function drawLeaves(c) {
    const rnd=random(811);
    c.fillStyle='#efefef'; c.fillRect(0,0,512,512);
    c.strokeStyle='#202020'; c.lineCap='round';
    function twig(x,y,length,a,level) {
      const xx=x+Math.cos(a)*length, yy=y+Math.sin(a)*length;
      c.lineWidth=level*1.6; c.beginPath(); c.moveTo(x,y);
      c.quadraticCurveTo((x+xx)/2+6,(y+yy)/2-6,xx,yy); c.stroke();
      if (level>1) {
        twig(xx,yy,length*(0.67+rnd()*0.25),a+rnd()*0.7,level-1);
        twig(xx,yy,length*0.78,a-rnd()*0.86,level-1);
      }
      if (level<4) for (let i=0;i<6;i++) {
        c.fillStyle=`rgba(14,14,14,${0.4+rnd()*0.52})`;
        c.beginPath(); c.ellipse(xx+rnd()*57-28,yy+rnd()*57-28,6+rnd()*13,3+rnd()*6,a+rnd()*3,0,2*Math.PI); c.fill();
      }
    }
    for(let i=0;i<7;i++) {
      const a=i*Math.PI*2/7;
      twig(256-360*Math.cos(a),256-360*Math.sin(a),108,a+0.15,5);
    }
  }
  function water(c) {
    const img=c.createImageData(512,512), sin=Math.sin, cos=Math.cos;
    for(let i=0;i<512*512;i++) {
      const x=(i%512)/24, y=(i>>9)/22;
      const u=x+0.6*sin(2*y+cos(x))+0.23*cos(3*x-y);
      const v=y+0.53*cos(1.7*x)+0.29*sin(3*y+x);
      const f=sin(2*u)*cos(1.68*v)+0.4*cos(2.7*(u+v));
      const k=0.11+0.89*Math.exp(-10*Math.abs(f));
      img.data.set([k*182,k*235,k*255,255],i*4);
    }
    c.putImageData(img,0,0);
  }
  function windowMask(c,type) {
    c.fillStyle='#111'; c.fillRect(0,0,512,512);
    c.fillStyle='white';
    if(type==='window1') {
      for (let y=0;y<512;y+=39) c.fillRect(0,y,512,22);
    } else if(type==='window2') {
      for (let y=-20;y<512;y+=132) for(let x=0;x<512;x+=128) c.fillRect(x+8,y,112,112);
    } else {
      const colors=['#F4DBA1','#6CA1FF','#E58269','#E0AFF1','#8ED4DA'];
      for (let i=0;i<3;i++) {
        const x=96+i*160;
        c.save(); c.beginPath(); c.moveTo(x-74,512); c.lineTo(x-74,176);
        c.quadraticCurveTo(x-74,87,x,16); c.quadraticCurveTo(x+74,87,x+74,176);
        c.lineTo(x+74,512); c.clip();
        c.translate(x,280); c.rotate(Math.PI/4);
        for (let a=-6;a<7;a++) for(let b=-6;b<7;b++) {
          c.fillStyle=colors[(a+2*b+20+i)%colors.length];
          c.fillRect(a*48,b*48,43,43);
        }
        c.restore();
        c.fillStyle='#181818'; c.fillRect(x-6,180,12,340);
        c.fillRect(x-78,188,156,12);
        c.beginPath(); c.arc(x,144,38,0,2*Math.PI); c.fill();
        for(let j=0;j<6;j++) {
          c.fillStyle=colors[j%5]; c.beginPath();
          c.arc(x+21*Math.sin(j*Math.PI/3),144+21*Math.cos(j*Math.PI/3),9,0,2*Math.PI); c.fill();
        }
      }
    }
  }
  function makeMask(key) {
    const raw=document.createElement('canvas'), result=document.createElement('canvas');
    raw.width=raw.height=result.width=result.height=512;
    const c=raw.getContext('2d');
    if(key==='leaves') drawLeaves(c);
    else if(key==='water') water(c);
    else windowMask(c,key);
    const ctx=result.getContext('2d');
    ctx.filter=key==='leaves'?'blur(3px)':'blur(1.5px)';
    ctx.drawImage(raw,0,0);
    return result;
  }
  root.OysterTextures={random,makeMask};
})(globalThis);
