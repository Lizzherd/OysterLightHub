// Offline fallback. Never send a swatch or drawing to an Agent as a movie frame.
(function(root){
  'use strict';
  function draw(name,colors) {
    const canvas=document.createElement('canvas');
    canvas.width=400;canvas.height=colors?200:300;
    const c=canvas.getContext('2d');
    if(colors){
      const g=c.createRadialGradient(275,55,8,255,90,267);
      g.addColorStop(0,colors[2]);g.addColorStop(.46,colors[1]);g.addColorStop(1,colors[0]);
      c.fillStyle=g;c.fillRect(0,0,400,200);
      c.fillStyle='#101822aa';c.fillRect(0,151,400,49);
      c.fillStyle='#fff';c.textAlign='center';c.font='24px sans-serif';c.fillText('光色示意',200,184);
    }else{
      c.fillStyle='#f2f6fc';c.fillRect(0,0,400,300);
      c.fillStyle='#183859';c.fillRect(185,100,30,118);
      const g=c.createLinearGradient(85,30,245,182);
      g.addColorStop(0,'#fff');g.addColorStop(1,'#b9d3f5');
      c.fillStyle=g;c.strokeStyle='#264d7a';c.lineWidth=9;c.beginPath();
      for(let i=0;i<8;i++){
        const a=Math.PI*(i+.5)/4;c.lineTo(200+92*Math.cos(a),110+92*Math.sin(a));
      }
      c.closePath();c.fill();c.stroke();
      c.fillStyle='#183859';c.textAlign='center';c.font='bold 31px sans-serif';c.fillText(name,200,264,360);
    }
    return canvas.toDataURL('image/png');
  }
  function load(img,url,colors,onMissing) {
    if(img.dataset.source===url)return;
    img.dataset.source=url;
    delete img.dataset.fallback;
    img.onerror=()=>{
      img.onerror=null;
      img.dataset.fallback='true';
      img.src=draw(url.split('/').pop().split('.')[0],colors);
      if(onMissing)onMissing();
    };
    img.src=url;
  }
  root.OysterMedia={load};
})(globalThis);
