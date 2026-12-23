'use strict';
// Screen-space checks for one light at a time. Unit vectors are exported by
// LuminPlanet. No coefficients or photometric targets from research faces.
function checkLight(l){
  const v=l?.paintIntent?.towardLight;
  if(!l?.active||!v)return null;
  const {right:x,down:y,towardCamera:z}=v;
  if(![x,y,z].every(Number.isFinite)||Math.abs(Math.hypot(x,y,z)-1)>.025)return null;
  const horizontal=Math.hypot(x,z),radians=Math.PI/180;
  const angle=Math.atan2(x,z)/radians;
  const side=x<0?'画面左':'画面右';
  const front=z>0&&Math.abs(angle)<=70&&Math.abs(y)<=Math.SQRT1_2+.00001;
  const pair=front&&Math.abs(angle)>=20;
  const note={};
  if(pair)note.cheekCheck='正面单人、这盏灯主导、无遮挡时，先核对'+side+'上颊相对另一侧的增亮。比较两侧的变化量，肤色与原有亮度可以不同。';
  else if(z<-.12)note.backlight='优先查可见轮廓和遮挡。逆向来光通常只擦亮朝灯的发束、肩沿或局部透光面，脸部正面要有独立反射或补光依据。';
  else if(horizontal<.2||Math.abs(y)>.71)note.vertical='光位较陡，先核对额发、眉弓与颌下遮挡。不要仅凭高度统一压眼窝或提鼻尖。';
  else if(front)note.frontal='接近轴向，左右面颊的相对变化应结合原片。注意转头与刘海投影，不强求左右反差。';
  else note.grazing='接近侧照。先找表面朝向改变的位置，沿折面过渡，检查近侧遮挡有没有切断光路。';
  const len=Math.hypot(x,y);
  if(z>0&&len>.25){
    // Away from the light on a plane parallel to the sensor. This is a sign
    // check, not a cast-shadow endpoint on oblique surfaces.
    note.shadowCheck={right:+(-x/len).toFixed(3),down:+(-y/len).toFixed(3),
      scope:'仅在近似平行画面的承影面上核对延伸方向。投影起点贴近遮挡物，离开接触处再逐渐变软。'};
  }
  if(l.lightQuality?.anisotropic)note.softness='发光面两轴张角不同。沿阴影边缘的法向估计半影，保留方向差。';
  return note;
}
module.exports={checkLight};
