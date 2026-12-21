// Hand-built parametric surfaces. Fine eye outlines on the face are geometry, not decals.
(function(root){
  'use strict';
  function create(T) {
    const point=(...v)=>new T.Vector3(...v);
    const group=new T.Group();
    group.name='Oyster';
    const material=new T.MeshStandardMaterial({color:0xb5b5b5,roughness:0.50,metalness:0.10});
    material.shadowSide=T.DoubleSide;
    const {PI,sin,cos,pow,abs,exp}=Math;
    const bell=t=>exp(-t*t);
    const smooth=x=>x<=0?0:x>=1?1:x*x*(3-2*x);
    // Closed rings share vertices across the seam. The poles have one vertex each.
    function surface(name,width,height,sample,reverse=false) {
      const geom=new T.BufferGeometry(),vertices=[],indices=[];
      for(let j=0;j<=height;j++){
        const n=(j===0||j===height)?1:width;
        for(let i=0;i<n;i++)vertices.push(...sample(i/width,j/height));
      }
      const id=(i,j)=>j===0?0:j===height?vertices.length/3-1:1+(j-1)*width+i%width;
      for(let j=0;j<height;j++)for(let i=0;i<width;i++){
        const a=id(i,j),b=id(i+1,j),c=id(i+1,j+1),d=id(i,j+1);
        if(j!==0)indices.push(a,b,c);
        if(j!==height)indices.push(a,c,d);
      }
      if(reverse)indices.reverse();
      geom.setIndex(indices);geom.setAttribute('position',new T.Float32BufferAttribute(vertices,3));
      geom.computeVertexNormals();
      const mesh=new T.Mesh(geom,material);
      mesh.name=name;mesh.castShadow=true;mesh.receiveShadow=true;group.add(mesh);
      return mesh;
    }
    function body(u,v){
      // Concentrate samples near the tiny eye contours without oversampling the back.
      const a=2*u-1,b=2*v-1;
      const phi=PI*(.23*a+.77*a*a*a),lat=PI/2*(.18*b+.82*b*b*b);
      const n=sin(lat),ring=pow(Math.max(0,cos(lat)),n>0?.942:.525);
      const x=.784*ring*(1-.050*n)*sin(phi);
      let z=.409+.009*n+.747*ring*(1-.046*n)*cos(phi);
      const foot=bell((x-.493)/.24)+bell((x+.493)/.24),bottom=smooth((-n-.49)/.49);
      z-=bottom*.184+.12*smooth((-n-.02)/.65);
      let y=.99+1.02*n+bottom*(.084*bell(x/.255)-.091*foot+.053);
      if(abs(phi)<.6 && abs(y-1)<.24){
        // Only an annular groove. Its center follows the unmodified cheek.
        const r=Math.hypot(abs(x)-.167,y-1.11);
        z-=.0080*bell((r-.051)/.007);
      }
      return [x,y,z];
    }
    const face=surface('Face and feet',320,240,body);
    face.geometry.computeBoundingBox();
    face.position.y=-face.geometry.boundingBox.min.y;
    surface('Back',96,64,(u,v)=>{
      const a=2*PI*u,b=PI*(v-.5),n=sin(b),r=pow(Math.max(0,cos(b)),n>0?1.02:.48);
      return [.874*r*sin(a),.723*(1+n),-.61+.07*n+.82*r*cos(a)];
    });
    // The crest wraps forward at the sides and folds back into the rear lobe.
    const half=[[0,2.51,.207],[.25,2.456,.219],[.50,2.297,.218],[.631,1.994,.196],
      [.888,1.80,.160],[1.023,1.527,.254],[1.009,1.202,.227],
      [1.07,.964,.278],[1.045,.812,.303],[.939,.706,.300],[.770,.634,.216],
      [.57,.452,.343],[.299,.34,.27],[0,.306,.25]];
    const profile=half.concat(half.slice(1,-1).reverse().map(([x,y,z])=>[-x,y,z]));
    // Let the far edge of the mantle disappear behind the cheek.
    profile[9]=[.897,.565,.292];profile[8]=[1.027,.767,.29];
    profile[10]=[.734,.512,.218];
    profile[profile.length-3]=[-.675,2.01,.196];
    profile[profile.length-4]=[-.906,1.813,.178];
    const outline=new T.CatmullRomCurve3(profile.map(a=>point(...a)),true,'centripetal');
    const coords=[[0,.36],[.48,.29],[.70,.20],[.81,.139],[.867,.095],
      [.89,.075],[.911,.085],[.932,.10],[.959,.094],[.986,.064],[1,.002],
      [.988,-.065],[.944,-.136],[.85,-.222],[.68,-.346],[.46,-.456],[0,-.54]];
    const curve=new T.CatmullRomCurve3(coords.map(([r,z])=>point(r,z,0)),false,'centripetal');
    const edge=Array.from({length:216},(_,i)=>outline.getPoint(i/216));
    surface('Scalloped mantle',216,80,(u,v)=>{
      const p=edge[Math.round(u*216)],q=curve.getPoint(v),r=q.x;
      return [p.x*r,1.08+(p.y-1.08)*r,p.z*r+q.y];
    });
    // Pitch the upper body slightly forward, with the feet and underside fixed.
    // Rotate in local coordinates before the side turn.
    for(const mesh of group.children){
      const attr=mesh.geometry.getAttribute('position');
      for(let i=0;i<attr.count;i++) {
        const y=attr.getY(i),z=attr.getZ(i);
        const angle=.092*smooth((y-.16)/.65);
        attr.setY(i,.96+cos(angle)*(y-.96)-sin(angle)*(z-.25));
        attr.setZ(i,.25+sin(angle)*(y-.96)+cos(angle)*(z-.25));
      }
      mesh.geometry.computeVertexNormals();
      mesh.geometry.computeBoundingBox();
    }
    group.rotation.y=.493;
    group.scale.setScalar(1.18);
    group.position.set(.063,.620,.045);
    group.userData.material={name:'Neutral gray',albedo:'#B5B5B5',roughness:.5,metalness:.1};
    return group;
  }
  root.OysterFigure={create};
})(globalThis);
