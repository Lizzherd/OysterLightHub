'use strict';
const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs/promises'),path=require('node:path');
const {deflateSync,crc32}=require('node:zlib');
const png=require('../lib/png'),{Studio,temporary}=require('../lib/photoshop');
const P=require('../paint'),R=require('../review'),C=require('../lib/critique');

function picture(width,height){
  const data=new Uint8ClampedArray(width*height*4);
  for(let i=0;i<width*height;i++){
    data.set([(11*i)%256,(i+51)%220,(i*63+1)%256,255],i*4);
  }
  return {width,height,data};
}
// Emit RGB(A) scanlines cycling through all predictors. Deliberately cut
// the zlib stream in mid-chunk and the samples at y=128.
function encoded(im,ch){
  const {width:w,height:h,data}=im,step=ch*w+1,raw=Buffer.alloc(h*step);
  const head=Buffer.alloc(13);
  head.writeUInt32BE(w,0);head.writeUInt32BE(h,4);head[8]=8;head[9]=ch===3?2:6;
  for(let y=0;y<h;y++){
    const mode=y%5;
    raw[y*step]=mode;
    for(let x=0;x<w;x++)for(let c=0;c<ch;c++){
      const i=(y*w+x)*4+c;
      const a=x?data[i-4]:0,b=y?data[i-4*w]:0,d=x&&y?data[i-4*w-4]:0;
      const p=a+b-d;
      const candidates=[a,b,d].sort((u,v)=>Math.abs(u-p)-Math.abs(v-p));
      raw[y*step+x*ch+1+c]=data[i]-[0,a,b,(a+b)>>1,candidates[0]][mode];
    }
  }
  function chunk(name,b){
    const out=Buffer.alloc(b.length+12);
    out.writeUInt32BE(b.length,0);out.write(name,4,'ascii');b.copy(out,8);
    out.writeUInt32BE(crc32(out.subarray(4,-4)),b.length+8);
    return out;
  }
  const body=deflateSync(raw,{level:0});
  return Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),chunk('IHDR',head),
    chunk('IDAT',body.subarray(0,1003)),chunk('IDAT',body.subarray(1003)),chunk('IEND',Buffer.alloc(0))]);
}
const probes=[{role:'eye',x:0,y:0,radius:38},{role:'lip',x:1000,y:1000,radius:25},
  {role:'texture',x:485,y:500,radius:46},{role:'contact',x:509,y:500,radius:17}];
test('Original-size scans match whole RGB(A), all PNG filters and probes intersecting strip boundaries',async()=>{
  await temporary(async dir=>{
    const base=picture(377,257),out=picture(377,257),file=path.join(dir,'proof.png');
    const raw=picture(377,257);base.apollo=raw;
    for(let i=0;i<377*257;i++){
      raw.data[4*i]=i%377<190?1:2;
      if((i%377)===189)out.data.fill(0,4*i,4*i+3);
      if(i%13===1)out.data[4*i+1]=255;
      if(i%173===13)base.data[4*i+3]=0;
    }
    for(const channels of [3,4]){
      if(channels===4)out.data[111]=131;
      const bytes=encoded(out,channels);
      await fs.writeFile(file,bytes);
      const expected=R.evaluate(base,out.data,probes),scan=R.collector(base,probes);
      assert.ok(expected.tests.contactEdge>15&&expected.newChannelFloors>10);
      const bands=[];
      await png.scanProof(file,out,pixels=>{bands.push(Buffer.from(pixels));scan.add(pixels);});
      assert.equal(bands.length,3);
      assert.deepEqual(Buffer.concat(bands),Buffer.from(out.data));
      assert.deepEqual(scan.finish(),expected);
      assert.throws(()=>scan.add(out.data),/行数/);
      await assert.rejects(png.scanProof(file,{...out,width:1},()=>{}),/不完整/);
      const corrupt=Buffer.from(bytes);corrupt[corrupt.length-14]^=1;
      await fs.writeFile(file,corrupt);
      await assert.rejects(png.scanProof(file,out,()=>{}),/校样/);
      await fs.writeFile(file,bytes.subarray(0,-13));
      await assert.rejects(png.scanProof(file,out,()=>{}));
    }
    assert.throws(()=>R.collector(base,probes).finish(),/读取/);
    assert.throws(()=>R.collector(base,probes).add(out.data.subarray(0,26)),/行数/);
  });
});
function lighting(){
  return {summary:'反射',layers:[{name:'柔光',purpose:'柔光塑形',source:1,color:'#FFFFFF',
    opacity:50,blend:'normal',tones:'all',regions:[{shape:'ellipse',op:'paint',radius:0,flow:100,
      feather:5,points:[{x:0,y:0},{x:1000,y:1000}]}]}],probes};
}
test('Original-size measurements survive downsizing, never include source pixels and invalidate on changed probes',async()=>{
  for(const grid of [true,false]){
    const image=picture(64,48),full=grid?picture(96,72):image,doc={depth:8,width:full.width,height:full.height};
    const calls=[];let token='mock',temp;
    const s=new Studio({async run(job){
      calls.push(job.action);
      if(job.action==='verify')return {ok:true};
      assert.equal(job.action,'proof');assert.equal(!!job.nativeOutput,grid);
      assert.equal(!!job.resize,grid);
      const data=full.data.slice();
      data.set([255,0,0,255],4*10);
      temp=path.dirname(job.output);
      if(grid)await fs.writeFile(job.nativeOutput,png.encode({...full,data}));
      await fs.writeFile(job.output,png.encode(grid?image:{...full,data}));
    }});
    s.current={token,image,native:{image:full,clip:null},document:doc};
    const plan=lighting(),proof=await s.overview({token,plan});
    assert.equal(proof.native.newClips,1);assert.equal(proof.native.newChannelFloors,1);
    assert.equal(proof.native.grid.width,full.width);
    assert.deepEqual(Object.keys(proof).sort(),['engine','height','layers','native','pixels','width']);
    assert.equal('data' in proof.native,false);
    await assert.rejects(fs.stat(temp),{code:'ENOENT'});
    const {reading}=C.readings(s.current,proof,plan,{gain:100,clip:false});
    assert.equal(reading.newClips,1);
    assert.equal(proof.native.localImpact,undefined);
    assert.throws(()=>C.readings(s.current,{...proof,native:{...proof.native,grid:{}}},plan),/校样/);
    await s.overview({token,plan});
    await s.overview({token,plan:{...plan,probes:[]}});
    assert.deepEqual(calls,['proof','verify','proof']);
  }
});

test('Two portraits do not cancel each other or compare the first face to another neck',()=>{
  const width=200,height=200,map=new Uint8Array(width*height*4),img=picture(width,height);
  img.data.fill(80);
  const out=img.data.slice();
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const i=4*(y*width+x);
    map[i]=x<100?17:29;
    out.fill(y<100?(x<100?118:52):80,i,i+3);
  }
  img.apollo={data:map,nodes:[{kind:'person',id:17},{kind:'person',id:29}]};
  const points=[{role:'cheek',x:200,y:240,radius:12},{role:'cheek2',x:800,y:240,radius:12},
                {role:'neck',x:800,y:740,radius:12}];
  const report=R.evaluate(img,out,points);
  assert.deepEqual(report.values.map(v=>v.person),[1,2,2]);
  assert.equal(report.tests.skin,38);
  assert.equal(report.tests.face,-28);
  assert.ok(report.flags.includes('skin')&&!report.flags.includes('face'));
  const scan=R.collector(img,points);
  for(let i=0;i<height;i++)scan.add(out.subarray(i*width*4,(i+1)*width*4));
  assert.deepEqual(scan.finish(),report);
  const single=R.evaluate(img,out,[points[0],points[2]]);
  assert.equal(single.tests.face,undefined);
  const mixed=R.evaluate(img,out,[points[0],{...points[1],x:500}]);
  assert.ok(mixed.values.every(v=>v.person===undefined));
  map.fill(17);
  const same=R.evaluate(img,out,points);
  assert.equal(same.tests.skin,5);
  assert.equal(same.tests.face,5);
  assert.ok(same.values.every(v=>v.person===undefined));
});