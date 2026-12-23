'use strict';
// Offline numerical parity and timing only. No host registration or file exports.
const assert = require('node:assert/strict');
const { performance } = require('node:perf_hooks');
const fs = require('node:fs');
const path = require('node:path');
const Loki = require('../lib/loki');
const Portrait = require('../lib/portrait');

function block({width, height, data}, bounds, scene, luma) {
  const [a, b, c, d] = bounds;
  const y = new Uint8Array(256);
  const color = new Uint8Array(256);
  const rb = new Int16Array(256);
  let horizontal = 0, vertical = 0, bright = 0;
  for (let i = 0; i < 16; i++) {
    const row = Math.floor((b + (2 * i + 1) * (d - b) / 32) * height / 1000);
    for (let j = 0; j < 16; j++) {
      const p = i * 16 + j;
      const col = Math.floor((a + (2 * j + 1) * (c - a) / 32) * width / 1000);
      const k = (row * width + col) * 4;
      assert.equal(data[k+3], 255);
      const r = data[k], g = data[k+1], blue = data[k+2];
      y[p] = Math.floor(.2126*r + .7152*g + .0722*blue + .5);
      color[p] = Math.max(r,g,blue) - Math.min(r,g,blue);
      rb[p] = r - blue;
      if (i) vertical += Math.abs(y[p] - y[p-16]);
      if (j) horizontal += Math.abs(y[p] - y[p-1]);
      if (y[p] >= 240) bright++;
    }
  }
  y.sort();
  return [y[127]-luma[1], y[127]-y[25], y[229]-y[127], y[252]-y[229],
    color.sort()[127], rb.sort()[127], horizontal/240, vertical/240,
    y[127]-scene[2], bright*100/256];
}

function features(image, scene, region, labels) {
  const {box:[a,b,c,d], anchor:[u,v], coverage:area, luma, key} = region;
  const w = c-a, h = d-b, r = Math.min(.28*Math.min(w,h), .18*Math.sqrt(area*1e4));
  const [q5,q25,q50,q75,q95,q99] = scene, [x,y,z] = luma;
  const shape = [Math.log2(1+area), w,h,Math.min(1,area*1e4/(w*h)),(a+c)/2,(b+d)/2,u,v,
    Math.log2((1+w)/(1+h)), (u-a)/w, (v-b)/h, (a===0)+(b===0)+(c===1000)+(d===1000)];
  const bounds = [
    region.box,
    [Math.max(0,a-.5*w),Math.max(0,b-.5*h),Math.min(1000,c+.5*w),Math.min(1000,d+.5*h)],
    [Math.max(0,u-r),Math.max(0,v-r),Math.min(1000,u+r),Math.min(1000,v+r)]
  ];
  return [q5,q25,q50,q75,q95,q99,x,y,z,q50-q5,q95-q50,q75-q25,y-x,z-y,z-x,
    y-q50,x-q5,z-q95,Math.abs(y-q50),...scene.slice(6),...shape,
    ...bounds.flatMap(box=>block(image,box,scene,luma)),...labels.map(k=>+(k===key))];
}

function compile(model) {
  const norm = model.transform;
  // The frozen 1.8.0 changes only highlightSpan, so the other 12 output
  // neurons need not be evaluated. Keep all hidden layers unchanged.
  const layers = model.networks.map(net=>net.map(({w,b},i)=>{
    if (i === net.length-1) {
      w = w.slice(6,9);
      b = b.slice(6,9);
    }
    return {weight: Float64Array.from(w.flat()), bias: Float64Array.from(b),
      output: new Float64Array(b.length), final: i===net.length-1};
  }));
  return x=>{
    const z = x.map((v,j)=>Math.max(-4,Math.min(4,(v-norm.mean[j])/norm.std[j])));
    const q = [0,0,0];
    for (const net of layers) {
      let prev = z;
      for (const {weight,bias,output,final} of net) {
        for (let j = 0, k = 0; j < output.length; j++) {
          let v = bias[j];
          for (let t = 0; t < prev.length; t++) v += prev[t]*weight[k++];
          output[j] = final ? v : v / (1 + Math.exp(-Math.max(-65, Math.min(65,v))));
        }
        prev = output;
      }
      const [mid,lo,hi] = prev;
      q[0] += mid - Math.log1p(Math.exp(lo));
      q[1] += mid;
      q[2] += mid + Math.log1p(Math.exp(hi));
    }
    return q.map(v=>Math.max(0, Math.min(255,norm.location[2]+norm.scale[2]*v/layers.length)));
  };
}

function run() {
  const {cases, labels, repetitions} = JSON.parse(fs.readFileSync(0,'utf8'));
  const model = JSON.parse(fs.readFileSync(path.join(process.argv[2],'candidate.json'),'utf8'));
  assert.equal(model.version,'1.7.0');
  assert.equal(model.blend,.65);
  assert.deepEqual(model.features.slice(-labels.length),labels);
  const predict = compile(model);
  let sceneDrift=0, inputDrift=0, outputDrift=0, moved=0, processed=0;
  const drift=(a,b)=>{
    assert.equal(a.length,b.length);
    return Math.max(...a.map((v,i)=>Math.abs(v-b[i])));
  };
  const items = [];
  for (const c of cases) {
    const image = {width:c.width,height:c.height,data:Buffer.from(c.rgba,'base64')};
    const scene = Portrait.observe(image).scene;
    sceneDrift = Math.max(sceneDrift,drift(scene,c.scene));
    for (const region of c.regions) {
      const x = features(image,scene,region,labels);
      inputDrift = Math.max(inputDrift,drift(x,region.features));
      const current = Loki.inspect(scene,region.key,region.luma);
      assert.equal(current.basis,'conditional');
      const q = predict(x);
      const baseline = current.bands.highlightSpan;
      const mix = baseline.map((v,i)=>v+.65*(q[i]-v));
      outputDrift = Math.max(outputDrift,drift(mix,region.reference));
      moved += +(Math.abs(mix[1]-baseline[1])>1e-3);
      items.push({image,scene,region});
      processed++;
    }
  }
  assert.ok(sceneDrift===0 && inputDrift<1e-8 && outputDrift<1e-5 && moved>0,
    JSON.stringify({sceneDrift,inputDrift,outputDrift,moved,processed}));
  const elapsed=[[],[]];
  let checksum=0;
  // Alternate order, excluding two unreported warm-ups for both paths.
  for (let pass=-2; pass<repetitions; pass++) {
    for (const k of (pass%2 ? [0,1] : [1,0])) {
      const t0 = performance.now();
      for (const {scene,image,region} of items) {
        const base = Loki.inspect(scene,region.key,region.luma).bands.highlightSpan;
        checksum += k ? base[1]+.65*(predict(features(image,scene,region,labels))[1]-base[1]) : base[1];
      }
      if (pass>=0) elapsed[k].push((performance.now()-t0)*1000/items.length);
    }
  }
  assert.ok(Number.isFinite(checksum));
  const quantile=(values,p)=>values.slice().sort((a,b)=>a-b)[Math.floor((values.length-1)*p/100)];
  process.stdout.write(JSON.stringify({
    scope:'Synthetic RGB, per-region CPU estimate only. Excludes image decode, scene extraction, model loading, Apollo and host communication.',
    runtime:process.version, labels:labels.length, images:cases.length, processed,moved,
    repetitions,sceneDrift,inputDrift,outputDrift,versions:['1.2.0','1.8.0'],
    medianMicroseconds:elapsed.map(a=>quantile(a,50)),p95Microseconds:elapsed.map(a=>quantile(a,95))
  }));
}
if (require.main===module) run();
