"""Verify Thor numerical equivalence over images accessible only to the local user.

No full images, paths, group IDs or measured target labels are sent to Node.
Only quantized 48x48 crops cross an in-memory pipe. The helper is read-only.
"""

import argparse
import base64
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from segment import pixels
from thor import Dataset, infer, load_data, old, snapshot, training_reference
from thor_grid import grid
from thor_update import BLIND, TRAIN, extra

NODE = r"""
const fs=require('node:fs');
const Thor=require('./thor');
const Portrait=require('./portrait');
const batch=JSON.parse(fs.readFileSync(0,'utf8'));
if(!Thor.summary.available)throw Error('Missing optional module');
const output=[];
for(const [sample,labels] of batch){
  const bytes=Buffer.from(sample,'base64');
  const data=new Uint8ClampedArray(48*48*4).fill(255);
  for(let i=0,j=0;i<bytes.length;i+=3,j+=4){
    data[j]=bytes[i];data[j+1]=bytes[i+1];data[j+2]=bytes[i+2];
  }
  const img={width:48,height:48,data};
  const scene=Portrait.observe(img).scene;
  const feature=Thor.grid(img);
  const info=Thor.prepare(img,scene);
  const readings=labels.map(label=> {
    const r=Thor.inspect(info,label);
    return [r.version===Thor.summary.version,Object.values(r.bands)];
  });
  output.push([scene,feature,readings]);
}
process.stdout.write(JSON.stringify(output));
"""


def support(root, folder):
    model, s, _, _ = snapshot(folder)
    if s["stage"] != "evaluated":
        raise ValueError("Complete the evaluation before installing counts")
    rows = load_data(root, ["train"])["train"]
    if s["expanded"]["promoted"]:
        rows += extra(root, TRAIN)[0]
    counts = Counter(r[1] for r in rows)
    if len(rows) != s["selectedTrain"]["regions"]:
        raise ValueError("Recheck the fitting corpus")
    out = {key: counts[key] for key in sorted(model["classes"])}
    raw = (folder / "thor.json").read_bytes()
    info = dict(
        version=model["version"],
        regions=out,
        used=sum(out.values()),
        eligibleBeforeClassFilter=len(rows),
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    old.write(folder / "thor-support.json", info)
    print("Training regions", info["used"], "of", len(rows))


def verify(root, folder):
    model, s, static, conditional = snapshot(folder)
    classes, fallback = training_reference(root, static, conditional)
    for name in ["thor.json", "thor-support.json"]:
        if (old.ASSETS / name).read_bytes() != (folder / name).read_bytes():
            raise ValueError("Install the frozen model and its support manifest")
    cols = list(model["classes"])
    total = images = active = skipped = 0
    maxdiff = 0.0
    sets = [old.MAIN, old.ART, old.EXTERNAL, TRAIN, BLIND]
    for source in sets:
        ctx = list(old.records(root / "thor-next" / (source + "-context.ndjson")))
        manifest = list(old.records(root / (source + ".ndjson")))
        regions = list(old.records(root / (source + "-surfaces.ndjson")))
        if not (len(ctx) == len(manifest) == len(regions)):
            raise ValueError("Unexpected cache size")
        for start in range(0, len(ctx), 160):
            batch = manifest[start : start + 160]

            def sample(entry):
                return base64.b64encode(grid(pixels(root, entry)).tobytes()).decode("ascii")

            encoded = []
            rows = []
            with ThreadPoolExecutor(max_workers=2) as pool:
                for i, code in enumerate(pool.map(sample, batch), start):
                    f, r = ctx[i], regions[i]
                    if f["id"] != r["id"] or f["id"] != manifest[i]["id"]:
                        raise ValueError("Unexpected cache order")
                    labels = [k for k in r["background"] if k in cols]
                    skipped += len(r["background"]) - len(labels)
                    encoded.append([code, labels])
                    for label in labels:
                        rows.append(
                            (r["author"], label, r["background"][label], f["scene"], f["context"])
                        )
            output = subprocess.run(
                ["node", "-e", NODE],
                input=json.dumps(encoded).encode(),
                cwd=old.ASSETS.parent / "lib",
                check=True,
                capture_output=True,
            )
            replies = json.loads(output.stdout)
            values = []
            for i, (scene, feature, estimates) in enumerate(replies, start):
                if scene != ctx[i]["scene"] or feature != ctx[i]["context"]:
                    raise ValueError(f"Grid parity mismatch at {source}/{i}")
                values.extend(estimates)
            if len(replies) != len(encoded) or len(values) != len(rows):
                raise ValueError("Missing JS estimates")
            images += len(encoded)
            if not rows:
                continue
            data = Dataset(rows, classes, fallback)
            _, pred, used = infer(data, conditional, model)
            if used.tolist() != [item[0] for item in values]:
                raise ValueError("Different activation gates")
            diff = float(np.max(np.abs(np.asarray([item[1] for item in values]) - pred)))
            if not np.isfinite(diff) or diff > 1e-7:
                raise ValueError("JS inference differs from Python")
            active += int(used.sum())
            total += len(rows)
            maxdiff = max(maxdiff, diff)
        print("Checked", source, len(ctx), "photos", total, "regions cumulative", flush=True)
    s["parity"] = dict(
        images=images,
        checked=total,
        unsupported=skipped,
        active=active,
        maxAbsoluteError=maxdiff,
        gridFeaturesExact=True,
    )
    old.write(folder / "thor-validation.json", s)
    print(s["parity"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["support", "verify"])
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    (support if args.action == "support" else verify)(args.root, args.folder)
