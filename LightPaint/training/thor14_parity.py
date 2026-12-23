"""Full image-to-Node parity on development data only.

No source pictures, measurements, masks or identities are printed. Rebuild
the original RGB grids and compare all 15 interval values per supported label.
"""

import argparse
import base64
import json
import os
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np
from thor14_data import (
    archive,
    grid,
    old,
    pixels,
    portrait_partition,
    portrait_source,
    require,
)
from thor14_evaluate import Block, adjustments, shift

NODE = r"""
const fs=require('node:fs');
const thor=require('./thor');
if(thor.summary.version!=='1.4.0')throw Error('Expected Thor 1.4');
const rows=JSON.parse(fs.readFileSync(0,'utf8'));
const output=[];
for(const [sample,labels] of rows){
  const raw=Buffer.from(sample,'base64');
  const data=new Uint8ClampedArray(48*48*4).fill(255);
  for(let i=0;i<48*48;i++){
    data[4*i]=raw[3*i];
    data[4*i+1]=raw[3*i+1];
    data[4*i+2]=raw[3*i+2];
  }
  const state=thor.prepare({width:48,height:48,data});
  output.push(labels.map(k=>{
    const r=thor.inspect(state,k);
    return r?[r.version==='1.4.0',Object.values(r.bands)]:null;
  }));
}
process.stdout.write(JSON.stringify(output));
"""


def samples(root, domain):
    job = root / "thor14"
    if domain == "portrait":
        for source in [old.MAIN, old.ART, "odin13-train"]:
            a = old.records(root / (source + ".ndjson"))
            b = old.records(portrait_source(root, source))
            c = old.records(root / (source + "-surfaces.ndjson"))
            for row, r, s in zip(a, b, c, strict=True):
                if portrait_partition(source, r["author"]) != "development" or not s["background"]:
                    continue
                yield grid(pixels(root, row))
    else:
        from io import BytesIO

        from PIL import Image
        from thor14_data import public_targets

        _, read = archive(job)
        for row in old.records(job / "public.ndjson"):
            if row["split"] != "development":
                continue
            name = row["key"]
            data = read("images/training/" + name + ".jpg")
            rgb = cv.cvtColor(
                cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB
            )
            with Image.open(BytesIO(read("annotations/training/" + name + ".png"))) as mask:
                truth = np.asarray(mask)
            item = public_targets(rgb, truth)
            if item and item[0]:
                yield grid(rgb)


def replay(root, domain, selected):
    block = Block(root, domain, "development")
    delta = adjustments(selected["heads"], block)
    outputs = shift(block, delta, selected["blend"])
    pictures = 0
    supported = 0
    enabled = 0
    maximum = 0.0
    inputs = samples(root, domain)
    for start in range(0, len(block.tokens), 200):
        batch = []
        indices = []
        for idx in range(start, min(start + 200, len(block.tokens))):
            keys = np.flatnonzero(block.key == idx)
            sample = next(inputs)
            batch.append([base64.b64encode(sample.tobytes()).decode(), block.labels[keys].tolist()])
            indices.append(keys)
            pictures += 1
        p = subprocess.run(
            ["node", "-e", NODE],
            input=json.dumps(batch).encode(),
            cwd=old.ASSETS.parent / "lib",
            capture_output=True,
            check=True,
            env={**os.environ, "OYSTER_THOR_SPATIAL": "1"},
        )
        for cases, results in zip(indices, json.loads(p.stdout), strict=True):
            for i, r in zip(cases, results, strict=True):
                if not block.supported[i]:
                    require(r is None, "Unknown class unexpectedly accepted")
                    continue
                require(r and r[0] == bool(block.use[i]), "Deployment activation differs")
                error = float(abs(np.asarray(r[1]) - outputs[i]).max())
                maximum = max(maximum, error)
                enabled += int(r[0])
                supported += 1
        print("Node parity", domain, pictures, supported, maximum, flush=True)
    require(next(inputs, None) is None, "Unused source image")
    require(maximum < 0.001 and np.isfinite(maximum), "Excessive deployment drift")
    return dict(
        pictures=pictures, supported=supported, enabled=enabled, maximumAbsoluteDifference=maximum
    )


def main(root):
    cv.setNumThreads(1)
    job = root / "thor14"
    record = old.load(job / "result.json")
    selected = old.load(old.ASSETS / "thor14-spatial.json")
    require(
        record.get("eligibleForReview") and record["decision"]["digest"] == old.sha(selected),
        "Not the audited model",
    )
    result = dict(
        version=selected["version"],
        digest=old.sha(selected),
        split="development",
        columns=15,
        node=subprocess.check_output(["node", "--version"]).decode().strip(),
    )
    for domain in ("portrait", "ade"):
        result[domain] = replay(root, domain, selected)
    old.write(job / "node-parity.json", result)
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    main(cli.parse_args().root)
