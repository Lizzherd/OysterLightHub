"""Capture all 14 Portrait.observe terms on original training and validation frames only."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from loki import HERE, load, np, save
from loki_samples import cv, find_scenes, require, scene_key

EXTRA = ["center", "border", "topBottom", "sideGap", "redBlue", "chroma", "chroma90", "redBlueSpread"]

# The exact 48x48 grid is enough for Portrait.observe. No other pixel, input
# or mask is exposed. Use raw stdin in batches, no photo cache on disk.
MEASURE = """
const Portrait=require('./LightPaint/lib/portrait');
const bytes=require('node:fs').readFileSync(0);
const stride=48*48*4;
if(bytes.length%stride)throw Error('Incomplete grid');
const batch=[];
for(let i=0;i<bytes.length;i+=stride){
  batch.push(Portrait.observe({width:48,height:48,data:bytes.subarray(i,i+stride)}).scene);
}
process.stdout.write(JSON.stringify(batch));
"""


def observed(grids):
    return json.loads(
        subprocess.run(
            ["node", "-e", MEASURE],
            cwd=HERE.parents[1],
            input=b"".join(grids),
            stdout=subprocess.PIPE,
            check=True,
            timeout=90,
        ).stdout
    )


def collect(archives, sets, output, train_only=False):
    require(not output.exists(), "Use a fresh features path")
    rows, audit = load(sets, ("train",) if train_only else ("train", "validation"))
    data = {r["key"]: r for part in rows.values() for r in part}
    scenes = {}
    k = 2 * np.arange(48) + 1
    by_y, by_x = np.ix_(k * 250 // 96, k * 375 // 96)
    grids = []
    manifest = []

    def flush():
        q14 = observed(grids)
        for (key, source), q in zip(manifest, q14, strict=True):
            require(q[:6] == source["q"] and len(q) == 14, "Different input exposure")
            scenes.setdefault(key, []).append(q[6:])
        manifest.clear()
        grids.clear()

    with ZipFile(archives / "train.zip") as z:
        if train_only:
            # Restrict reads to train keys without opening validation metadata.
            records = [
                ("train", "train", None, n[:-9])
                for n in sorted(z.namelist())
                if n.endswith("/meta.json") and scene_key(n[:-9]) in data
            ]
        else:
            records, _ = find_scenes(archives, "train")
        for i, (_, split, _, prefix) in enumerate(records, 1):
            key = scene_key(prefix)
            row = data[key]
            require(row["split"] == split and split != "test", "Training or validation only")
            for j, n in enumerate(row["sources"]):
                b = z.read(prefix + f"dir_{n}_mip2.jpg")
                require(sha256(b).hexdigest() == row["hashes"][j], "Unexpected input image")
                image = cv.imdecode(np.frombuffer(b, np.uint8), cv.IMREAD_REDUCED_COLOR_4)
                require(image.shape[:2] == (250, 375), "Unexpected image dimensions")
                grids.append(cv.cvtColor(image[by_y, by_x], cv.COLOR_BGR2RGBA).tobytes())
                manifest.append((key, row["input"][j]))
            if len(grids) >= 250:
                flush()
            if i % 250 == 0:
                print("Scenes", i, flush=True)
    if grids:
        flush()
    require(
        set(data) == set(scenes) and all(len(t) == 5 for t in scenes.values()), "Missing or extra source"
    )
    save(output, {"audit": audit, "extra": EXTRA, "scenes": scenes}, True)
    print("All source features", len(scenes) * 5, flush=True)


def expand(rows, inputs, measurements, classes):
    appended = np.array([q for r in rows for _ in r["target"] for q in measurements[r["key"]]])
    require(appended.shape == (len(inputs["x"]), len(EXTRA)), "Wrong extra feature count")
    require(np.isfinite(appended).all(), "Bad source measurement")
    original = inputs["x"]
    inputs["x"] = np.column_stack([original[:, :-classes], appended, original[:, -classes:]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("sets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--train-only", action="store_true")
    a = p.parse_args()
    collect(a.archives, a.sets, a.output, a.train_only)
