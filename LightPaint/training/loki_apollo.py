"""Independent Loki integration audit on live Apollo regions in MIT's test building.

The local cache stores region summaries and evaluation measurements, never
photos. Apollo only sees the input frame. The 20 response directions and
ground-truth masks are opened separately and used strictly for scoring.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"


def signature(files):
    h = sha256()
    for f in files:
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def detector_signature():
    folder = ROOT / "Apollo"
    return signature(
        [
            folder / t
            for t in [
                "regions.py",
                "labels.py",
                "models.json",
                "assets/phlegon-adapter.json",
                "assets/aethon-adapter.json",
            ]
        ]
    )


def backend_signature():
    folder = ROOT / "Apollo"
    names = (
        "inference.py",
        "apollo_compute.py",
        "phlegon.py",
        "aethon.py",
        "registry.py",
        "aethon_v12.py",
        "assets/aethon-v12.json",
    )
    code = signature([folder / f for f in names if (folder / f).is_file()])
    # Never mix a replay forced to 1.0.0 with one using a newer clothing head.
    selection = os.environ.get("OYSTER_AETHON_VERSION", "").strip()
    return sha256((code + "|" + selection).encode("utf8")).hexdigest()


def cache(archives, sets, dest, start):
    sys.path.insert(0, str(ROOT / "Apollo"))
    import inference

    inference.THREADS = 2
    from loki_samples import (
        cv,
        directions,
        find_scenes,
        masks,
        np,
        quantiles,
        require,
        scene_key,
        stats,
    )
    from regions import scan

    data = {
        r["key"]: r
        for r in [json.loads(t) for t in (sets / "test.ndjson").read_text("utf8").splitlines()]
    }
    require(len(data) == 30, "Expected Everett photographs")
    model = inference.Models()
    hashcode = detector_signature()
    pipeline = backend_signature()
    mode = inference.compute.ACTIVE
    dest.mkdir(parents=True, exist_ok=True)
    records, _ = find_scenes(archives, "test")
    with ZipFile(archives / "test.zip") as z:
        for i, (_, _, building, prefix) in enumerate(records, 1):
            if not start <= i < start + 2:
                continue
            key = scene_key(prefix)
            row = data[key]
            require(building == "everett" and row["split"] == "test", "Incorrect building")
            src, target = directions(key)
            require(row["sources"] == src and row["responses"] == target, "Source split drift")
            output = dest / (key + ".json")
            if output.is_file():
                prior = json.loads(output.read_text("utf8"))
                require(
                    prior["hash"] == hashcode
                    and prior.get("pipeline") == pipeline
                    and prior.get("mode") == mode,
                    "Use a new cache directory for a different Apollo version or accelerator",
                )
                continue

            def get(n, mode, prefix=prefix, row=row, indices=src + target):
                buf = z.read(prefix + f"dir_{n}_mip2.jpg")
                require(sha256(buf).hexdigest() == row["hashes"][indices.index(n)], "Incorrect source")
                return cv.imdecode(np.frombuffer(buf, np.uint8), mode)

            instances = []
            for index, n in enumerate(src):
                im = cv.cvtColor(get(n, cv.IMREAD_REDUCED_COLOR_4), cv.COLOR_BGR2RGB)
                require(quantiles(im) == row["input"][index]["q"], "Grid differs from paired test")
                instances.append(scan(model, im))
            # No ground truth is available to the detector or to the input features.
            meta = json.loads(z.read(prefix + "meta.json"))
            truth = masks(z.read(prefix + "materials_mip2.png"), meta)
            labels = np.zeros(375 * 250, np.uint8)
            names = list(truth)
            for j, name in enumerate(names, 1):
                labels[truth[name]] = j
            images = [get(n, cv.IMREAD_REDUCED_GRAYSCALE_4) for n in target]
            scores = []
            for report in instances:
                png = base64.b64decode(report.pop("mask"))
                raw = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_COLOR)[:, :, ::-1]
                zone = {}
                for node in report["nodes"]:
                    node_id = node["id"]
                    mask = (raw[:, :, int(bool(node["parent"]))] == node_id).ravel()
                    region = np.flatnonzero(mask & (labels != 0))
                    total = int(mask.sum())
                    if len(region) < 120 or len(region) < 0.5 * total:
                        continue
                    counts = np.bincount(labels[region])
                    largest = int(counts.argmax())
                    zone[node_id] = {
                        "dominant": names[largest - 1],
                        "share": int(counts[largest]) / len(region),
                        "pixels": len(region),
                        "regionPixels": total,
                        "response": stats(images, {"patch": region})["patch"],
                    }
                scores.append(zone)
            temp = output.with_suffix(".part")
            temp.write_text(
                json.dumps(
                    {
                        "hash": hashcode,
                        "pipeline": pipeline,
                        "mode": mode,
                        "providers": model.devices(),
                        "reports": instances,
                        "scores": scores,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                "utf8",
            )
            temp.replace(output)
            print("Cached", i, "of", len(data), flush=True)


RUNTIME = """
const P=require('./LightPaint/lib/portrait');
const A=require('./Apollo/bridge');
const S=require('./LightPaint/lib/surfaces');
const L=require('./LightPaint/lib/loki');
const base=require('./LightPaint/assets/surface-model.json');
const source=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const bands=b=>Object.values(b).map(q=>q.map(x=>Math.round(x*10)/10));
const readings=source.map(({pixels,report,q})=>{
  const data=Buffer.from(pixels,'base64');
  const img={width:375,height:250,data};
  const checked=P.observe(img).scene;
  if(JSON.stringify(checked.slice(0,6))!==JSON.stringify(q))throw Error('Input mismatch');
  const annotations=A.guidance(report);
  const result=S.guidance(img,annotations,'general');
  return (result?.materials||[]).map(m=>{
    const node=annotations.regions.find(n=>n.id===m.id);
    if(node?.material.length!==1)throw Error('Missing material');
    const key=node.material[0];
    const before=bands(base.materials.classes[key].bands);
    const applied=Object.values(m.bands);
    const candidate=L.inspect(checked,key,node.luma);
    if(!candidate)throw Error('Unexpected label');
    const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
    const used=m.version===L.summary.version;
    if(used){
      if(m.directions!==20||candidate.basis!=='conditional'||!same(bands(candidate.bands),applied))
        throw Error('Incorrect conditional estimate');
    }else if(m.version!==base.version||m.directions!==25||!same(before,applied)){
      throw Error('Incorrect class estimate');
    }
    return {key,id:m.id,kind:node.kind,used,before,applied};
  });
});
process.stdout.write(JSON.stringify(readings));
"""


def audit(archives, sets, cache, output):
    from loki import BASE_FILE, MODELS, TARGETS, TREE, digest, gain, metrics, rnd, save
    from loki_samples import cv, directions, find_scenes, np, require, scene_key

    valid = json.loads((output / "loki-validation.json").read_text("utf8"))
    require(
        valid["selected"] == TREE and valid["artifactDigests"][TREE] == digest(MODELS / "loki.json"),
        "Use the locked model",
    )
    require(valid["compatibility"]["surfaceModelSha256"] == digest(BASE_FILE), "Prior mismatch")
    require(digest(sets / "test.ndjson") == valid["audit"]["test"]["sha256"], "Wrong test split")
    data = {
        r["key"]: r
        for r in [json.loads(t) for t in (sets / "test.ndjson").read_text("utf8").splitlines()]
    }
    records, _ = find_scenes(archives, "test")
    require(len(data) == len(records) == 30, "Expected complete test split")
    counts = Counter()
    code = set()
    backends = set()
    providers = set()
    checks = []
    with ZipFile(archives / "test.zip") as z:
        for _, _, building, prefix in records:
            key = scene_key(prefix)
            row = data[key]
            cache_row = json.loads((cache / (key + ".json")).read_text("utf8"))
            code.add(cache_row["hash"])
            backends.add((cache_row.get("pipeline"), cache_row.get("mode", "legacy-cpu")))
            providers.update(cache_row.get("providers", {"all": "CPU"}).values())
            src, _ = directions(key)
            request = []
            for i, n in enumerate(src):
                original = z.read(prefix + f"dir_{n}_mip2.jpg")
                require(sha256(original).hexdigest() == row["hashes"][i], "Unmatched input")
                bgr = cv.imdecode(np.frombuffer(original, np.uint8), cv.IMREAD_REDUCED_COLOR_4)
                rgba = cv.cvtColor(bgr, cv.COLOR_BGR2RGBA)
                request.append(
                    {
                        "pixels": base64.b64encode(rgba.tobytes()).decode("ascii"),
                        "q": row["input"][i]["q"],
                        "report": cache_row["reports"][i],
                    }
                )
            response = subprocess.run(
                ["node", "-e", RUNTIME],
                cwd=ROOT,
                check=True,
                timeout=90,
                input=json.dumps(request).encode("utf8"),
                stdout=subprocess.PIPE,
            )
            reads = json.loads(response.stdout)
            for decisions, scores in zip(reads, cache_row["scores"], strict=True):
                counts["frames"] += 1
                counts["framesReturningMaterials"] += bool(decisions)
                counts["framesConditional"] += any(d["used"] for d in decisions)
                for d in decisions:
                    counts["returnedRegions"] += 1
                    counts["conditionalRegions"] += d["used"]
                    if d["used"]:
                        require(d["kind"] not in ["person", "part"], "Person must use class prior")
                    truth = scores.get(str(d["id"]))
                    if truth is None:
                        continue
                    match = truth["dominant"] == d["key"] and truth["share"] >= 0.5
                    counts["scoreable"] += 1
                    counts["majorityAgrees"] += match
                    checks.append(
                        {
                            "scene": key,
                            "correct": match,
                            "used": d["used"],
                            "y": truth["response"],
                            "before": d["before"],
                            "after": d["applied"],
                        }
                    )
    require(code == {detector_signature()} and counts["frames"] == 150, "Inconsistent preprocessing")
    require(len(backends) == 1, "Mixed CPU or accelerator caches")
    pipeline, mode = next(iter(backends))
    require(pipeline is None or pipeline == backend_signature(), "Apollo backend changed")
    require(counts["conditionalRegions"] > 0, "No conditional estimates reached the application")

    def score(rows):
        if not rows:
            return None
        sample = {
            "building": np.asarray([r["scene"] for r in rows]),
            "y": np.asarray([r["y"] for r in rows]),
        }

        def stat(k):
            return metrics(sample, np.asarray([r[k] for r in rows]))

        prior, candidate = stat("before"), stat("after")
        difference = gain(candidate["mae"], prior["mae"])
        return {
            "regions": len(rows),
            "scenes": len(set(sample["building"])),
            "referenceMAE": [rnd(v) for v in prior["mae"]],
            "candidateMAE": [rnd(v) for v in candidate["mae"]],
            "gainVsOldPct": [rnd(v) for v in difference],
            "meanGainVsOldPct": rnd(difference.mean()),
        }

    result = {
        "model": TREE,
        "protocol": "Loki/Apollo/1",
        "modelSha256": digest(MODELS / "loki.json"),
        "detectorDigest": next(iter(code)),
        "runtimeDigest": signature(
            [
                ROOT / "LightPaint/lib/loki.js",
                ROOT / "LightPaint/lib/surfaces.js",
                ROOT / "Apollo/bridge.js",
                ROOT / "LightPaint/lib/portrait.js",
            ]
        ),
        "weights": "equal scenes with eligible regions; average decisions inside each scene",
        "eligibility": "at least 120 valid MIT mask pixels covering >=50% of the returned Apollo region",
        "target": "same visible region under 20 different light directions, measured over valid interior pixels",
        "targets": TARGETS,
        "counts": dict(counts),
        "all": score(checks),
        "conditional": score([r for r in checks if r["used"]]),
        "majority": score([r for r in checks if r["correct"]]),
        "conditionalMajority": score([r for r in checks if r["used"] and r["correct"]]),
    }
    if pipeline is not None:
        result["engine"] = {"mode": mode, "backendDigest": pipeline, "providers": sorted(providers)}
    save(output / "loki-apollo.json", result)
    print("Observed", dict(counts), result["all"], result["conditional"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("cache", "audit"))
    p.add_argument("archives", type=Path)
    p.add_argument("sets", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--batch", type=int, choices=range(1, 31, 2), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.action == "cache" and args.batch is None:
        # Release ORT and PyTorch native allocators after every two rooms.
        for first in range(1, 31, 2):
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", __file__, *sys.argv[1:], "--batch", str(first)],
                check=True,
            )
    elif args.action == "cache":
        cache(args.archives, args.sets, args.cache, args.batch)
    else:
        audit(args.archives, args.sets, args.cache, args.output)


if __name__ == "__main__":
    main()
