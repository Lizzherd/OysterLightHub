"""Supplementary offline stress checks. No refit, no public photos or labels.

Read original archive bytes and evaluate automatically eligible frames. All
POLAR frames in one archive are a single correlated cluster, never independent
people. The Flickr file has no trustworthy author IDs: report per-image only.
"""

import argparse
import json
import zipfile
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path

import cv2 as cv
import extract
import numpy as np
from fit import dedupe
from sif import (
    ASSETS,
    BASE,
    VERSION,
    baseline,
    check_vectors,
    comparison,
    hash_file,
    load,
    predict_serialized,
    release,
    write,
)
from sif_samples import FACE_HASH, locate, session


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def polar(path):
    with zipfile.ZipFile(path) as z:
        for key in sorted(z.namelist()):
            if not key.endswith(".jpg"):
                continue
            number = int(Path(key).stem)
            # Fixed stride over exposures. Include the final exposure as well.
            if (number - 1) % 16 == 0 or number == 157:
                yield path.stem, z.read(key)


def flickr(path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=16, columns=["image"], use_threads=False
    ):
        for row in batch.column(0).to_pylist():
            yield None, row["bytes"]


def samples(sources, stream, detector, send):
    v12 = json.loads(BASE.read_text("utf8"))
    stats = Counter()
    rows = []
    for path in sources:
        for group, chunk in stream(path):
            stats["frames"] += 1
            bgr = cv.imdecode(np.frombuffer(chunk, dtype=np.uint8), cv.IMREAD_COLOR)
            if bgr is None:
                stats["invalid"] += 1
                continue
            h, w = bgr.shape[:2]
            if min(w, h) < 128 or max(w, h) > 2.23 * min(w, h):
                stats["layout"] += 1
                continue
            if max(w, h) > 1800:
                scale = 1800 / max(w, h)
                bgr = cv.resize(
                    bgr, (round(w * scale), round(h * scale)), interpolation=cv.INTER_AREA
                )
            result = extract.candidate(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
            if isinstance(result, str):
                stats[result] += 1
                continue
            sc = result["scene"]
            low, high = v12["bounds"]
            if (
                sc[4] - sc[0] < 25
                or sum(x < a or x > b for x, a, b in zip(sc, low, high, strict=True)) > 4
            ):
                stats["inactiveScene"] += 1
                continue
            face = locate(bgr, detector)
            if not face or abs(face["score"] - result["quality"]) > 0.00055:
                raise ValueError("Inconsistent locator result")
            x = send(bgr, face)
            gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
            digest = sha256(chunk).hexdigest()
            rows.append(
                {
                    "sif": x,
                    "author": group or digest,
                    "scene": sc,
                    "light": result["light"],
                    "bytesHash": digest,
                    "hash": extract.dhash(gray),
                    "mirror": extract.dhash(gray[:, ::-1]),
                }
            )
            stats["eligible"] += 1
            if x is None:
                stats["fallback"] += 1
    return rows, dict(stats)


def audit(args):
    modelpath = ASSETS / "sif-model.json"
    sif_model = json.loads(modelpath.read_text("utf8"))
    old = release()
    if sif_model["version"] != VERSION or sha(args.detector) != FACE_HASH:
        raise ValueError("Check frozen model and detector")
    cv.setNumThreads(1)
    extract.DETECTOR = args.detector.resolve(strict=True)
    protocol = []
    for source in args.reference:
        _, data = load(source, sif_model["features"])
        protocol.extend(data)
    existing = {r["bytesHash"] for r in protocol}
    results = {
        "version": VERSION,
        "modelDigest": hash_file(modelpath),
        "detector": FACE_HASH,
        "nearDuplicates": "Same-frame and mirrored dHash threshold 4 against the supplied face caches",
        "referenceFaces": len(protocol),
        "probe": "Archive numbers 1,17,...145 and 157, or entire Flickr shard",
        "fittedOnTheseImages": False,
    }
    if len(list(dedupe(protocol))) != len(protocol):
        raise ValueError("Reference contains duplicate frames")
    with session() as (contract, send):
        if contract["names"] != sif_model["features"]:
            raise ValueError("Model features changed")
        for dataset, sources, stream, grouping in (
            ("POLAR", sorted(args.source.glob("POLAR-*.zip")), polar, "archive"),
            (
                "flickr_portraits_uncaptioned",
                sorted(args.source.glob("flickr_portraits_uncaptioned-*.parquet")),
                flickr,
                "frame",
            ),
        ):
            if not sources:
                continue
            hashes = json.loads((args.source / (dataset + "-tree.json")).read_text("utf8"))
            expected = {
                Path(entry["path"]).name: entry["lfs"]["oid"]
                for entry in hashes
                if entry.get("lfs")
            }
            verified = {}
            for file in sources:
                name = file.name[len(dataset) + 1 :]
                digest = sha(file)
                if expected.get(name) != digest:
                    raise ValueError("File does not match its recorded archive")
                verified[name] = digest
            rows, stats = samples(sources, stream, args.detector, send)
            held = [r for r in dedupe(protocol + rows) if r["bytesHash"] not in existing]
            summary = {
                "aggregateBy": grouping,
                "inputBlobs": verified,
                "screen": stats,
                "afterDedup": len(held),
            }
            if held:
                before = baseline(held, old)
                after = predict_serialized(sif_model, held, before)
                details = comparison(held, old, before, after)
                details["groups"] = details.pop("authors")
                summary["metrics"] = details
                summary["maxNodeError"] = check_vectors(sif_model, held, before, after)
            print(
                dataset,
                stats,
                "unique",
                len(held),
                "gain",
                summary.get("metrics", {}).get("meanReductionVsPreviousPct"),
                flush=True,
            )
            results[dataset] = summary
    write(args.output, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("detector", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("reference", type=Path, nargs="+")
    audit(p.parse_args())
