"""Review selected interior samples on two private COS holdouts.

Only the protocol and aggregate checks leave the research directory. The
reader never exports source IDs, links, detections, labels or source pixels.
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import inference
import pyrois_data as data
from inference import cv, np

PROTOCOL = "0e33f3a0d051ce2102f693abf0ac21c4fe7c064dcbbd4cab2e304c35b6955ce0"
PLAN = HERE / "pyrois_cos_plan.json"
CFG = data.read(PLAN)
VERSION = "1.1.0-rc.1"
inference.THREADS = 1
cv.setNumThreads(1)
SIDE = 192


def digest(path):
    return data.digest(path.read_bytes().replace(b"\r\n", b"\n"))


def inputs(root):
    if digest(PLAN) != PROTOCOL or inference.compute.MODE != "cpu":
        raise ValueError("Wrong protocol or backend")
    photos = []
    fields = ("id", "author", "work")
    previous = {k: set() for k in fields}
    for source, expected in CFG["sources"].items():
        parent = root / "sif-next" / source
        files = [parent / name for name in ("global.ndjson", "global-obs.ndjson")]
        if [digest(f) for f in files] != expected:
            raise ValueError("Different holdout")
        combined = [list(map(json.loads, f.read_text("utf8").splitlines())) for f in files]
        for k in fields:
            present = {row[k] for row in combined[0]}
            if present & previous[k]:
                raise ValueError("Shared group")
            previous[k] |= present
        for row, obs in zip(*combined, strict=True):
            if (
                not row["singleFrameChecked"]
                or row["source"] != "mys"
                or any(row[k] != obs[k] for k in fields)
            ):
                raise ValueError("Unexpected source or screening status")
            path = (root / row["file"]).resolve()
            if not path.is_relative_to(root.resolve()) or data.sha(path) != obs["bytesHash"]:
                raise ValueError("Invalid photo")
            photos.append({"source": source, "file": path, "author": row["author"]})
    if len(photos) != 404:
        raise ValueError("Incomplete holdout")
    return photos


def photo(entry):
    raw = data.image(entry["file"].read_bytes(), cv.IMREAD_COLOR)
    h, w = raw.shape[:2]
    if max(h, w) > 1024:
        scale = 1024 / max(w, h)
        raw = cv.resize(raw, (round(w * scale), round(h * scale)), interpolation=cv.INTER_AREA)
    return cv.cvtColor(raw, cv.COLOR_BGR2RGB)


def crop(rgb, det):
    x, y, w, h, _ = det
    return inference.crop_square(rgb, x, y - 0.035 * h, 1.68 * max(w, h))


def prepare(root, photos, dest):
    if (dest / "faces.json").exists():
        raise FileExistsError("Use a new directory")
    model = inference.Models(adapters=False)
    rows = []
    counter = Counter()
    for idx, entry in enumerate(photos):
        rgb = photo(entry)
        tracks = model.faces(rgb)
        if not tracks or tracks[0][2] < 48:
            counter["noDetection" if not tracks else "small"] += 1
            continue
        det = tracks[0]
        square = crop(rgb, det)[0]
        card = cv.resize(
            square,
            (SIDE, SIDE),
            interpolation=cv.INTER_AREA if len(square) >= SIDE else cv.INTER_LINEAR,
        )
        out = dest / f"crop-{len(rows):04d}.png"
        out.write_bytes(cv.imencode(".png", card[:, :, ::-1])[1].tobytes())
        rows.append({"sourceRow": idx, "det": det, "sha": data.digest(square.tobytes())})
    data.write(dest / "faces.json", {"protocol": PROTOCOL, "excluded": dict(counter), "rows": rows})
    print("Crops", len(rows), dict(counter), flush=True)


# This lock was recorded after RGB-only screening and before any part prediction.
FROZEN = {
    "faces.json": "27b7d6d63188533b44211501cf5b8f53a2e216a283862f66caefeebb0636b15c",
    "marks.json": "e84772150f1312c6fccaa1185e0bc7d5b2943d2c4c1161166fc0a02a394ba56c",
}


def reference(entry, side, inside, *, eyes=False):
    # Rasterise directly on native pixel centres, without expanding an
    # uncertain sample to fill missing support on a low-resolution crop.
    yy, xx = np.ogrid[:side, :side]
    u = (xx + 0.5) * SIDE / side - 0.5
    v = (yy + 0.5) * SIDE / side - 0.5
    occupied = np.zeros((side, side), bool)
    result = {}
    omitted = 0
    for key, disks in entry.items():
        if not disks or key not in CFG["categories"] and not (eyes and key == "eyeControl"):
            raise ValueError("Unknown annotation")
        active = np.zeros_like(occupied)
        for x, y, r in disks:
            if not (0 <= x < SIDE and 0 <= y < SIDE and 0 < r <= 10):
                raise ValueError("Invalid mark")
            mask = (u - x) ** 2 + (v - y) ** 2 <= r * r
            if not mask[inside].any():
                omitted += 1
            active |= mask
        if (occupied & active).any():
            raise ValueError("Overlapping categories")
        occupied |= active
        if active[inside].any():
            result[key] = active[inside]
    return result, omitted


def project(z, det, side, where, inside):
    labels, scores = inference.paste_scores(z.copy(), side, side)
    seg = labels[inside].copy()
    fx, fy, fw, fh, _ = det
    x0, y0 = where[1].start, where[0].start
    yy, xx = np.ogrid[: seg.shape[0], : seg.shape[1]]
    prior = ((xx + x0 - fx) / fw) ** 2 + ((yy + y0 - fy) / fh) ** 2
    gate = np.where(np.isin(seg, (9, 14, 15, 17, 18)), 1.05, 0.64)
    unknown = (scores[inside] <= 0.38) | (prior >= gate) | (seg == 0) | (seg == 16)
    seg[unknown] = 0
    return seg


def counts(labels):
    return {
        "total": int(labels.size),
        "face": int(np.isin(labels, [1, 2, 3, 4, 5, 10, 11, 12, 13]).sum()),
        "skin": int(np.count_nonzero(labels == 1)),
        "hair": int(np.count_nonzero(labels == 17)),
        "glasses": int(np.count_nonzero(labels == 6)),
        "headwear": int(np.count_nonzero(labels == 18)),
        "unknown": int(np.count_nonzero(labels == 0)),
    }


def aggregate(rows):
    totals = Counter()
    by_author = defaultdict(list)
    for row in rows:
        totals.update(row["counts"])
        by_author[row["author"]].append(row["counts"]["face"] / row["counts"]["total"])
    if not rows:
        return {"images": 0, "authors": 0}
    matched = rows[0]["category"]
    focus = {
        "fringe": "hair",
        "headpiece": "headwear",
        "glasses": "glasses",
        "cheekControl": "skin",
    }.get(matched)
    return {
        "images": len(rows),
        "authors": len(by_author),
        "pixels": dict(totals),
        "facePixelShare": totals["face"] / totals["total"],
        "faceShareAuthorMean": float(np.mean([np.mean(v) for v in by_author.values()])),
        "faceShareImageMean": float(np.mean([v for group in by_author.values() for v in group])),
        "unknownShare": totals["unknown"] / totals["total"],
        "matchedClass": focus,
        "matchedShare": totals[focus] / totals["total"] if focus else None,
    }


def summarize(rows):
    keys = ["allOcclusions"] + CFG["categories"]
    return {key: aggregate([r for r in rows if r["category"] == key]) for key in keys}


def check_marks(dest):
    if any(digest(dest / k) != value for k, value in FROZEN.items()):
        raise ValueError("Unfrozen visual review")
    faces = data.read(dest / "faces.json")
    if faces["protocol"] != PROTOCOL:
        raise ValueError("Different protocol")
    labels = data.read(dest / "marks.json")
    if len(labels) != 56 or any(
        "cheekControl" not in entry or len(entry) < 2 for entry in labels.values()
    ):
        raise ValueError("Missing control")
    return faces, labels


def evaluate(photos, dest):
    import pyrois

    faces, marks = check_marks(dest)
    net = inference.Models(adapters=False)
    counts_in = Counter()
    scored = defaultdict(list)
    omitted = 0
    for key, entry in marks.items():
        item = faces["rows"][int(key)]
        src = photos[item["sourceRow"]]
        rgb = photo(src)
        square, where, inside = crop(rgb, item["det"])
        if data.digest(square.tobytes()) != item["sha"]:
            raise ValueError("Source changed")
        side = len(square)
        masks, skipped = reference(entry, side, inside)
        omitted += skipped
        if len(masks) != len(entry):
            raise ValueError("No surviving samples for category")
        masks["allOcclusions"] = np.logical_or.reduce(
            [mask for name, mask in masks.items() if name != "cheekControl"]
        )
        z = net.face_scores(square)
        alt = pyrois.refine(z, square, experiment=VERSION)
        if alt is None:
            raise ValueError("No candidate")
        counts_in.update({k: len(v) for k, v in entry.items()})
        for role, logits in [("base", z), ("candidate", alt)]:
            prediction = project(logits, item["det"], side, where, inside)
            for name, mask in masks.items():
                scored[role].append(
                    {
                        "category": name,
                        "source": src["source"],
                        "author": src["author"],
                        "counts": counts(prediction[mask]),
                    }
                )
    if net.devices() != {"face": "CPU"}:
        raise ValueError("Unplanned device")
    result = {
        "protocol": PROTOCOL,
        "lock": FROZEN,
        "version": CFG["id"],
        "candidate": VERSION,
        "candidateSha256": pyrois.EXPERIMENTS[VERSION],
        "source": "Private, author-disjoint public MiYouShe COS holdouts. No user photographs.",
        "screened": len(photos),
        "detected": len(faces["rows"]),
        "excluded": faces["excluded"],
        "reviewedCrops": len(faces["rows"]),
        "markedPhotos": len(marks),
        "disks": dict(counts_in),
        "emptyDisks": omitted,
        "devices": net.devices(),
        "weightsChanged": False,
        "runtimeDefault": False,
        "meaning": "Fraction of visually sampled occluder interiors assigned face labels, not segmentation accuracy. Face labels include skin and features. Count unknown assignments separately. Missing labels, transparent lenses, tiny frame alignment, absent detections and body fusion are outside this test.",
        "summary": {role: summarize(rows) for role, rows in scored.items()},
        "withinSource": {
            k: {
                role: summarize([r for r in rows if r["source"] == k])
                for role, rows in scored.items()
            }
            for k in CFG["sources"]
        },
    }
    data.write(dest / "pyrois_cos_review.json", result)
    print("Reviewed", len(marks), "empty disks", omitted)
    for name, g in result["summary"]["base"].items():
        m = result["summary"]["candidate"][name]
        print(
            name,
            g["images"],
            g["authors"],
            g["pixels"]["total"],
            round(g["facePixelShare"], 4),
            round(m["facePixelShare"], 4),
            round(m["faceShareAuthorMean"], 4),
            round(m["unknownShare"], 4),
            m["matchedShare"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["crops", "audit"])
    args = parser.parse_args()
    dest = args.root / "pyrois-lab" / "private-cos"
    dest.mkdir(exist_ok=True)
    photos = inputs(args.root)
    if args.stage == "crops":
        prepare(args.root, photos, dest)
    else:
        evaluate(photos, dest)
