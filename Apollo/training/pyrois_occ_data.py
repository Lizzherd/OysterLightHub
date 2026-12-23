"""Local crop preparation, cross-source image isolation and split locking.

Prepare only the private cache. No learned predictor is opened to select
images. All class information comes from dataset annotations or a visual
screen of plain RGB before training. Never publish cards or split rows.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import pyrois_occ_baseline as base
import pyrois_occ_cos as co
from pyrois_guard_data import data, digest
from pyrois_review_disjoint import reservations

CLASSES = ("bare_face", "beard", "face_blocked", "face_mask")
PAIRED = "perke986-face-mask-segmentation-dataset.zip"
OLD = "calibration"
NEW = "cos"
MASK = "mask"
PUBLISH = ("train", "validation", "provider_test", OLD, MASK, NEW)


def photo_decode(b):
    rgb = data.image(b, cv.IMREAD_COLOR)
    h, w = rgb.shape[:2]
    if max(h, w) > 1024:
        s = 1024 / max(h, w)
        rgb = cv.resize(rgb, (round(w * s), round(h * s)), interpolation=cv.INTER_AREA)
    return cv.cvtColor(rgb, cv.COLOR_BGR2RGB), (w, h)


def decode_cover(buf, shape, det, original):
    seg = data.image(buf, cv.IMREAD_UNCHANGED)
    if seg.shape[:2][::-1] != original or seg.ndim != 3 or seg.shape[2] not in (3, 4):
        return None
    mask = seg[..., :3].min(2) > 200
    if seg.shape[-1] == 4:
        mask &= seg[..., 3] > 127
    mask = cv.resize(mask.astype(np.uint8), shape[::-1], interpolation=cv.INTER_NEAREST_EXACT)
    y, x = np.ogrid[: shape[0], : shape[1]]
    cx, cy, w, h, _ = det
    core = ((x + 0.5 - cx) / (0.39 * w)) ** 2 + ((y + 0.5 - cy - 0.04 * h) / (0.42 * h)) ** 2 <= 1
    return float(mask[core].mean()) if core.any() else 0.0


def entries(root):
    """Priority order is independent COS, calibration COS, masks then training."""
    for rec in base.records(root):
        ex = base.example(root, rec)
        rgb = ex["rgb"]
        yield (
            NEW,
            rec["entry"]["sha"],
            rgb,
            rec["det"],
            rec["label"],
            None,
            rec["author"],
            rec["index"],
            rec["entry"]["source"],
        )
    for ex in base.review.marked(root):
        yield (
            OLD,
            ex["sha"],
            ex["rgb"],
            ex["det"],
            ex["reference"],
            None,
            ex["author"],
            ex["index"],
            "old",
        )
    lab = root / "pyrois-lab" / co.DIR
    for src, path, sha in [
        (MASK, lab / PAIRED, co.CFG["data"]["masks"]),
        ("provider", lab / "adsawe.zip", base.SOURCE),
    ]:
        if data.sha(path) != sha:
            raise ValueError("Unexpected public archive")
        with ZipFile(path) as z:
            names = z.namelist()
            covers = {
                Path(n).stem: n
                for n in names
                if n.endswith(".png") and Path(n).parent.name == "masks"
            }
            if src == MASK and len(covers) != 222:
                raise ValueError("Unpaired references")
            for i, name in enumerate(sorted(names, key=co.rank)):
                f = Path(name)
                if f.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                    continue
                if src == MASK and f.parent.name != "images":
                    continue
                tag = f.parent.name
                if src == "provider" and tag not in CLASSES:
                    continue
                raw = z.read(name)
                rgb, orig = photo_decode(raw)
                evidence = (z.read(covers[f.stem]), orig) if src == MASK else None
                code = 2 if src == MASK else CLASSES.index(tag)
                yield src, data.digest(raw), rgb, None, code, evidence, None, i, src


def sparse(root):
    """All prior COS frames for extra geometric checks against new photos."""
    for entry in reservations(root):
        yield entry["file"]
    first = co.prior.eligible(root)[0][: co.old.CFG["first"]]
    for row in first:
        if data.sha(row["file"]) != row["sha"]:
            raise ValueError("Changed earlier image")
        yield row["file"]


def sift(folder, rows, key, prior=()):
    cv.setRNGSeed(37831)
    files = list(prior)
    offset = len(files)
    files.extend((folder / row[key]) for row in rows)
    group = ["former"] * offset + [row["source"] for row in rows]
    features = []
    for i, f in enumerate(files):
        features.append(co.nd.describe((folder, {"file": f})))
        if (i + 1) % 1000 == 0:
            print(key, i + 1, "geometry descriptors", flush=True)
    counts = Counter()
    omit = set()
    for i, j, mirror in co.nd.candidates(features):
        if i < offset:
            continue
        if offset and (j >= offset or group[i] != NEW):
            continue
        counts["candidates"] += 1
        a, b = [co.nd.image(folder, {"file": files[k]}) for k in (i, j)]
        if co.nd.compare(cv.flip(a, 1) if mirror else a, b):
            counts["matchedPairs"] += 1
            counts["crossGroup" if group[i] != group[j] else "withinGroup"] += 1
            omit.add(i - offset)
    return omit, dict(counts)


def write_card(path, img):
    raw = cv.imencode(".png", img[:, :, ::-1])[1].tobytes()
    path.write_bytes(raw)
    return data.digest(raw)


def collect(root):
    co.verify()
    cv.setNumThreads(1)
    co.inference.THREADS = 1
    work = root / "pyrois-lab" / co.DIR
    dest = work / "raw.json"
    if dest.exists():
        raise ValueError("Already prepared")
    cache = work / "cards"
    cache.mkdir(exist_ok=True)
    model = co.inference.Models(adapters=False)
    table = defaultdict(Counter)
    checks = co.Index()
    rows = []
    for n, (source, sha, rgb, det, tag, reference, author, i, platform) in enumerate(
        entries(root), 1
    ):
        if n % 300 == 0:
            print("screened", n, flush=True)
        summary = table[source]
        summary["source"] += 1
        if det is None:
            state, det, _ = co.detect(model, rgb)
            if det is None or (state == "multiple" and source == "provider"):
                summary[state] += 1
                continue
        if source == MASK:
            frac = decode_cover(reference[0], rgb.shape[:2], det, reference[1])
            if frac is None:
                summary["misaligned"] += 1
                continue
            if frac < 0.01:
                summary["noFaceMaskOverlap"] += 1
                continue
        square = co.cos.crop(rgb, det)[0]
        card = co.resize(square)
        codes = [
            *co.hashes(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)),
            *co.hashes(cv.cvtColor(card, cv.COLOR_RGB2GRAY)),
        ]
        drop = checks.check(sha, codes)
        checks.add(sha, codes)
        if drop:
            summary[drop] += 1
            continue
        idx = len(rows)
        file = f"cards/roi-{idx:05}.png"
        scene = f"cards/frame-{idx:05}.png"
        h, w = rgb.shape[:2]
        size = min(1.0, 400 / max(h, w))
        write_card(
            work / scene,
            cv.resize(rgb, (round(w * size), round(h * size)), interpolation=cv.INTER_AREA),
        )
        key = write_card(work / file, card)
        rows.append(
            {
                "source": source,
                "label": tag,
                "account": author,
                "i": i,
                "sha": sha,
                "platform": platform,
                "file": file,
                "scene": scene,
                "digest": key,
            }
        )
    if {k: v["source"] for k, v in table.items()} != {
        NEW: 216,
        OLD: 136,
        MASK: 222,
        "provider": 3091,
    }:
        raise ValueError("Wrong source counts")
    info = {
        "plan": co.LOCK,
        "code": digest(Path(__file__)),
        "marks": base.SCREEN,
        "oldMarks": base.review.LOCK,
        "publicArchive": base.SOURCE,
        "publicClassExclusions": {"incorrect_mask": 767},
        "counts": {k: dict(v) for k, v in table.items()},
    }
    data.write(dest, {"input": info, "rows": rows})
    print("prepared", info["counts"], flush=True)


def partition(rows):
    result = []
    for r in rows:
        if r["source"] != "provider":
            result.append({**r, "part": r["source"]})
    for tag in range(len(CLASSES)):
        group = sorted(
            [r for r in rows if r["source"] == "provider" and r["label"] == tag],
            key=lambda r: co.rank(r["sha"]),
        )
        for j, r in enumerate(group):
            stage = (
                "train"
                if j < len(group) * 3 // 5
                else ("validation" if j < len(group) * 4 // 5 else "provider_test")
            )
            result.append({**r, "part": stage})
    return result


def groups(root):
    co.verify()
    work = root / "pyrois-lab" / co.DIR
    dest = work / "groups.json"
    if dest.exists():
        raise ValueError("Split locked")
    cv.setNumThreads(1)
    raw = data.read(work / "raw.json")
    views = raw["rows"]
    if raw["input"]["plan"] != co.LOCK or raw["input"]["code"] != digest(Path(__file__)):
        raise ValueError("Different preparation")
    omitted = set()
    metrics = {}
    for field in ("scene", "file"):
        discard, counts = sift(work, views, field)
        omitted.update(discard)
        metrics[field] = counts
    earlier = list(sparse(root))
    # SIFT's image reader confines all paths to its first argument.
    candidates = [
        {**r, "scene": (work / r["scene"]).relative_to(root).as_posix()}
        for r in views
        if r["source"] == NEW
    ]
    if candidates and any(v["source"] != NEW for v in views[: len(candidates)]):
        raise ValueError("Unexpected priority")
    omit, stats = sift(root, candidates, "scene", earlier)
    omitted.update(omit)
    metrics["pastScenes"] = {**stats, "earlier": len(earlier)}
    kept = partition([r for i, r in enumerate(views) if i not in omitted])
    for k in ["sha", "digest"]:
        if len({r[k] for r in kept}) != len(kept):
            raise ValueError("Image reuse")

    def accounts(part):
        return {r["account"] for r in kept if r["part"] == part}

    if accounts(NEW) & accounts(OLD):
        raise ValueError("Shared external account")
    columns = {}
    for part in PUBLISH:
        items = [r for r in kept if r["part"] == part]
        columns[part] = {
            "count": len(items),
            "accounts": len({r["account"] for r in items if r["account"]}),
            "labels": dict(Counter(str(r["label"]) for r in items)),
        }
    header = {
        "input": raw["input"],
        "selection": columns,
        "geometry": metrics,
        "duplicates": dict(Counter(views[i]["source"] for i in omitted)),
        "matcher": digest(Path(co.nd.__file__)),
        "priorPlan": co.old.LOCK,
    }
    data.write(dest, {"header": header, "rows": kept})
    print("split", columns, metrics, "digest", digest(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["collect", "groups"])
    args = parser.parse_args()
    (collect if args.phase == "collect" else groups)(args.root)
