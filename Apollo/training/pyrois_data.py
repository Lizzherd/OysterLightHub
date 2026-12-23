"""Build image-isolated Pyrois splits from locally acquired, verified archives.

No images, source keys, per-image votes, locations or embeddings are exported.
Splitting uses no model inference. The native YuNet crop is selected later
from each RGB image without consulting its annotation.
"""

import argparse
import hashlib
import json
import re
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

SEED = 123217
LAPA = "15d3a4fc58d008f79ec2c22c1042fcda200c0198daf567665a3781852c603ed8"
FACE = "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16"
LOCATOR = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
HERE = Path(__file__).resolve().parent
VERSION = "1.0.0-rc.1"
DEV_IMAGES = 500
TRAIN_IMAGES = 6000
SYNTHETIC = "8db2a60ed2c01f308e0986637bc956f9409be8875c5f8254c82502ecdd0e5f23"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(
        (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf8")
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def image(buf, mode):
    rgb = cv.imdecode(np.frombuffer(buf, np.uint8), mode)
    if rgb is None:
        raise ValueError("Invalid image")
    return rgb


def rank(name):
    return digest(f"{SEED}/{name}".encode())


def lapa_archive(root):
    """Repackage selected byte streams. Never extract source archive paths."""
    origin = root / "LaPa.tar.gz"
    if sha(origin) != LAPA:
        raise ValueError("Unexpected LaPa version")
    dest = root / "lapa-pairs.zip"
    if dest.is_file():
        return dest
    tmp = dest.with_suffix(".tmp")
    seen = defaultdict(set)
    with (
        tarfile.open(origin, "r|gz", bufsize=1024**2) as f,
        ZipFile(tmp, "w", allowZip64=True) as z,
    ):
        for e in f:
            if not e.isfile() or "/landmarks/" in e.name:
                continue
            match = re.fullmatch(
                r"LaPa/(train|test|val)/(images|labels)/([\w.-]+)\.(jpg|png)", e.name
            )
            if not match or not 10 < e.size < 40 * 1024 * 1024:
                raise ValueError(f"Unexpected LaPa member type: {e.name!r}")
            part, kind, key, ext = match.groups()
            name = f"{part}/{key}"
            if (kind == "labels") != (ext == "png") or ext in seen[name]:
                raise ValueError("Invalid LaPa layout")
            seen[name].add(ext)
            z.writestr(name + "." + ext, f.extractfile(e).read())
    if not all(v == {"jpg", "png"} for v in seen.values()):
        raise ValueError("Unpaired LaPa images")
    tmp.replace(dest)
    return dest


class DuplicateCheck:
    """Reject exact bytes and near duplicates at <=4/64 dHash disagreement."""

    def __init__(self):
        self.blocks = defaultdict(set)
        self.known = set()

    def bins(self, code):
        for shift, mask in [(0, 4095), (12, 8191), (25, 8191), (38, 8191), (51, 8191)]:
            yield (shift, (code >> shift) & mask)

    def apply(self, b):
        checksum = digest(b)
        gray = image(b, cv.IMREAD_REDUCED_GRAYSCALE_4)
        codes = []
        for view in [gray, gray[:, ::-1]]:
            s = cv.resize(view, (9, 8), interpolation=cv.INTER_AREA)
            code = int.from_bytes(np.packbits(s[:, 1:] > s[:, :-1]).tobytes(), "little")
            codes.append(code)
        reason = None
        if checksum in self.known:
            reason = "duplicate"
        elif any(
            (code ^ known).bit_count() <= 4
            for code in codes
            for key in self.bins(code)
            for known in self.blocks.get(key, ())
        ):
            reason = "perceptual"
        # Conservatively reserve even the hashes of removed images.
        self.known.add(checksum)
        for code in codes:
            for key in self.bins(code):
                self.blocks[key].add(code)
        return checksum, reason


def source_key(key):
    base = key.split("/")[-1]
    numeric = re.fullmatch(r"(?:(?:HELEN|AFW)_)?(\d+)_\d+(?:_\d+)?", base)
    if numeric:
        return numeric.group(1)
    same_source = re.fullmatch(r"(LFPW_image_(?:test|train)_\d+|IBUG_image_\d+)(?:_\d+){1,2}", base)
    if not same_source:
        raise ValueError("Unrecognized source key format")
    return same_source.group(1)


def split(root):
    cv.setNumThreads(1)
    archive = lapa_archive(root)
    selected = defaultdict(list)
    stats = {}
    occupied = set()
    dedup = DuplicateCheck()
    with ZipFile(archive) as f:
        for part in ["test", "val", "train"]:
            names = sorted(
                [n[:-4] for n in f.namelist() if n.startswith(part + "/") and n.endswith(".jpg")],
                key=rank,
            )
            tally = Counter(input=len(names))
            sources = set()
            for key in names:
                # LaPa's suffix is a face/crop index. Reserve the entire original
                # photograph in its first split. These are not person IDs.
                base = source_key(key)
                checksum, reason = dedup.apply(f.read(key + ".jpg"))
                sources.add(base)
                if base in occupied:
                    tally["otherSplitSource"] += 1
                    continue
                if reason:
                    tally[reason] += 1
                    continue
                selected[part].append(
                    {"key": key, "image": checksum, "mask": digest(f.read(key + ".png"))}
                )
            occupied |= sources
            stats[part] = {"kept": len(selected[part]), "sources": len(sources), **dict(tally)}
            print(part, stats[part], flush=True)
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        for k in ["image", "mask"]:
            if {r[k] for r in selected[a]} & {r[k] for r in selected[b]}:
                raise ValueError(f"Overlapping {k} bytes")
    write(root / "real.json", {"sha256": LAPA, "counts": stats, "items": selected})


def unique_sources(records):
    seen = set()
    result = []
    for r in records:
        src = source_key(r["key"])
        if src not in seen:
            result.append(r)
            seen.add(src)
    return result


def synthetic(root, expected):
    path = root / "synthetic1000.zip"
    if expected != SYNTHETIC or sha(path) != expected:
        raise ValueError("Unexpected FaceSynthetics archive")
    with ZipFile(path) as f:
        names = sorted({n[:-4] for n in f.namelist() if re.fullmatch(r"[0-9]+\.png", n)}, key=rank)
        if len(names) != 1000:
            raise ValueError("Unexpected number of frames")
        indexes = DuplicateCheck()
        rows = []
        for key in names:
            checksum, reason = indexes.apply(f.read(key + ".png"))
            if reason:
                continue
            rows.append({"key": key, "image": checksum, "mask": digest(f.read(key + "_seg.png"))})
    write(
        root / "synthetic.json",
        {
            "sha256": expected,
            "counts": {"input": len(names), "kept": len(rows)},
            "items": {"synthetic": rows},
        },
    )
    print("Synthetic", len(rows), flush=True)


def rows(root, part):
    synthetic = part == "synthetic"
    meta = read(root / ("synthetic.json" if synthetic else "real.json"))
    if meta["sha256"] != (SYNTHETIC if synthetic else LAPA):
        raise ValueError("Manifest version mismatch")
    prepared = meta["items"][part]
    if part == "train":
        prepared = unique_sources(prepared)[:TRAIN_IMAGES]
    elif part == "val":
        prepared = unique_sources(prepared)[:DEV_IMAGES]
    return prepared


def archive(root, part):
    return ZipFile(root / ("synthetic1000.zip" if part == "synthetic" else "lapa-pairs.zip"))


def decode(f, item, part, *, masks=True):
    key = item["key"]
    syn = part == "synthetic"
    buf = f.read(key + (".png" if syn else ".jpg"))
    if digest(buf) != item["image"]:
        raise ValueError("Image mismatch")
    bgr = image(buf, cv.IMREAD_COLOR)
    rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    if not masks:
        return rgb
    raw = f.read(key + ("_seg.png" if syn else ".png"))
    if digest(raw) != item["mask"]:
        raise ValueError("Mask mismatch")
    label = image(raw, cv.IMREAD_UNCHANGED)
    if label.shape != rgb.shape[:2] or label.dtype != np.uint8:
        raise ValueError("Mask not aligned with RGB")
    if (not syn and label.max() > 10) or (syn and np.any((label > 18) & (label != 255))):
        raise ValueError("Mask ID outside source taxonomy")
    return rgb, label


def detect(root, part):
    import os
    import sys

    os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
    sys.path.insert(0, str(HERE.parent))
    import inference
    from registry import model_path

    if sha(model_path("locator")) != LOCATOR:
        raise ValueError("Unexpected detector")
    engine = inference.Models(adapters=False)
    collected = rows(root, part)
    hits = 0
    ticks = 0
    tstart = time.monotonic()
    with archive(root, part) as f:
        for item in collected:
            rgb = decode(f, item, part, masks=False)
            candidates = engine.faces(rgb)
            item["det"] = list(candidates[0]) if candidates else None
            hits += int(bool(candidates))
            ticks += 1
            if ticks % 1000 == 0:
                print(
                    "Located",
                    part,
                    ticks,
                    hits,
                    round(time.monotonic() - tstart, 2),
                    flush=True,
                )
    write(
        root / f"located-{part}.json",
        {
            "version": VERSION,
            "source": part,
            "detector": LOCATOR,
            "detected": hits,
            "images": len(collected),
            "rows": collected,
        },
    )
    print(part, len(collected), hits, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["real", "synthetic", "detect"])
    p.add_argument("lab", type=Path)
    p.add_argument("--digest")
    p.add_argument("--split", choices=["train", "val", "test", "synthetic"])
    args = p.parse_args()
    if args.stage == "real":
        split(args.lab)
    elif args.stage == "synthetic":
        synthetic(args.lab, args.digest)
    elif args.split:
        detect(args.lab, args.split)
    else:
        for part in ["train", "val", "test", "synthetic"]:
            detect(args.lab, part)


if __name__ == "__main__":
    main()
