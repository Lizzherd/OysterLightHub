"""Freeze a local MIT Scene Parsing Benchmark split before evaluating Eous.

Pass the original public ADEChallengeData2016.zip, or put the two verified
byte ranges from eous_fetch.js under the study folder. No network in this file.
"""

import argparse
import json
import os
import struct
import sys
import zlib
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
APOLLO = HERE.parent
PLAN_FILE = HERE / "eous_plan.json"
if Path(sys.argv[0]).stem.startswith("eous_"):
    for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[k] = "1"
sys.path.insert(0, str(APOLLO))
import cv2 as cv
import numpy as np
from registry import REGISTRY

if Path(sys.argv[0]).stem.startswith("eous_"):
    cv.setNumThreads(1)
PRIOR_NEAR = {6, 260, 670, 1857}
SPLIT_DIGESTS = {
    "train": "3b40d2f91a826b941bacca289124037a2fd691bd4da14faa4447d8f66aaa1efa",
    "development": "a932a398414691dbafe37d2425e0c0eee1d6b1dc9445469f388183287b06dd42",
    "audit": "64a5efea2487dfa0a3e6d3e570902acfd1ad580d3162f8af0d03e6752d3713a0",
}
DIR_OFFSET = 961539833
START = 790461442
STOP = 878869690
RANGES = {
    "directory.bin": (
        DIR_OFFSET,
        967382037,
        "d43af205ed4bc6deb52c32d83a2110735937688ef27f1e551f5442484d21ac04",
    ),
    "validation.bin": (START, STOP, "c1cd9071438c206dd7edf35e49f1b636d8fb592d54f28e56bb9ec3d03cfc0084"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text("utf8"))


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode("utf8")


def stamp(obj):
    return sha256(encode(obj)).hexdigest()


def write(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_bytes(encode(obj))
    temp.replace(path)


def verified_plan(job):
    plan = read(PLAN_FILE)
    require(plan["baseSha256"] == REGISTRY["ade2"]["sha256"], "Wrong scene model")
    require(
        stamp(plan) == "0999bf98dae64ba91ed903c996e978ef22dfbbae3c4aa30ca8a6befde1135856",
        "Review changed study plan",
    )
    src = job / "plan.json"
    if src.exists():
        require(plan == read(src), "Output belongs to another study")
    else:
        write(src, plan)
    return plan


def ranges(job, archive):
    def get(name):
        start, end, expected = RANGES[name]
        if archive:
            with archive.open("rb") as f:
                f.seek(start)
                data = f.read(end - start)
        else:
            data = (job / name).read_bytes()
        require(
            len(data) == end - start and sha256(data).hexdigest() == expected,
            "Incorrect MIT archive range",
        )
        return data

    data = get("validation.bin")
    with ZipFile(BytesIO(get("directory.bin"))) as z:
        members = {m.filename: m for m in z.infolist() if "/validation/" in m.filename}

    def member(name):
        row = members[name]
        o = row.header_offset + DIR_OFFSET - START
        require(0 <= o < len(data) - 30 and data[o : o + 4] == b"PK\x03\x04", "Unexpected ZIP header")
        a, b = struct.unpack_from("<HH", data, o + 26)
        require(data[o + 30 : o + 30 + a].decode() == name, "Unexpected archive member")
        start = o + 30 + a + b
        raw = data[start : start + row.compress_size]
        buf = zlib.decompress(raw, -15) if row.compress_type == 8 else raw
        require(len(buf) == row.file_size and zlib.crc32(buf) == row.CRC, "Invalid archive member")
        return buf

    return member


def hashes(jpeg):
    from PIL import Image

    bgr = cv.imdecode(np.frombuffer(jpeg, np.uint8), cv.IMREAD_COLOR)
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)

    def short(img):
        thumb = cv.resize(img, (9, 8), interpolation=cv.INTER_AREA)
        return int.from_bytes(np.packbits(thumb[:, 1:] > thumb[:, :-1]).tobytes(), "big")

    a, b = short(gray), short(gray[:, ::-1])
    with Image.open(BytesIO(jpeg)) as im:
        c = sha256(im.convert("RGB").tobytes()).hexdigest()
    return sha256(jpeg).hexdigest(), c, a, b


class Index:
    def __init__(self):
        self.exact = set()
        self.near = {}

    @staticmethod
    def parts(v):
        for p in [0, 12, 25, 38, 51]:
            yield p, (v >> p) & (4095 if p == 0 else 8191)

    def contains(self, item):
        raw, rgb, a, b = item
        if raw in self.exact or rgb in self.exact:
            return "exact"
        if any(
            (h ^ v).bit_count() <= 4 for v in (a, b) for p in self.parts(v) for h in self.near.get(p, ())
        ):
            return "dhash"
        return None

    def add(self, item):
        raw, rgb, a, b = item
        self.exact.update(x for x in (raw, rgb) if x)
        for v in (a, b):
            for part in self.parts(v):
                self.near.setdefault(part, set()).add(v)


def previous(root, prior):
    """Only load existing digests and official benchmark files, never personal photographs."""

    def rows(path):
        if path.is_file():
            with path.open(encoding="utf-8-sig") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)

    reference = set()
    for name in [
        "clean12-base-obs",
        "art-clean-obs",
        "clean12-external-obs",
        "odin13-train-obs",
        "odin13-blind-obs",
        "odin-next/independent244",
        "sif-next/direction",
    ]:
        for r in rows(root / (name + ".ndjson")):
            if r.get("hash") and r.get("mirror") and r.get("bytesHash"):
                reference.add((r["bytesHash"], "", int(r["hash"], 16), int(r["mirror"], 16)))
    for item in reference:
        prior.add(item)
    gear = {p.stem for p in (root / "gear-pixels").glob("*.npz")}
    manifest = root / "gpu-1223" / "aethon-12" / "manifest.json"
    if manifest.exists():
        gear.update(q["key"] for g in read(manifest)["groups"].values() for q in g)
    prior.exact.update(gear)
    public = root / "thor-next" / "apollo-boundaries" / "benchmark"
    reserved = list(rows(public / "manifest.ndjson"))
    for row in reserved:
        img = (public / row["image"]).resolve()
        require(img.is_relative_to(public.resolve()), "Unexpected benchmark path")
        b = img.read_bytes()
        require(sha256(b).hexdigest() == row["imageSha256"], "Prior reference changed")
        prior.add(hashes(b))
    for r in rows(root / "thor-next" / "photo-audit.ndjson"):
        prior.exact.add(r["digest"])
    return dict(observations=len(reference), aethonRgbKeys=len(gear), benchmarkImages=len(reserved))


def prepare(job, archive=None, root=None):
    from PIL import Image

    require(
        not job.resolve().is_relative_to(APOLLO.parent), "Store research data outside the repository"
    )
    job.mkdir(exist_ok=True, parents=True)
    plan = verified_plan(job)
    read_member = ranges(job, archive)
    excluded = set(plan["excludedValidationIds"])
    pool = sorted(range(1, 2001), key=lambda i: sha256(f"eous-1/{i:04}".encode()).digest())
    prior = Index()
    coverage = previous(root, prior) if root else {}
    used = Index()
    counts = Counter()
    masks = set()
    folder = job / "images"
    folder.mkdir(exist_ok=True)
    selected = []
    for i in pool:
        if i in excluded:
            counts["priorAuditPool"] += 1
            continue
        prefix = "ADEChallengeData2016/"
        key = f"ADE_val_{i:08}"
        jpeg = read_member(prefix + "images/validation/" + key + ".jpg")
        pair = hashes(jpeg)
        repeat = used.contains(pair)
        if repeat:
            counts[repeat] += 1
            continue
        mask = read_member(prefix + "annotations/validation/" + key + ".png")
        with Image.open(BytesIO(jpeg)) as image, Image.open(BytesIO(mask)) as label:
            width, height = image.size
            require(
                label.size == image.size and image.getexif().get(274, 1) == 1, "Inconsistent geometry"
            )
            gt = np.asarray(label)
            require(
                gt.shape == (height, width) and gt.dtype == np.uint8 and gt.max() <= 150,
                "Unexpected labels",
            )
            if (
                min(width, height) < 192
                or max(width, height) / min(width, height) > 3.5
                or (gt > 0).mean() < 0.25
            ):
                counts["sizeOrCoverage"] += 1
                continue
        m = sha256(mask).hexdigest()
        if m in masks:
            counts["duplicateMask"] += 1
            continue
        if i in PRIOR_NEAR or prior.contains(pair):
            counts["priorDatasetMatch"] += 1
            continue
        masks.add(m)
        used.add(pair)
        for ext, data in [(".jpg", jpeg), (".png", mask)]:
            dest = folder / (key + ext)
            if dest.exists():
                require(dest.read_bytes() == data, "Local record changed")
            else:
                dest.write_bytes(data)
        selected.append(dict(key=key, jpeg=pair[0], mask=m, width=width, height=height))

    groups = {}
    offset = 0
    for key, size in plan["order"]:
        groups[key] = selected[offset : offset + size]
        require(len(groups[key]) == size, "Insufficient eligible images")
        offset += size
    audit = dict(
        input=2000,
        excluded=dict(counts),
        unused=len(selected) - offset,
        content={k: stamp(g) for k, g in groups.items()},
        groups={k: len(g) for k, g in groups.items()},
    )
    require(
        audit["content"] == SPLIT_DIGESTS,
        "Unexpected study split. Do not reuse an existing release if prior samples changed.",
    )
    if (job / "manifest.json").exists():
        locked = read(job / "manifest.json")
        require(locked["audit"] == audit and locked["items"] == groups, "A frozen partition differs")
        if not coverage:
            coverage = locked["priorCoverage"]
        require(
            coverage == locked["priorCoverage"], "Historical comparison changed. Use a fresh directory"
        )
    else:
        write(job / "manifest.json", dict(audit=audit, items=groups, priorCoverage=coverage))
    print(audit, coverage, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--prior-root", type=Path)
    opts = cli.parse_args()
    prepare(opts.job, opts.archive, opts.prior_root)
