"""Private image partition for Thor 1.4.

Exclude byte-identical files, mirrored dHash at distance <=4, original author
holdouts, ADE public validation and previous Open Images photographs. Never
compute target measurements when building this index.
"""

import argparse
import struct
import sys
import zlib
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import surface_candidate as old
from extract import dhash
from thor_open import write_rows

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Apollo" / "training"))
from eous_data import Index, ranges, require

PLAN = "eb2cfbacdd343bc93125187fdf513252fda12f4115c2d78bcabb95b6cbdd4e72"
SOURCES = [old.MAIN, old.ART, old.EXTERNAL, "odin13-train", "odin13-blind", "odin13-incremental-check"]
HASHES = {
    "directory.bin": "d43af205ed4bc6deb52c32d83a2110735937688ef27f1e551f5442484d21ac04",
    "pictures.bin": "de83ea283c0f8861256988313ac1da988ed690cd8f1aded7aa8cf19b3d69f1f4",
    "masks.bin": "001cfa4801755018c822600cb3db4f0e419125036cb8eb9df54c565f881fb427",
}
OFFSET = 961539833
MASK_OFFSET = 878869299
PREFIX = "ADEChallengeData2016/"


def digest(path):
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan():
    path = HERE / "thor14_plan.json"
    require(
        sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PLAN, "Changed study protocol"
    )
    spec = old.load(path)
    require(
        sha256((old.ASSETS / "thor.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == spec["sha256"],
        "Thor reference changed",
    )
    require(spec["data"]["targets"] == old.TARGETS, "Wrong target order")
    return spec


def source_partition(category):
    slot = int(sha256(("thor14/group/" + category).encode()).hexdigest(), 16) % 100
    return "train" if slot < 65 else "development" if slot < 82 else "audit"


def archive(job):
    """Use offset-checked members of the pinned MIT ZIP. Do not extract paths."""
    for name, expected in HASHES.items():
        require(digest(job / name) == expected, "Changed ADE training archive")
    with ZipFile(BytesIO((job / "directory.bin").read_bytes())) as z:
        members = {m.filename: m for m in z.infolist()}
    chunks = [np.memmap(job / key, mode="r", dtype=np.uint8) for key in ("pictures.bin", "masks.bin")]

    def read(key):
        name = PREFIX + key
        row = members[name]
        absolute = row.header_offset + OFFSET
        mask = absolute >= MASK_OFFSET
        start = absolute - (MASK_OFFSET if mask else 0)
        data = chunks[int(mask)]
        require(
            0 <= start < len(data) - 30 and bytes(data[start : start + 4]) == b"PK\x03\x04",
            "Invalid header",
        )
        n, e = struct.unpack_from("<HH", data, start + 26)
        require(bytes(data[start + 30 : start + 30 + n]).decode() == name, "Unexpected member")
        offset = start + 30 + n + e
        compressed = data[offset : offset + row.compress_size]
        raw = zlib.decompress(compressed, -15) if row.compress_type == 8 else bytes(compressed)
        require(len(raw) == row.file_size and zlib.crc32(raw) == row.CRC, "Changed image or annotation")
        return raw

    names = [
        k.rsplit("/", 1)[-1][:-4]
        for k, r in members.items()
        if k.startswith(PREFIX + "images/training/")
        and k.endswith(".jpg")
        and r.header_offset + OFFSET < len(chunks[0])
    ]
    require(len(names) == 8000 and len(set(names)) == 8000, "Training source changed")
    return names, read


def signature(raw):
    bgr = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    require(bgr is not None, "Unreadable public input")
    mono = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    return (sha256(raw).hexdigest(), "", int(dhash(mono), 16), int(dhash(mono[:, ::-1]), 16)), mono.shape


def portrait_partition(source, author):
    if source == SOURCES[-1]:
        return "audit"
    if source == "odin13-blind":
        return "oldBlind"
    group = old.split(source, author)
    return "development" if group == "validation" else group


def portrait_source(root, source):
    return root / (
        "odin-next/independent244.ndjson" if source == SOURCES[-1] else source + "-obs.ndjson"
    )


def previous(root):
    index = Index()
    authors = {}
    works = {}
    seen = set()
    counts = Counter()
    keys = {}
    for source in SOURCES:
        for r in old.records(portrait_source(root, source)):
            part = portrait_partition(source, r["author"])
            require(
                r["id"] not in seen
                and authors.setdefault(r["author"], part) == part
                and works.setdefault(r["work"], r["author"]) == r["author"],
                "Portrait identity overlap",
            )
            seen.add(r["id"])
            pair = (r["bytesHash"], "", int(r["hash"], 16), int(r["mirror"], 16))
            require(not index.contains(pair), "Portrait near duplicate")
            index.add(pair)
            counts[part] += 1
            keys.setdefault(part, []).append([r["id"], r["author"], r["bytesHash"]])
    n = len(seen)
    print("Checked portrait identity groups", n, flush=True)
    source = ranges(root / "eous-v1", None)
    for i in range(1, 2001):
        raw = source(f"ADEChallengeData2016/images/validation/ADE_val_{i:08d}.jpg")
        index.add(signature(raw)[0])
    del source
    oi = root / "thor-next"
    count = 0
    for row in old.records(oi / "candidates.ndjson"):
        path = oi / "images" / (row["id"] + ".jpg")
        if path.is_file():
            index.add(signature(path.read_bytes())[0])
            count += 1
    boundary = oi / "apollo-boundaries" / "benchmark"
    reserved = 0
    for r in old.records(boundary / "manifest.ndjson"):
        path = (boundary / r["image"]).resolve()
        require(
            path.is_relative_to(boundary.resolve()) and digest(path) == r["imageSha256"],
            "Prior benchmark changed",
        )
        index.add(signature(path.read_bytes())[0])
        reserved += 1
    print("Excluded previous studies", 2000, count, reserved, flush=True)
    return index, dict(
        portraitImages=n,
        authorGroups=len(authors),
        works=len(works),
        counts=counts,
        partitions={k: old.sha(v) for k, v in keys.items()},
        excludedADE=2000,
        excludedOI=count,
        priorBenchmarks=reserved,
    )


def build(root, job):
    plan()
    require(not job.resolve().is_relative_to(HERE.parents[1]), "Private folders only")
    cv.setNumThreads(1)
    prior, coverage = previous(root)
    names, read = archive(job)
    categories = dict(
        r.split(None, 1) for r in read("sceneCategories.txt").decode().splitlines() if r.strip()
    )
    used = Index()
    stats = Counter()
    groups = {}
    output = []
    for i, name in enumerate(names, 1):
        raw = read("images/training/" + name + ".jpg")
        item, (h, w) = signature(raw)
        if min(w, h) < 192 or max(w, h) > 3.5 * min(w, h):
            stats["shape"] += 1
            continue
        if prior.contains(item):
            stats["prior"] += 1
            continue
        if used.contains(item):
            stats["within"] += 1
            continue
        used.add(item)
        category = categories[name]
        part = source_partition(category)
        require(groups.setdefault(category, part) == part, "Scene category overlap")
        output.append(dict(key=name, category=category, split=part, imageDigest=item[0]))
        if i % 1000 == 0:
            print("Indexed", i, flush=True)
    split = dict(
        plan=PLAN,
        checked=coverage,
        images=len(names),
        excluded=stats,
        eligible=len(output),
        categories=Counter(groups.values()),
        counts=Counter(r["split"] for r in output),
        manifest=old.sha(output),
    )
    if (job / "index.json").is_file():
        require(old.load(job / "index.json") == split, "Partition already frozen")
    else:
        write_rows(job / "public.ndjson", output)
        old.write(job / "index.json", split)
    print(split, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    build(args.root, args.root / "thor14")
