"""Additional public scene labels, without touching old or new audit targets."""

import argparse
import struct
import zlib
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from PIL import Image
from thor14_data import Store, public_targets

# isort: split
import thor14_index as index
from thor14_index import HERE, digest, old, require, write_rows

PLAN = "b939716c5365be5818d9a65afdfa52646ddba47752dd6ec395ea28b849167f93"
REMAINDER = "8ec30ede7a354f9ee4a37b1fc592d06efa1dd9bd722399db45b3ec879bb95c3a"
RESERVED = {
    "global.ndjson": "0bb1b10a29f2ca6ab4ff036adce19fcac87b09022727bda6f024be291261aa70",
    "global-obs.ndjson": "17f85252636e65a47e1c83810c4f642476bd8a6b77e3e2a09964a4b424bc3488",
}
CLASSES = ("tree", "building")
INDEX = "57a966c2809d2eadfc70e3611a1234981c7c45a75f6220eca60f7387e3c800fb"


def plan():
    index.plan()
    path = HERE / "thor15_plan.json"
    require(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PLAN, "Changed protocol")
    spec = old.load(path)
    require(tuple(spec["classes"]) == CLASSES, "Changed classes")
    path = old.ASSETS / "thor14-spatial.json"
    require(
        sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == spec["sourceSha"],
        "Changed spatial baseline",
    )
    return spec


def check_new(root, prior):
    """Check identities, works, bytes and dHash before any new targets are extracted."""
    ids, authors, works = set(), set(), set()
    for source in index.SOURCES:
        for row in old.records(index.portrait_source(root, source)):
            ids.add(row["id"])
            authors.add(row["author"])
            works.add(row["work"])
    folder = root / "sif-next/check-776"
    for name, sha in RESERVED.items():
        require(digest(folder / name) == sha, "Reserved identities changed")
    images, observations = (old.records(folder / name) for name in RESERVED)
    extra, groups, photos = set(), set(), []
    for image, row in zip(images, observations, strict=True):
        require(
            all(image[k] == row[k] for k in ("id", "author", "work", "source")), "Inconsistent identity"
        )
        require(
            row["id"] not in ids
            and row["id"] not in extra
            and row["author"] not in authors
            and row["work"] not in works,
            "Overlap within old and new sets",
        )
        item = (row["bytesHash"], "", int(row["hash"], 16), int(row["mirror"], 16))
        require(not prior.contains(item), "New batch overlaps earlier data")
        prior.add(item)
        extra.add(row["id"])
        groups.add(row["author"])
        photos.append([row["id"], row["author"], row["bytesHash"]])
    require((len(ids), len(extra), len(groups)) == (10276, 160, 105), "Changed identity totals")
    return dict(images=len(extra), accounts=len(groups), identities=old.sha(photos))


def archive(job):
    oldjob = job.parent / "thor14"
    oldnames, base = index.archive(oldjob)
    path = job / "remaining.bin"
    require(digest(path) == REMAINDER, "Changed ADE remainder")
    with ZipFile(BytesIO((oldjob / "directory.bin").read_bytes())) as z:
        members = {
            r.filename: r
            for r in z.infolist()
            if r.filename.startswith(index.PREFIX + "images/training/")
            and r.filename.endswith(".jpg")
            and r.header_offset + index.OFFSET >= 311902964
        }
    names = [n.rsplit("/", 1)[1][:-4] for n in members]
    require(len(names) == 12210 and len(set(names + oldnames)) == 20210, "Changed ZIP members")
    chunk = np.memmap(path, mode="r", dtype=np.uint8)

    def read(name):
        key = index.PREFIX + "images/training/" + name + ".jpg"
        row = members[key]
        start = row.header_offset + index.OFFSET - 311902964
        require(
            0 <= start < len(chunk) - 30 and bytes(chunk[start : start + 4]) == b"PK\x03\x04",
            "Bad local ZIP header",
        )
        n, e = struct.unpack_from("<HH", chunk, start + 26)
        require(bytes(chunk[start + 30 : start + 30 + n]).decode() == key, "Wrong local filename")
        pos = start + 30 + n + e
        compressed = chunk[pos : pos + row.compress_size]
        raw = zlib.decompress(compressed, -15) if row.compress_type == 8 else bytes(compressed)
        require(len(raw) == row.file_size and zlib.crc32(raw) == row.CRC, "Bad JPEG CRC")
        return raw

    return names, read, oldnames, base


def build(root, job):
    prior, coverage = index.previous(root)
    names, read, oldnames, base = archive(job)
    for name in oldnames:
        prior.add(index.signature(base("images/training/" + name + ".jpg"))[0])
    coverage["previousADE"] = len(oldnames)
    coverage["newCOS"] = check_new(root, prior)
    categories = dict(
        r.split(None, 1) for r in base("sceneCategories.txt").decode().splitlines() if r.strip()
    )
    used, stats, groups, output = index.Index(), Counter(), {}, []
    for i, name in enumerate(names, 1):
        raw = read(name)
        item, (h, w) = index.signature(raw)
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
        part = index.source_partition(category)
        require(groups.setdefault(category, part) == part, "Scene category overlap")
        output.append(dict(key=name, category=category, split=part, imageDigest=item[0]))
        if i % 2000 == 0:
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
    print(split["counts"], split["categories"], flush=True)


def access(job, audit=False):
    plan()
    info = old.load(job / "index.json")
    require(info["plan"] == PLAN and old.sha(info) == INDEX, "Stale index")
    if audit:
        lock = old.load(job / "locked.json")
        report = old.load(job / "result.json")
        require(
            lock["stage"] == "sealed"
            and lock["plan"] == PLAN
            and lock["manifest"] == info["manifest"]
            and lock["selected"],
            "No passing development candidate",
        )
        require(
            report["lock"] == lock
            and not report["audited"]
            and lock["trained"] == old.sha(report["fitting"])
            and lock["development"] == old.sha(report["development"]),
            "Changed or previously opened audit",
        )
        for name, key in lock["selected"].items():
            selected = report["development"][name][key]
            require(
                selected["passed"] and all(row["passed"] for row in selected["sets"].values()),
                "Development gate failed",
            )
            weights = old.load(job / (selected["mode"] + ".json"))
            require(
                [old.sha(w) for w in weights]
                == [t["weights"] for t in report["fitting"]["trace"][selected["mode"]]],
                "Modified weights",
            )
    return info


def prepare(job, parts):
    info = access(job, "audit" in parts)
    rows = list(old.records(job / "public.ndjson"))
    require(old.sha(rows) == info["manifest"], "Changed manifest")
    _, read, _, base = archive(job)
    for part in parts:
        db = Store("ade", part)
        for i, row in enumerate((r for r in rows if r["split"] == part), 1):
            name = row["key"]
            raw = read(name)
            require(sha256(raw).hexdigest() == row["imageDigest"], "Changed source")
            rgb = cv.cvtColor(
                cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB
            )
            with Image.open(BytesIO(base("annotations/training/" + name + ".png"))) as mask:
                truth = np.asarray(mask)
            item = public_targets(rgb, truth)
            if item is None:
                db.counts["personExcluded"] += 1
            else:
                target, masks = item
                db.append(
                    rgb,
                    {k: v for k, v in target.items() if k in CLASSES},
                    {k: v for k, v in masks.items() if k in CLASSES},
                    row["category"],
                )
            if i % 2000 == 0:
                print("ADE", part, i, flush=True)
        db.save(job)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["index", "prepare", "audit"])
    args = cli.parse_args()
    root = args.root.resolve()
    require(not root.is_relative_to(HERE.parents[1]), "Keep data out of source tree")
    cv.setNumThreads(1)
    job = root / "thor15"
    plan()
    if args.action == "index":
        build(root, job)
    elif args.action == "prepare":
        prepare(job, ["train", "development"])
    else:
        prepare(job, ["audit"])
