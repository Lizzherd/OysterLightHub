"""Fetch the preregistered COCO validation sample by official S3 keys.

    python thor17_source.py ROOT fetch

The metadata and per-image source/attribution references stay in the local
study folder. Images are not redistributed. Segmentation PNGs are a separate
approval-gated step, unavailable until the candidate selection is locked.
"""

import argparse
import json
import os
import struct
import subprocess
import zlib
from collections import Counter
from hashlib import sha256
from pathlib import Path

from thor17_data import PLAN, SPEC, authorized, guard, office, old, require

BASE = "https://s3.amazonaws.com/images.cocodataset.org/"
ANNOTATIONS = BASE + "annotations/panoptic_annotations_trainval2017.zip"
CFG = SPEC["population"]["independent"]


def fetch(url, path, byte_range=None):
    """No shell invocation, credentials, redirects, disabled TLS checks or private URLs."""
    require(url.startswith(BASE), "Expected official COCO storage")
    if path.is_file():
        return True
    cmd = [
        "curl.exe" if os.name == "nt" else "curl",
        "--disable",
        "--fail",
        "--silent",
        "--show-error",
        "--max-time",
        "90",
        "--retry",
        "1",
        "--proto",
        "=https",
    ]
    limit = 8 * 1024 * 1024
    if byte_range:
        start, end = byte_range
        limit = end - start + 1
        cmd += ["--range", f"{start}-{end}"]
    part = path.with_suffix(path.suffix + ".part")
    result = subprocess.run(
        [*cmd, "--max-filesize", str(limit), "-o", str(part), "-w", "%{http_code}", url],
        check=False,
        capture_output=True,
        timeout=230,
    )
    code = result.stdout.decode("ascii", "replace").strip()
    if code in ("404", "410") and not byte_range:
        return False
    require(
        result.returncode == 0 and code == ("206" if byte_range else "200"), "Source response " + code
    )
    require(0 < part.stat().st_size <= limit, "Invalid transfer")
    if byte_range:
        require(part.stat().st_size == limit, "Truncated transfer")
    part.replace(path)
    return True


def deflate(raw, name, compressed, length):
    """Read one fixed-size ZIP member in memory. Do not extract paths."""
    require(
        raw[:4] == b"PK\x03\x04" and len(raw) >= 30 and struct.unpack_from("<H", raw, 8)[0] == 8,
        "Not a deflate entry",
    )
    a, b = struct.unpack_from("<HH", raw, 26)
    require(raw[30 : 30 + a] == name.encode("ascii"), "Unexpected ZIP entry")
    start = 30 + a + b
    require(start + compressed <= len(raw), "Truncated archive")
    stream = zlib.decompressobj(-15)
    unpacked = stream.decompress(raw[start : start + compressed], length + 1)
    require(stream.eof and not stream.unused_data and len(unpacked) == length, "Wrong decompressed size")
    return unpacked


def metadata(folder):
    path = folder / "metadata.bin"
    fetch(ANNOTATIONS, path, (828857172, 830174039))
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == CFG["metadata"], "COCO release changed")
    return json.loads(deflate(raw, "annotations/panoptic_val2017.json", 1316773, 7005201))


def eligible(img, segments):
    size = img["width"] * img["height"]
    people = [item for item in segments if item["category_id"] == CFG["person"]]
    single = max((p["area"] / size for p in people if not p["iscrowd"]), default=0.0)
    crowd = sum(p["area"] for p in people if p["iscrowd"]) / size
    building = sum(x["area"] for x in segments if x["category_id"] in CFG["building"]) / size
    if (
        img["license"] not in CFG["licenses"]
        or single < CFG["minSinglePersonArea"]
        or building < CFG["minBuildingArea"]
        or crowd >= CFG["maxCrowdAreaExclusive"]
    ):
        return None
    return {"largestPerson": single, "building": building, "crowd": crowd}


def cohort(folder):
    data = metadata(folder)
    images = {r["id"]: r for r in data["images"]}
    licenses = {r["id"]: r for r in data["licenses"]}
    labels = {r["id"]: r["name"] for r in data["categories"]}
    require(
        [labels[i] for i in (1, 128, 197)] == ["person", "house", "building-other-merged"],
        "Class mapping changed",
    )
    require(
        [licenses[i]["url"].replace("http://", "https://") for i in CFG["licenses"]]
        == [
            "https://creativecommons.org/licenses/by/2.0/",
            "https://creativecommons.org/licenses/by-sa/2.0/",
        ],
        "Unexpected image licenses",
    )
    result = {}
    for a in data["annotations"]:
        img = images[a["image_id"]]
        support = eligible(img, a["segments_info"])
        if support is None:
            continue
        i = img["id"]
        require(
            type(i) is int and img["file_name"] == f"{i:012d}.jpg" and i not in result,
            "Unexpected filename",
        )
        url = BASE + "val2017/" + img["file_name"]
        result[i] = dict(
            id=i,
            source=url,
            original=img["flickr_url"],
            width=img["width"],
            height=img["height"],
            license=img["license"],
            terms=licenses[img["license"]]["url"].replace("http://", "https://"),
            **support,
        )
    require(len(result) == CFG["count"] and old.sha(sorted(result)) == CFG["digest"], "Different cohort")
    return [result[i] for i in sorted(result)]


def get_images(root):
    folder = office(root)
    require(not (folder / "selection.json").exists(), "Sources already sealed")
    images = folder / "images"
    images.mkdir(exist_ok=True, parents=True)
    items = cohort(folder)
    for index, r in enumerate(items):
        guard()
        path = images / f"{r['id']:012d}.jpg"
        if fetch(r["source"], path):
            r["image"] = {"file": path.relative_to(root.resolve()).as_posix()}
            r["digest"] = sha256(path.read_bytes()).hexdigest()
        else:
            r["missing"] = True
        if (index + 1) % 10 == 0:
            print("Official COCO", index + 1, "/", len(items), flush=True)
    report = dict(plan=PLAN, images=items, licenses=dict(Counter(str(k["license"]) for k in items)))
    out = folder / "source.json"
    if out.exists():
        require(old.load(out) == report, "Raw membership changed")
    else:
        old.write(out, report)
    print(
        "Source", len(items), report["licenses"], sum(bool(i.get("missing")) for i in items), flush=True
    )


def available_fragment(folder, offset, size):
    """Optional local recovery for disjoint ranges from the same public object."""
    for label, left, right in (("middle", 11 * 2**20, 21 * 2**20), ("tail", 21 * 2**20, size)):
        p = folder / ("masks." + label)
        if left <= offset < right and p.is_file() and p.stat().st_size == right - left:
            with p.open("rb") as stream:
                stream.seek(offset - left)
                fragment = stream.read(right - offset)
            require(len(fragment) == right - offset, "Incomplete resumed segment")
            return fragment
    return None


def transfer_masks(path):
    """Resume bounded HTTP 206 transfers and verify the official ZIP member CRC."""
    start, stop = 795421098, 828857172
    size = stop - start
    pending = path.with_suffix(".bin.part")
    if not path.exists():
        offset = pending.stat().st_size if pending.exists() else 0
        require(offset <= size, "Oversize manual transfer")
        while offset < size:
            guard()
            ready = available_fragment(path.parent, offset, size)
            if ready:
                with pending.open("ab") as stream:
                    require(stream.tell() == offset, "Concurrent manual transfer")
                    stream.write(ready)
                offset += len(ready)
                continue
            n = min(2**21, size - offset)
            args = [
                "curl.exe" if os.name == "nt" else "curl",
                "--disable",
                "--fail",
                "--silent",
                "--show-error",
                "--proto",
                "=https",
                "--connect-timeout",
                "20",
                "--max-time",
                "120",
                "--range",
                f"{start + offset}-{start + offset + n - 1}",
                "--max-filesize",
                str(n),
                "--write-out",
                "%{http_code}",
                ANNOTATIONS,
            ]
            reply = subprocess.run(args, check=False, capture_output=True, timeout=135)
            piece = reply.stdout[:-3]
            require(
                reply.stdout[-3:] == b"206"
                and reply.returncode in (0, 18, 28, 56)
                and 0 < len(piece) <= n,
                f"Stopped at {offset} bytes, HTTP {reply.stdout[-3:]!r}, curl {reply.returncode}",
            )
            with pending.open("ab") as stream:
                require(stream.tell() == offset, "Concurrent manual transfer")
                stream.write(piece)
            offset += len(piece)
            print("COCO panoptic bytes", offset, "/", size, flush=True)
    raw = path if path.exists() else pending
    require(raw.stat().st_size == size, "Truncated manual transfer")
    payload = deflate(raw.read_bytes(), "annotations/panoptic_val2017.zip", 33435980, 33977091)
    require(
        zlib.crc32(payload) == 1721572442, "Independent ZIP checksum differs from official directory"
    )
    if raw == pending:
        pending.replace(path)
    return payload


def get_masks(root):
    folder = office(root)
    from thor17_model import cached

    roster = authorized(root)
    records = cached(root, "audit", roster["images"])
    require(
        len(records) == roster["summary"]["eligible"] and len(records) > 0,
        "Complete application replay before opening references",
    )
    path = folder / "masks.bin"
    return transfer_masks(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["fetch"])
    get_images(cli.parse_args().root)
