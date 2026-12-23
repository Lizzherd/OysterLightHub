"""An independent fine-class RELLIS-3D sample without temporal leakage."""

import argparse
import base64
import json
import re
import tarfile
import zlib
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from eous_data import Index, hashes, previous, ranges
from eous_hd_data import HERE, cv, np, read, require, stamp, verify, write
from eous_hd_views import checksum
from PIL import Image

# isort: split
import eous
from registry import REGISTRY

PLAN = "90c06585c55b663f8897a3c03c37e65752840eec32de720b9d847324485e1bb0"
MANIFEST = "6c56ae99738c1056b464ed5a13a90e1baa665db8c944c28a1a7984ad3ab1e870"
LABELS = {"tree": 1, "grass": 2, "sky": 3}


def spec():
    p = read(HERE / "eous_wood_plan.json")
    require(
        stamp(p) == PLAN
        and p["baseSha256"] == REGISTRY["ade2"]["sha256"]
        and p["reference"] == eous.RELEASE,
        "Changed woodland protocol",
    )
    return p


def key(name):
    m = re.fullmatch(r"(train|val|test)/img/frame(\d+)-(\d+)_(\d+)\.jpg", name)
    require(m is not None, "Bad frame key")
    split, frame, stamp, ms = m.groups()
    return split, round(int(stamp) + int(ms) / 1000 - int(frame) / 10), int(frame)


def source(job):
    path = job / "woodland.tar"
    require(checksum(path) == spec()["source"]["sha256"], "Changed public sample")
    return tarfile.open(path, "r:")


def bytes_for(src, name):
    member = src.getmember(name)
    require(
        member.isfile()
        and 0 < member.size <= 12 * 1024 * 1024
        and ".." not in Path(name).parts
        and not Path(name).is_absolute(),
        "Invalid member",
    )
    with src.extractfile(member) as fp:
        return fp.read()


def pixels(src, row):
    image = bytes_for(src, row["name"])
    require(sha256(image).hexdigest() == row["image"], "Changed photograph")
    bgr = cv.imdecode(np.frombuffer(image, np.uint8), cv.IMREAD_COLOR)
    require(bgr.shape == (1200, 1920, 3), "Unexpected image shape")
    return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def mask(bitmap):
    compressed = base64.b64decode(bitmap["data"], validate=True)
    decoder = zlib.decompressobj()
    png = decoder.decompress(compressed, 5 * 1024 * 1024)
    require(decoder.eof and not decoder.unused_data, "Bad bitmap stream")
    with Image.open(BytesIO(png)) as im:
        require(
            im.format == "PNG"
            and im.width <= 1920
            and im.height <= 1200
            and im.mode == "P"
            and im.info.get("transparency") == 0,
            "Unexpected annotation encoding",
        )
        return np.asarray(im) != 0


def reference(src, row):
    name = row["name"].replace("/img/", "/ann/") + ".json"
    data = json.loads(bytes_for(src, name))
    require(data["size"] == {"width": 1920, "height": 1200}, "Annotation geometry mismatch")
    truth = np.full((1200, 1920), -1, np.int8)
    for obj in data["objects"]:
        require(obj["geometryType"] == "bitmap", "Only semantic bitmaps supported")
        bitmap = obj["bitmap"]
        x, y = bitmap["origin"]
        overlay = mask(bitmap)
        h, w = overlay.shape
        require(x >= 0 and y >= 0 and x + w <= 1920 and y + h <= 1200, "Bad bitmap position")
        target = truth[y : y + h, x : x + w]
        label = LABELS.get(obj["classTitle"], 0)
        conflict = overlay & (target != -1) & (target != label)
        target[overlay] = label
        target[conflict] = -2
    return truth


def resized(image, size):
    if size == 1920:
        return image
    require(size == 1800 and image.shape[:2] == (1200, 1920), "Unexpected dimensions")
    if image.ndim == 2:
        # Offset signed labels before resampling so that both -2 and -1 stay void.
        res = cv.resize((image + 2).astype(np.uint8), (1800, 1125), interpolation=cv.INTER_NEAREST_EXACT)
        return res.astype(np.int8) - 2
    return cv.resize(image, (1800, 1125), interpolation=cv.INTER_AREA)


def previous_hd(job):
    root = job.parent
    index = Index()
    coverage = previous(root, index)
    records = verify(job)
    for group in records["rows"].values():
        for row in group:
            index.add(hashes((job / "camera" / (row["key"] + ".png")).read_bytes()))
    coverage["audi"] = records["summary"]["images"]
    src = ranges(root / "eous-v1", None)
    for i in range(1, 2001):
        index.add(hashes(src(f"ADEChallengeData2016/images/validation/ADE_val_{i:08d}.jpg")))
    coverage["ade"] = 2000
    rows = [
        json.loads(s)
        for s in (root / "sif-next/check-776/global-obs.ndjson").read_text("utf-8-sig").splitlines()
        if s.strip()
    ]
    for r in rows:
        index.add((r["bytesHash"], "", int(r["hash"], 16), int(r["mirror"], 16)))
    coverage["otherCOS"] = len(rows)
    return index, coverage


def prepare(job):
    config = spec()
    folder = job / "wood"
    require(not (folder / "lock.json").exists(), "Study already locked")
    prior, coverage = previous_hd(job)
    folder.mkdir(exist_ok=True)
    used = Index()
    excluded = Counter()
    groups = {}
    with source(job) as src:
        files = [s for s in src.getnames() if "/img/" in s and s.endswith(".jpg")]
        require(len(files) == len(set(files)) == config["source"]["count"], "Source list mismatch")
        rows = {}
        for section, rule in config["partitions"].items():
            rows[section] = []
            for group in rule["keys"]:
                require(groups.setdefault(group, section) == section, "Sequence leakage")
                members = sorted(
                    [f for f in files if key(f)[:2] == (rule["source"], group)], key=lambda f: key(f)[2]
                )
                n = min(rule["cap"], len(members))
                require(n > 0, "Empty acquisition")
                for i in range(n):
                    name = members[int((i + 0.5) * len(members) / n)]
                    image = bytes_for(src, name)
                    item = hashes(image)
                    if prior.contains(item):
                        excluded["previous"] += 1
                        continue
                    if used.contains(item):
                        excluded["dhash"] += 1
                        continue
                    used.add(item)
                    row = dict(
                        key=f"wood_{group}_{i:02d}", sequence=str(group), name=name, image=item[0]
                    )
                    rows[section].append(row)
    details = dict(
        previous=coverage,
        counts={k: len(v) for k, v in rows.items()},
        rejected=excluded,
        protocol=PLAN,
        groups=Counter(groups.values()),
    )
    info = dict(summary=details, rows=rows)
    path = folder / "manifest.json"
    if path.exists():
        require(read(path) == info, "Manifest already frozen")
    else:
        write(path, info)
    print(details, stamp(info), flush=True)


def authorized(job, audit=False):
    spec()
    folder = job / "wood"
    manifest = read(folder / "manifest.json")
    require(stamp(manifest) == MANIFEST, "Edited woodland selection")
    if audit:
        result = read(folder / "result.json")
        lock = read(folder / "lock.json")
        require(
            not result["audited"]
            and lock["passed"]
            and lock["stage"] == "sealed"
            and lock == result["lock"]
            and lock["protocol"] == PLAN
            and lock["decision"] == stamp(result["development"])
            and lock["weights"] == stamp(read(folder / "selected.json"))
            and result["development"][lock["name"]]["passed"],
            "No eligible woodland challenge",
        )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    prepare(args.root / "eous-hd")
