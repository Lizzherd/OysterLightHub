"""Freeze Thor's Apollo-conditioned split without reading new test measurements."""

import argparse
import base64
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from thor15_data import CLASSES, HERE, digest, old, require
from thor15_data import plan as previous_plan

# isort: split
from eous_data import PRIOR_NEAR, SPLIT_DIGESTS, Index, hashes, ranges
from eous_data import read as eous_read
from eous_data import stamp as eous_digest
from registry import REGISTRY
from thor14_index import SOURCES, portrait_partition, portrait_source

PLAN = "c56af4f2c028b6a6fdc89b09133db492abb765db881f1a9babc712b6f03ef910"
PROSPECTIVE = "b7355e2d4b780b3b57d6187fe48152dd4cfcdac8f2e68aaa2f460d9d9bd5da73"
INDEX = "e4bdc940e275530da37385c39afa75924ab2343770e96514a4c14aab164801e4"
FUTURE = "30350df1b24e4a3d0f7eb7598c1ef1f489ccb65547898fa511cd368a59d11124"
LABELS = {k: i for i, group in enumerate([["树木", "棕榈树"], ["建筑", "房屋", "高楼"]]) for k in group}
SOURCE_TAGS = {4: 0, 72: 0, 1: 1, 25: 1, 48: 1}


def plan():
    before = previous_plan()
    path = HERE / "thor16_plan.json"
    require(
        sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PLAN,
        "Changed Thor 1.6 protocol",
    )
    spec = old.load(path)
    require(
        before["sourceSha"] == spec["baselineSha256"]
        and spec["sceneSha256"] == REGISTRY["ade2"]["sha256"],
        "Changed reference",
    )
    require(
        spec["input"]["labels"] == list(CLASSES) and spec["input"]["minimumVotes"] == 23,
        "Wrong object map",
    )
    return spec


def private(root):
    folder = root / "thor15" / "apollo"
    require(not folder.resolve().is_relative_to(HERE.parents[1]), "Private research folder required")
    return folder


def grid(a):
    """Only 2 x 64 categorical counts. No raw pixel values or labels."""
    require(a.ndim == 2 and a.dtype == np.uint8 and np.max(a) <= 2, "Expected an owner-class map")
    h, w = a.shape
    p = 2 * np.arange(48) + 1
    sample = a[np.ix_(h * p // 96, w * p // 96)]
    return np.stack([(sample == c).reshape(8, 6, 8, 6).sum((1, 3)).reshape(-1) for c in (1, 2)]).astype(
        np.uint8
    )


def report_grid(report):
    require(
        report.get("format") == "OysterLightLab/Apollo/1"
        and report["channels"] == ["object", "part", "material"],
        "Expected real Apollo output",
    )
    h, w = report["height"], report["width"]
    require(0 < min(h, w) and h * w <= 1800**2, "Unexpected overview size")
    raw = base64.b64decode(report["mask"], validate=True)
    owner = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    require(owner is not None and owner.shape == (h, w, 3), "Incorrect owner PNG")
    lookup = np.zeros(256, np.uint8)
    for i, node in enumerate(report["nodes"], 1):
        require(node["id"] == i and i < 256, "Bad node numbering")
        if not node["parent"] and node["kind"] == "scene" and node["label"] in LABELS:
            lookup[i] = LABELS[node["label"]] + 1
    require(int(owner[:, :, 2].max()) <= len(report["nodes"]), "Unknown owners")
    return grid(lookup[owner[:, :, 2]])


def approximation(ids, confidence):
    """Same stable component rule as regions.scan, before its extra instance/person branches."""
    require(
        ids.shape == confidence.shape
        and ids.ndim == 2
        and ids.dtype == np.uint8
        and ids.max() < 150
        and np.isfinite(confidence).all(),
        "Bad B2 scene pair",
    )
    cutoff = max(32, ids.size * 0.0014)
    found = []
    for k in np.unique(ids):
        if k == 12:
            continue
        mask = (ids == k) & (confidence > 0.24)
        if mask.sum() < cutoff:
            continue
        n, cc, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        # Match inference.components, including the first four disconnected regions.
        for index in sorted(range(1, n), key=lambda j: -stats[j, 4])[:4]:
            count = int(stats[index, 4])
            if count < cutoff:
                break
            m = cc == index
            if confidence[m].mean() >= 0.35:
                found.append((count, int(k), m))
    owner = np.zeros_like(ids)
    for _, k, m in sorted(found, key=lambda t: -t[0])[:32]:
        if k in SOURCE_TAGS:
            owner[m] = SOURCE_TAGS[k] + 1
    return grid(owner)


def portrait(root, part):
    rows = []
    for source in (old.MAIN, old.ART, "odin13-train"):
        a = old.records(root / (source + ".ndjson"))
        b = old.records(portrait_source(root, source))
        c = old.records(root / (source + "-surfaces.ndjson"))
        for row, obs, target in zip(a, b, c, strict=True):
            if portrait_partition(source, row["author"]) != part:
                continue
            require(
                all(row[k] == obs[k] == target[k] for k in ("id", "author", "source")),
                "Changed training record",
            )
            labels = sorted(set(target["background"]) & set(CLASSES))
            if not labels:
                continue
            rows.append(
                dict(
                    image=row,
                    digest=obs["bytesHash"],
                    labels=labels,
                    truth={k: target["background"][k] for k in labels},
                    scene=obs["scene"],
                )
            )
    if part == "train":
        cap = plan()["training"]["maxRowsPerClass"]
        use = set()
        for k in CLASSES:
            ranked = sorted(
                (r for r in rows if k in r["labels"]),
                key=lambda r: sha256(("thor16/" + k + "/" + r["digest"]).encode()).hexdigest(),
            )
            use.update(r["digest"] for r in ranked[:cap])
        rows = [r for r in rows if r["digest"] in use]
    return rows


def public(root):
    """Exclude all Eous held-out frames and any variant before opening unused labels."""
    study = root / "eous-v1"
    source = ranges(study, None)
    manifest = eous_read(study / "manifest.json")["items"]
    prior = Index()
    reserved = set()
    for k, rows in manifest.items():
        require(eous_digest(rows) == SPLIT_DIGESTS[k], "Changed Eous split")
        for row in rows:
            reserved.add(row["key"])
            raw = source("ADEChallengeData2016/images/validation/" + row["key"] + ".jpg")
            require(sha256(raw).hexdigest() == row["jpeg"], "Changed ADE picture")
            prior.add(hashes(raw))
    reject = set(eous_read(study / "plan.json")["excludedValidationIds"]) | PRIOR_NEAR
    for i in reject:
        prior.add(hashes(source(f"ADEChallengeData2016/images/validation/ADE_val_{i:08d}.jpg")))
    # Exclusion via byte/dHash only. No illumination or mask access here.
    for label in SOURCES:
        for item in old.records(portrait_source(root, label)):
            prior.add((item["bytesHash"], "", int(item["hash"], 16), int(item["mirror"], 16)))
    for item in old.records(root / "sif-next/check-776/global-obs.ndjson"):
        prior.add((item["bytesHash"], "", int(item["hash"], 16), int(item["mirror"], 16)))
    fresh = []
    for i in range(1, 2001):
        name = f"ADE_val_{i:08d}"
        if name in reserved or i in reject:
            continue
        raw = source("ADEChallengeData2016/images/validation/" + name + ".jpg")
        identity = hashes(raw)
        if prior.contains(identity):
            continue
        with Image.open(BytesIO(raw)) as im:
            w, h = im.size
            if min(w, h) < 192 or max(w, h) > 3.5 * min(w, h) or im.getexif().get(274, 1) != 1:
                continue
        prior.add(identity)
        fresh.append(dict(key=name, jpeg=identity[0], width=w, height=h))
    return dict(train=manifest["train"], development=manifest["development"], audit=fresh)


def prepare(root):
    plan()
    folder = private(root)
    folder.mkdir(exist_ok=True)
    require(not (folder / "lock.json").exists(), "Study locked")
    require(
        digest(root / "thor15/prospective/search.ndjson") == PROSPECTIVE, "Changed prospective source"
    )
    people = {part: portrait(root, part) for part in ("train", "development")}
    scene = public(root)
    both = set()
    for items in people.values():
        authors = {r["image"]["author"] for r in items}
        require(not both & authors, "Publisher leakage")
        both |= authors
    require(
        not both & {r["author"] for r in old.records(root / "thor15/prospective/search.ndjson")},
        "Prospective account overlap",
    )
    counts = dict(
        portrait={k: len(v) for k, v in people.items()}, ade={k: len(v) for k, v in scene.items()}
    )
    info = dict(protocol=PLAN, portrait=people, ade=scene, counts=counts)
    path = folder / "manifest.json"
    if path.exists():
        require(old.load(path) == info, "Frozen membership changed")
    else:
        old.write(path, info, compact=True)
    print("Thor 1.6", counts, old.sha(info), flush=True)


def verify(root, *, audit=False):
    plan()
    folder = private(root)
    index = old.load(folder / "manifest.json")
    require(old.sha(index) == INDEX, "Invalid Apollo study membership")
    if audit:
        lock = old.load(folder / "lock.json")
        result = old.load(folder / "result.json")
        require(
            lock["protocol"] == PLAN
            and lock["future"] == FUTURE
            and lock == result["lock"]
            and lock["selected"]
            and lock["development"] == old.sha(result["development"])
            and not result["audited"],
            "No sealed selection",
        )
        require(
            all(result["development"][k][v]["passed"] for k, v in lock["selected"].items()),
            "Ineligible confirmation",
        )
    return index


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    cv.setNumThreads(1)
    prepare(args.root)
