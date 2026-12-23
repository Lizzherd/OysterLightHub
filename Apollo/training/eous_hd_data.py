"""Frozen high-resolution A2D2 study. Keep source PNGs and masks local."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from eous_data import (
    APOLLO,
    HERE,
    Index,
    cv,
    hashes,
    np,
    previous,
    ranges,
    read,
    require,
    stamp,
    write,
)

SOURCES = {
    "classes.json": "db6b2cd05e08173129111b77e32685d4fee383a6352d86143298efb52df163b4",
    "files.json": "fabfe323ccf3f8c3dd87780dfd60c206d6afbf81627ddfb10623f8764dc5491f",
    "sources.json": "5c710c2f1e373a2bf711b8fb7b0994363fa4e9a192d4d125b5ecea85d0fc2488",
}
SPLITS = ("train", "development", "audit")
PLAN_SHA = "a794bd9bf1e65b6a9248326b9e114fbb250d13cd0e4dfeac4ed8b3d88ae05cdc"


def plan():
    import eous
    from registry import REGISTRY

    spec = read(HERE / "eous_hd_plan.json")
    require(
        stamp(spec) == PLAN_SHA
        and spec["baseSha256"] == REGISTRY["ade2"]["sha256"]
        and spec["reference"] == eous.RELEASE,
        "Protocol or release changed",
    )
    return spec


def verify(job, *, audit=False):
    check_source(job)
    spec = plan()
    info = read(job / "manifest.json")
    require(stamp(info) == spec["manifest"], "Changed identity manifest")
    for section, rows in info["rows"].items():
        require(
            all(r["sequence"][:8] in spec["source"][section] for r in rows),
            "Sequence assigned to the wrong split",
        )
    if audit:
        lock = read(job / "lock.json")
        result = read(job / "result.json")
        require(
            not result["audited"]
            and lock == result["lock"]
            and lock["stage"] == "locked"
            and lock["passed"]
            and lock["protocol"] == PLAN_SHA
            and lock["selected"] == stamp(read(job / "selected.json"))
            and lock["development"] == stamp(result["development"])
            and result["development"][lock["name"]]["passed"],
            "No eligible sealed candidate",
        )
        masks = {r["key"]: r["label"] for r in read(job / "audit_files.json")}
        other = {r["label"] for k in ("train", "development") for r in info["rows"][k]}
        current = set()
        for row in info["rows"]["audit"]:
            value = masks[row["key"]]
            require(value not in other and value not in current, "Cross-split mask overlap")
            current.add(value)
            row["label"] = value
    return info


def resize(rgb, long_side, *, label=False):
    if long_side == 1920:
        return rgb
    require(long_side == 1800 and rgb.shape[:2] == (1208, 1920), "Unsupported resize")
    return cv.resize(
        rgb,
        (1800, round(1800 * 1208 / 1920)),
        interpolation=cv.INTER_NEAREST_EXACT if label else cv.INTER_AREA,
    )


def check_source(job):
    require(not job.resolve().is_relative_to(APOLLO.parent), "Use a private research folder")
    for name, digest in SOURCES.items():
        require(
            sha256((job / name).read_bytes()).hexdigest() == digest, "Source inventory changed: " + name
        )


def collect(job):
    check_source(job)
    require(
        not (job / "audit_files.json").exists(), "Do not repartition after opening confirmation labels"
    )
    prior = Index()
    coverage = previous(job.parent, prior)
    ref = ranges(job.parent / "eous-v1", None)
    for i in range(1, 2001):
        prior.add(hashes(ref(f"ADEChallengeData2016/images/validation/ADE_val_{i:08d}.jpg")))
    del ref
    coverage["previousValidationImages"] = 2000
    # Identity checks for the other branch's new fixed portrait audit are hash-only.
    path = job.parent / "sif-next/check-776/global-obs.ndjson"
    import json

    reserve = [json.loads(s) for s in path.read_text("utf-8-sig").splitlines() if s.strip()]
    require(len(reserve) == 160, "Changed external reserve")
    for r in reserve:
        prior.add((r["bytesHash"], "", int(r["hash"], 16), int(r["mirror"], 16)))
    coverage["portraitReserve"] = len(reserve)
    rows = {k: [] for k in SPLITS}
    used, dates, groups, mask_hash = Index(), {}, {}, set()
    excluded = Counter()
    for source, data in zip(read(job / "sources.json"), read(job / "files.json"), strict=True):
        key, part, group = source["key"], source["split"], source["folder"]
        require(data["key"] == key and part in rows and group == key[:-2], "Misaligned input")
        require(
            dates.setdefault(group[:8], part) == part and groups.setdefault(group, part) == part,
            "Related captures across splits",
        )
        path = job / "camera" / (key + ".png")
        identity = hashes(path.read_bytes())
        require(identity[0] == data["image"], "Changed camera image")
        if prior.contains(identity):
            excluded["previous"] += 1
            continue
        if used.contains(identity):
            excluded["near"] += 1
            continue
        used.add(identity)
        if part != "audit":
            label = data["label"]
            require(
                sha256((job / "label" / (key + ".png")).read_bytes()).hexdigest() == label,
                "Changed annotation",
            )
            if label in mask_hash:
                excluded["sameMask"] += 1
                continue
            mask_hash.add(label)
        rows[part].append(dict(**data, sequence=group))
    summary = dict(
        sources=SOURCES,
        compared=coverage,
        images=sum(map(len, rows.values())),
        rejected=excluded,
        groups=Counter(groups.values()),
        dates=Counter(dates.values()),
        counts={k: len(v) for k, v in rows.items()},
        partitions={k: stamp(v) for k, v in rows.items()},
    )
    info = dict(summary=summary, rows=rows)
    target = job / "manifest.json"
    if target.exists():
        require(stamp(info) == stamp(read(target)), "Partition changed")
    else:
        write(target, info)
    print(summary, stamp(info), flush=True)


def pixels(job, row, label=False):
    where = "label" if label else "camera"
    name = "label" if label else "image"
    data = (job / where / (row["key"] + ".png")).read_bytes()
    require(name in row and sha256(data).hexdigest() == row[name], "Unverified source content")
    rgb = cv.cvtColor(cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
    require(rgb.shape == (1208, 1920, 3), "Source dimensions changed")
    return rgb


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    collect(args.root / "eous-hd")
