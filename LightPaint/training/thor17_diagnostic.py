"""Post-decision owner disagreement on the two historical splits only.

A stable B0 building pixel can be owned by a different object in Apollo. This
describes disagreement. Deciding which model is right requires manual labels. The diagnostic has no route
to candidate selection. It cannot read independent photographs or labels.
"""

import argparse
import base64
from collections import Counter
from pathlib import Path

from thor17_data import (
    PLAN,
    SPEC,
    SPLITS,
    cv,
    guard,
    images,
    np,
    office,
    old,
    require,
    worker,
)
from thor17_frames import implementation, verify_frame
from thor17_model import Cohort, predict
from thor17_panel import load
from thor17_train import persist

# isort: split
from segment import mask_file
from thor14_data import regions, segment_labels

LABELS = {
    "building": SPEC["input"]["labels"],
    "wall": ["墙面"],
    "sky": ["天空"],
    "vegetation": ["树木", "草地", "植物", "棕榈树", "花卉"],
    "opening": ["门", "窗户", "窗帘", "百叶窗"],
    "ground": ["地面", "道路", "人行道", "小路", "泥地", "土路"],
}
CATEGORIES = ("unowned", "person", *LABELS, "other")
SIZES = {"small": [0.01, 0.05], "medium": [0.05, 0.10], "large": [0.10, 1.01]}


def bucket(node):
    if node["kind"] == "person":
        return "person"
    if node["kind"] == "scene":
        for name, choices in LABELS.items():
            if node["label"] in choices:
                return name
    return "other"


def ownership(report):
    png = base64.b64decode(report["mask"], validate=True)
    owner = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_COLOR)
    require(
        owner is not None and owner.shape == (report["height"], report["width"], 3), "Invalid owner size"
    )
    return cv.resize(owner[:, :, 2], (128, 128), interpolation=cv.INTER_NEAREST_EXACT)


def assigned(owner, reference, nodes):
    """Fractions in each image sum to 1. Never pool pixels across photos."""
    require(
        owner.shape == reference.shape == (128, 128)
        and reference.dtype == np.bool_
        and int(reference.sum()) >= 164
        and owner.min() >= 0
        and int(owner.max()) <= len(nodes),
        "Invalid owner projection",
    )
    lookup = np.zeros(len(nodes) + 1, np.uint8)
    for i, node in enumerate(nodes, 1):
        require(node["id"] == i, "Non-contiguous Apollo IDs")
        lookup[i] = CATEGORIES.index(bucket(node))
    coverage = np.bincount(lookup[owner[reference]], minlength=len(CATEGORIES)) / reference.sum()
    return coverage


def historical_mask(root, row):
    files = [mask_file(root / d, row["image"]) for d in ("odin-next/new-masks", "mask-b0-r1")]
    found = [p for p in files if p.is_file()]
    require(
        len(found) == 1 and found[0].resolve().is_relative_to(root.resolve()), "Missing historical mask"
    )
    original = cv.imdecode(np.fromfile(found[0], np.uint8), cv.IMREAD_GRAYSCALE)
    return regions(*segment_labels(original))["building"]


def aggregate(rows):
    counts = Counter(s for s, active, values in rows)
    enabled = Counter(s for s, active, values in rows if active)
    by_size = {s: dict(images=counts[s], active=enabled[s]) for s in SIZES}
    by_status = {}
    for key, flag in (("inactive", False), ("active", True)):
        values = [x for s, on, x in rows if on == flag]
        if not values:
            by_status[key] = None
            continue
        x = np.stack(values)
        mean = x.mean(0)
        by_status[key] = dict(
            images=len(values),
            fraction=dict(zip(CATEGORIES, mean.tolist(), strict=True)),
            medianBuilding=float(np.median(x[:, CATEGORIES.index("building")])),
        )
    return dict(area=by_size, byStatus=by_status)


def size_effect(records, source, models):
    """Fixed historical 5% comparison, now measured using 96x96 Apollo owners."""
    block = Cohort.create(
        records, [r["truth"]["building"] for r in source], [r["image"]["author"] for r in source]
    )
    inputs = block.features
    areas = np.array([r["features"].get("counts", {}).get("building", 0) for r in records])
    small = areas < SPEC["input"]["sampleSide"] ** 2 * 0.05
    methods = ["direct", "interior", *models]
    previous = inputs.previous[:, 0, 1]
    errors = dict(previous=np.abs(previous - block.y[:, 0]))
    for name in methods:
        pred = predict(inputs, name, models.get(name))[:, 0, 1]
        errors[name] = np.abs(pred - block.y[:, 0])
    summary = {}
    for name, which in (("underFive", small), ("atLeastFive", ~small)):
        pick = which & inputs.active
        summary[name] = dict(
            images=int(pick.sum()),
            groups=len(set(block.groups[pick])),
            luma={k: float(v[pick].mean()) for k, v in errors.items()} if pick.any() else {},
        )
    require(
        sum(r["images"] for r in summary.values()) == block.support["active"],
        "Incomplete area diagnosis",
    )
    return summary


def measured(root):
    folder = office(root)
    lock = old.load(folder / "selection.json")
    dev = old.load(folder / "development.json")
    require(
        lock["development"] == old.sha(dev)
        and dev["worker"] == worker()
        and dev["implementation"] == implementation()
        and lock["plan"] == dev["plan"] == PLAN,
        "Run only after sealing the study",
    )
    cv.setNumThreads(1)
    output = {}
    sizes = None
    for split, records in images(root).items():
        require(split in SPLITS, "Historical images only")
        rows = []
        cached = []
        for row in records:
            guard()
            name = row["digest"] + ".json"
            report = load(folder / "panel" / split / name, row, dev["worker"])
            app = verify_frame(
                folder / "frames" / split / name, row, dev["worker"], dev["implementation"]
            )
            require(report["content"] == app["owner"], "Different Apollo report")
            cached.append(app)
            owner = ownership(report["report"])
            ref = historical_mask(root, row)
            group = next(k for k, (a, b) in SIZES.items() if a <= ref.mean() < b)
            frac = assigned(owner, ref, report["report"]["nodes"])
            rows.append((group, app["features"]["reason"] == "active", frac))
        output[split] = aggregate(rows)
        if split == "development":
            models = {k: old.load(folder / (k + ".json")) for k in dev["fitted"]}
            require(
                all(old.sha(v) == dev["fitted"][k]["digest"] for k, v in models.items()),
                "Wrong diagnostic calibration",
            )
            sizes = size_effect(cached, records, models)
    return dict(
        plan=PLAN,
        development=lock["development"],
        usedForSelection=False,
        splits=output,
        activeDevelopment=sizes,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    result = measured(args.root)
    persist(office(args.root) / "diagnostic.json", result)
    print("Descriptive only", result["splits"]["development"])
