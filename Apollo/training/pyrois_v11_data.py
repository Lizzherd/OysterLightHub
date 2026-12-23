"""Build the Pyrois 1.1 splits in the private research directory.

Split and review before fitting. Never ship face coordinates or individual labels.
"""

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import pyrois_data as data

PLAN = data.HERE / "pyrois_v11_plan.json"
LOCK = "6afde9c2042120e72c6c6b6058dd6be04543c004a8a6212f401336e21edc344a"
CFG = data.read(PLAN)
VERSION = "1.1.0-rc.1"
SUBSET = "924845683020444319b3588122559a609b1ba6d82fc8888fb75a9e8f554ec20d"
REAL = ("review", "stress", "dev", "hold")
RENDER = ("renderfit", "renderdev", "rendertest")
VIEWS = ("clean", "light", "cover")
RMAP = np.array([0, 1, 5, 6, 3, 4, 2, 10, 9, 11, 12], np.uint8)


def check():
    if data.digest(PLAN.read_bytes().replace(b"\r\n", b"\n")) != LOCK:
        raise ValueError("Protocol changed")


def split(root):
    check()
    dest = root / "v11"
    source = data.read(root / "real.json")["items"]
    used = {}
    masks = set()
    hashes = set()
    orig = set()
    collisions = data.DuplicateCheck()

    def reserve(part, rows, render=False):
        for r in rows:
            key = r["key"] if render else data.source_key(r["key"])
            pair = ("render/" if render else "real/") + key
            if r["image"] in hashes or r["mask"] in masks or (pair in orig and part != "test"):
                raise ValueError("Cross-set duplicate")
            orig.add(pair)
            masks.add(r["mask"])
            hashes.add(r["image"])
        used[part] = rows

    for part in ["test", "val", "train", "synthetic"]:
        active = data.rows(root, part)
        # For pre-existing splits, check unique masks across sets. The original
        # test can contain several crops of one photograph.
        reserve(part, active, part == "synthetic")
    fresh = data.unique_sources(source["train"])[data.TRAIN_IMAGES :]
    observed = data.unique_sources(source["val"])[data.DEV_IMAGES :]
    if len(fresh) != 2110 or len(observed) != 1079:
        raise ValueError("Changed LaPa split")
    reserve("dev", fresh[:420])
    reserve("hold", fresh[420:] + observed[360:719])
    reserve("review", observed[:360])
    reserve("stress", observed[719:])
    with data.archive(root, "train") as z:
        for part in ["test", "val", "train", *REAL]:
            for r in used[part]:
                checksum, reason = collisions.apply(z.read(r["key"] + ".jpg"))
                if checksum != r["image"] or reason:
                    raise ValueError("Real photo mismatch")
    with data.archive(root, "synthetic") as f:
        for key in sorted(
            n
            for n in f.namelist()
            if n[:1].isdigit() and n.endswith(".png") and not n.endswith("_seg.png")
        ):
            collisions.apply(f.read(key))
    incoming = dest / "render.zip"
    if data.sha(incoming) != SUBSET:
        raise ValueError("Unknown render subset")
    kept = []
    stats = Counter()
    classes = Counter()
    with ZipFile(incoming) as z:
        names = [n[:-4] for n in z.namelist() if n.endswith(".png") and n[:-4].isdigit()]
        if len(names) != 4096:
            raise ValueError("Bad subset")
        for key in sorted(names, key=lambda k: data.digest(f"{CFG['seed']}/{k}".encode())):
            checksum, reason = collisions.apply(z.read(key + ".png"))
            b = z.read(key + "_seg.png")
            mask = data.digest(b)
            label = data.image(b, cv.IMREAD_UNCHANGED)
            classes.update(int(x) for x in np.unique(label))
            if reason or mask in masks:
                stats[reason or "mask"] += 1
                continue
            kept.append({"key": key, "image": checksum, "mask": mask})
    reserve("renderfit", kept[:1700], True)
    reserve("renderdev", kept[1700:2050], True)
    reserve("rendertest", kept[2050:], True)
    groups = {p: used[p] for p in (*REAL, *RENDER)}
    counts = {p: len(rows) for p, rows in groups.items()}
    if counts["rendertest"] < 1000:
        raise ValueError("Insufficient independent render set")
    data.write(
        dest / "splits.json",
        {
            "protocol": LOCK,
            "renders": SUBSET,
            "counts": counts,
            "excluded": dict(stats),
            "renderLabelCounts": dict(classes),
            "groups": groups,
        },
    )
    print("Isolated", counts, "excluded", dict(stats), "facewear", classes[18], flush=True)


def table(root, part):
    db = data.read(root / "v11" / "splits.json")
    if db["protocol"] != LOCK or db["renders"] != SUBSET:
        raise ValueError("Different data")
    return db["groups"][part]


def records(root, part):
    if part == "test":
        return records(root, "hold") + records(root, "review")
    if part in VIEWS:
        part = "stress"
    cached = data.read(root / "v11" / f"located-{part}.json")
    if cached["protocol"] != LOCK or cached["detector"] != data.LOCATOR or cached["split"] != part:
        raise ValueError("Untrusted localization protocol")
    rows = cached["rows"]
    if [{k: v for k, v in r.items() if k != "det"} for r in rows] != table(root, part):
        raise ValueError("Detection cache mismatch")
    return rows


def archive(root, part):
    if part in RENDER:
        return ZipFile(root / "v11" / "render.zip")
    return data.archive(root, "train")


def detect(root, part):
    os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
    sys.path.insert(0, str(data.HERE.parent))
    import inference
    from registry import model_path

    if data.sha(model_path("locator")) != data.LOCATOR:
        raise ValueError("Wrong locator")
    engine = inference.Models(adapters=False)
    rows = table(root, part)
    collected = 0
    t = time.monotonic()
    with archive(root, part) as f:
        for r in rows:
            rgb = data.decode(f, r, "synthetic" if part in RENDER else "train", masks=False)
            detections = engine.faces(rgb)
            r["det"] = list(detections[0]) if detections else None
            collected += int(bool(detections))
    data.write(
        root / "v11" / f"located-{part}.json",
        {
            "protocol": LOCK,
            "detector": data.LOCATOR,
            "split": part,
            "detected": collected,
            "rows": rows,
        },
    )
    print("YuNet", part, collected, len(rows), round(time.monotonic() - t, 2), flush=True)


def sheets(root):
    rows = records(root, "review")
    out = root / "v11" / "private-review"
    out.mkdir(exist_ok=True)
    with archive(root, "review") as f:
        for start in range(0, len(rows), 30):
            board = np.full((5 * 206, 6 * 186, 3), 28, np.uint8)
            for index, item in enumerate(rows[start : start + 30]):
                if item["det"] is None:
                    continue
                rgb = data.decode(f, item, "train", masks=False)
                x, y, w, h, _ = item["det"]
                span = 0.64 * max(w, h)
                u, v = max(0, round(x - span)), max(0, round(y - span))
                box = rgb[v : round(y + span), u : round(x + span), ::-1]
                ix, iy = index % 6 * 186, index // 6 * 206
                board[iy : iy + 182, ix : ix + 182] = cv.resize(
                    box, (182, 182), interpolation=cv.INTER_AREA
                )
                cv.putText(
                    board,
                    f"{start + index:03}",
                    (ix + 73, iy + 199),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (240, 240, 240),
                    1,
                    cv.LINE_AA,
                )
            cv.imencode(".jpg", board, [cv.IMWRITE_JPEG_QUALITY, 94])[1].tofile(
                str(out / f"review-{start:03}.jpg")
            )


def is_rendered(part):
    return part in RENDER or part == "cover"


def intervention(item):
    return int(data.digest(f"{CFG['seed']}/{item['key']}".encode())[:8], 16)


def directional(rgb, item):
    """Illustrative color/exposure stress on one image, without claiming 3D relighting."""
    cx, _, w, _, _ = item["det"]
    code = intervention(item)
    side = 1 if code & 1 else -1
    warm = bool(code & 2)
    ramp = (np.arange(rgb.shape[1], dtype=np.float32) - cx) * side / max(w, 0.01)
    s = (0.5 + 0.5 * np.tanh(ramp * 3))[None, :, None]
    color = np.array([1.57, 1.28, 0.74] if warm else [0.82, 1.22, 1.66], np.float32)
    scale = (1 - s) * 0.36 + s * color
    light = np.power(rgb.astype(np.float32) / 255, 2.2) * scale
    return (255 * np.power(np.clip(light, 0, 1), 1 / 2.2)).round().astype(np.uint8)


SHAPES = (
    [
        (-0.48, 0.03),
        (-0.23, -0.02),
        (0, -0.12),
        (0.22, -0.03),
        (0.47, 0.03),
        (0.4, 0.33),
        (0.05, 0.54),
        (-0.17, 0.5),
        (-0.39, 0.33),
    ],
    [(-0.61, -0.29), (-0.57, -0.44), (0.58, 0.20), (0.58, 0.37)],
    [
        (-0.56, 0.05),
        (-0.21, 0.22),
        (0.14, -0.14),
        (0.56, -0.2),
        (0.56, 0.46),
        (0.27, 0.39),
        (-0.13, 0.49),
        (-0.51, 0.31),
    ],
)
INKS = ((124, 163, 183), (59, 42, 70), (187, 106, 60))


def cover(rgb, item):
    """Fixed opaque polygons. Coordinates depend on geometry, not segmentation labels."""
    cx, cy, w, h, _ = item["det"]
    code = intervention(item)
    category = code % 3
    side = -1 if code & 8 else 1
    points = np.array(SHAPES[category], np.float64)
    coords = np.rint(points * [side * w, h] + [cx, cy]).astype(np.int32)
    layer = np.zeros(rgb.shape[:2], np.uint8)
    cv.fillPoly(layer, [coords], 1, lineType=cv.LINE_8)
    rr, cc = np.nonzero(layer)
    u, v = (cc - cx) / w, (rr - cy) / h
    # The intervention uses an opaque surface. No translucent pixel is counted.
    tone = 0.94 + 0.10 * u - 0.12 * v + 0.045 * np.cos(38 * v + 4 * u**2)
    surface = tone[:, None] * np.asarray(INKS[category])[None, :]
    out = rgb.copy()
    out[rr, cc] = np.clip(np.rint(surface), 0, 255).astype(np.uint8)
    return out, layer.astype(bool)


def decode(f, item, part):
    rendered = part in RENDER
    rgb, labels = data.decode(f, item, "synthetic" if rendered else "train")
    if part == "renderfit":
        # Convert rendering IDs to the original LaPa fitting palette only.
        lookup = np.zeros(256, np.uint8)
        lookup[[1, 2, 3, 4, 5, 6, 9, 10, 11]] = [1, 6, 4, 5, 2, 3, 8, 7, 9]
        labels = lookup[labels]
    elif part == "light" and item["det"] is not None:
        rgb = directional(rgb, item)
    elif part == "cover":
        labels = RMAP[labels]
        if item["det"] is not None:
            rgb, paint = cover(rgb, item)
            labels[paint] = 18
    return rgb, labels


if __name__ == "__main__":
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    root = args.root
    check()
    if args.prepare:
        split(root)
    for part in (*REAL, *RENDER):
        dest = root / "v11" / f"located-{part}.json"
        if not dest.exists():
            detect(root, part)
        else:
            records(root, part)
        if part == "review":
            sheets(root)
