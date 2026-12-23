"""Prepare Loki surface components using only the previously isolated MIT train split."""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

from loki import FEATURES, HERE, LABELS, TARGETS, Q, load, valid, vector
from loki_fresh_data import digest, read, require, sha, write
from loki_samples import cv, directions, masks, np, quantiles, scene_key, stats
from loki_scene import EXTRA

LOCK = "0c0122f18cb99489fe4ae8f20878fbeb27698cbec5ac41fa2c96b841572e69f1"
PLAN = HERE / "loki-fresh-plan.json"
WIDTH, HEIGHT = 375, 250
GEOMETRY = [
    "logArea",
    "width",
    "height",
    "fill",
    "centerX",
    "centerY",
    "anchorX",
    "anchorY",
    "boxShape",
    "anchorOffsetX",
    "anchorOffsetY",
    "edgeCount",
]
LOCAL = [
    "median",
    "dark",
    "bright",
    "tail",
    "chroma",
    "redBlue",
    "constant",
    "directional",
    "spread",
    "highlight",
]
CONTEXT = [f"{region}.{value}" for region in ("box", "around", "core") for value in LOCAL]
COMMON = FEATURES[: -len(LABELS)] + EXTRA + GEOMETRY


def config(base):
    data = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(data) == LOCK, "Changed preregistered plan")
    log = base / "study-plan.json"
    base.mkdir(exist_ok=True, parents=True)
    if not log.exists():
        log.write_bytes(data)
    require(sha(log.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Changed local study")
    return read(log)


def names(mode):
    require(mode in ("geometry", "context"), "Unknown network")
    return COMMON + (CONTEXT if mode == "context" else []) + LABELS


def region(positions, w=WIDTH, h=HEIGHT):
    y, x = np.divmod(positions, w)
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
    crop = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.uint8)
    crop[y - y0 + 1, x - x0 + 1] = 1
    inner = cv.distanceTransform(crop, cv.DIST_L2, 3)[1:-1, 1:-1]
    v, u = np.unravel_index(inner.argmax(), inner.shape)

    def point(x, y):
        return [round(float(x) * 1000 / w, 1), round(float(y) * 1000 / h, 1)]

    return (
        point(x0, y0)
        + point(x1, y1)
        + point(x0 + u + 0.5, y0 + v + 0.5)
        + [round(float(100 * len(positions) / (h * w)), 4)]
    )


def shape(geo):
    a, b, c, d, x, y, pct = geo
    w, h = c - a, d - b
    return [
        math.log2(1 + pct),
        w,
        h,
        min(1, pct * 1.0e4 / (w * h)),
        (a + c) / 2,
        (b + d) / 2,
        x,
        y,
        math.log2((1 + w) / (1 + h)),
        (x - a) / w,
        (y - b) / h,
        int(a == 0) + int(b == 0) + int(c == 1000) + int(d == 1000),
    ]


def neighborhood(rgb, geo, luma, q):
    # Float coordinates in 0..1000 space match Apollo. Use only original pixels.
    a, b, c, d, x, y, pct = geo
    w, h = c - a, d - b
    scale = math.sqrt(pct * 1.0e4)
    radius = min(0.28 * min(w, h), 0.18 * scale)
    boxes = [
        (a, b, c, d),
        (max(0, a - 0.5 * w), max(0, b - 0.5 * h), min(1000, c + 0.5 * w), min(1000, d + 0.5 * h)),
        (max(0, x - radius), max(0, y - radius), min(1000, x + radius), min(1000, y + radius)),
    ]
    bounds = np.asarray(boxes, dtype=np.float64)
    k = (np.arange(16) * 2 + 1)[None, :]
    yy = (
        (bounds[:, 1, None] + k * (bounds[:, 3, None] - bounds[:, 1, None]) / 32) * rgb.shape[0] / 1000
    ).astype(int)
    xx = (
        (bounds[:, 0, None] + k * (bounds[:, 2, None] - bounds[:, 0, None]) / 32) * rgb.shape[1] / 1000
    ).astype(int)
    samples = rgb[yy[:, :, None], xx[:, None, :]].astype(float)
    r, g, b = samples.transpose(3, 0, 1, 2)
    v = np.floor(0.2126 * r + 0.7152 * g + 0.0722 * b + 0.5)

    def stat(t, p):
        return np.sort(t.reshape(3, -1), axis=1)[:, 255 * p // 100]

    med = stat(v, 50)
    return (
        np.column_stack(
            [
                med - luma[1],
                med - stat(v, 10),
                stat(v, 90) - med,
                stat(v, 99) - stat(v, 90),
                stat(samples.max(3) - samples.min(3), 50),
                stat(r - b, 50),
                np.abs(np.diff(v, axis=2)).sum(axis=(1, 2)) / 240,
                np.abs(np.diff(v, axis=1)).sum(axis=(1, 2)) / 240,
                med - q[2],
                np.mean(v >= 240, axis=(1, 2)) * 100,
            ]
        )
        .ravel()
        .tolist()
    )


def frame_terms(rgb):
    h, w = rgb.shape[:2]
    k = 2 * np.arange(48) + 1
    lattice = rgb[np.ix_(k * h // 96, k * w // 96)].astype(float)
    r, g, b = lattice.transpose(2, 0, 1)
    v = np.floor(0.2126 * r + 0.7152 * g + 0.0722 * b + 0.5)

    def p(t, level=50):
        x = t.reshape(-1)
        return int(np.sort(x)[(len(x) - 1) * level // 100])

    border = np.ones((48, 48), bool)
    border[8:40, 8:40] = False
    c = lattice.max(2) - lattice.min(2)
    return [p(v, i) for i in (5, 25, 50, 75, 95, 99)] + [
        p(v[12:36, 12:36]),
        p(v[border]),
        p(v[:16]) - p(v[32:]),
        abs(p(v[:, :16]) - p(v[:, 32:])),
        p(r - b),
        p(c),
        p(c, 90),
        p(r - b, 90) - p(r - b, 10),
    ]


def features(q, luma, label, geo, near):
    small = vector(q[:6], luma, label)
    return small[: -len(LABELS)] + list(q[6:]) + shape(geo) + near + small[-len(LABELS) :]


def components(labels):
    out = {}
    for key, positions in labels.items():
        if key not in LABELS:
            continue
        raster = np.zeros(WIDTH * HEIGHT, np.uint8)
        raster[positions] = 1
        count, ids, metadata, _ = cv.connectedComponentsWithStats(raster.reshape(HEIGHT, WIDTH), 8)
        for i in range(1, count):
            if 120 <= metadata[i, 4] < WIDTH * HEIGHT * 0.8:
                out[(key, i)] = np.flatnonzero(ids.ravel() == i)
    return out


def encode_one(z, row, prefix, scene_terms):
    key = row["key"]
    source, target = directions(key)
    require(scene_key(prefix) == key and row["split"] == "train", "Training scenes only")
    meta = json.loads(z.read(prefix + "meta.json"))
    require(row["building"] == meta["building"], "Building drift")
    patches = components(masks(z.read(prefix + "materials_mip2.png"), meta))
    if not patches:
        return []

    def decode(n, color):
        raw = z.read(prefix + f"dir_{n}_mip2.jpg")
        require(sha(raw) == row["hashes"][(source + target).index(n)], "Source identity changed")
        mode = cv.IMREAD_REDUCED_COLOR_4 if color else cv.IMREAD_REDUCED_GRAYSCALE_4
        return cv.imdecode(np.frombuffer(raw, np.uint8), mode)

    measured = stats([decode(i, False) for i in target], patches)
    geometry = {k: region(pos) for k, pos in patches.items()}
    records = []
    for j, n in enumerate(source):
        rgb = cv.cvtColor(decode(n, True), cv.COLOR_BGR2RGB)
        q = frame_terms(rgb)
        require(
            q[:6] == quantiles(rgb) == row["input"][j]["q"] and q[6:] == scene_terms[j],
            "Scene terms differ from JS",
        )
        if not valid(q):
            continue
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).ravel()
        for (label, index), positions in patches.items():
            geo = geometry[(label, index)]
            p = np.percentile(gray[positions], [10, 50, 90]).round(1).tolist()
            x = features(q, p, label, geo, neighborhood(rgb, geo, p, q))
            records.append(
                (x, measured[(label, index)], label, row["building"], key, index, j, q, p, geo)
            )
    return records


def build(archives, sets, scene_file, base):
    config(base)
    store = base / "mit.npz"
    require(not store.exists(), "New output directory required")
    d, audit = load(sets, ("train",))
    measured = read(scene_file)
    require(
        measured["audit"] == audit and measured["extra"] == EXTRA,
        "Original training-only scene vectors required",
    )
    data = {r["key"]: r for r in d["train"]}
    require(set(data) == set(measured["scenes"]), "Unexpected scene in manifest")
    results = []
    with ZipFile(archives / "train.zip") as z:
        prefixes = [
            n[:-9] for n in sorted(z.namelist()) if n.endswith("/meta.json") and scene_key(n[:-9]) in data
        ]
        require(len(prefixes) == len(data) == 822, "Incorrect number of rooms")
        for i, prefix in enumerate(prefixes, 1):
            key = scene_key(prefix)
            results.extend(encode_one(z, data[key], prefix, measured["scenes"][key]))
            if i % 50 == 0:
                print("Extracted training poses", i, "rows", len(results), flush=True)
    keys = ["x", "y", "label", "building", "scene", "patch", "view", "q", "p", "geo"]
    arrays = {k: np.asarray(v) for k, v in zip(keys, zip(*results, strict=True), strict=True)}
    require(
        np.isfinite(arrays["x"]).all() and arrays["x"].shape[1] == len(names("context")),
        "Unexpected predictors",
    )
    require(
        np.isfinite(arrays["y"]).all() and arrays["y"].shape[1] == len(TARGETS) and len(Q) == 3,
        "Bad targets",
    )
    # Keep the cache local. Use an uncompressed .npz for fast fold replay.
    temp = store.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(f, **arrays)
    temp.replace(store)
    n = len(arrays["x"])
    regions = set(zip(arrays["scene"], arrays["label"], arrays["patch"], strict=True))
    report = {
        "protocol": LOCK,
        "audit": audit,
        "terms": digest(scene_file),
        "samples": digest(store),
        "scenesWithInputs": len(set(arrays["scene"])),
        "regions": len(regions),
        "inputs": n,
        "materials": {k: sum(b == k for _, b, _ in regions) for k in LABELS},
    }
    write(base / "components.json", report)
    print("Prepared", report, flush=True)


def dataset(base):
    config(base)
    info = read(base / "components.json")
    store = base / "mit.npz"
    require(info["protocol"] == LOCK and digest(store) == info["samples"], "Changed components")
    with np.load(store, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("archives", "sets", "scene", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    build(a.archives, a.sets, a.scene, a.output)
