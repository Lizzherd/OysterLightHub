"""Measure changes on the same surface under 25 real lighting conditions.

Input: MIT Multi-Illumination mip2 JPEG archives. The images stay on disk.
Mask IDs follow the dataset's original indexed palette. Exclude unknown,
mixed labels, skin and hair. Exclude calibration probes irrespective of mask.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import threading
import zipfile

import cv2 as cv
import numpy as np
from PIL import Image

LOCAL = threading.local()
LABELS = {
    3: "cardboard",
    4: "ceramic",
    5: "concrete",
    6: "cork",
    7: "soil",
    8: "fabric",
    9: "foliage",
    10: "food",
    11: "fur",
    12: "glass",
    13: "marble",
    14: "laminate",
    15: "leather",
    16: "linoleum",
    17: "metal",
    18: "mirror",
    20: "painted",
    21: "paper",
    22: "clearPlastic",
    23: "plastic",
    24: "rubber",
    25: "sponge",
    26: "foam",
    27: "tile",
    29: "wallpaper",
    30: "wax",
    31: "wicker",
    32: "wood",
    33: "stone",
    34: "blackboard",
    35: "carpet",
    36: "brick",
    38: "water",
}


def measure(item):
    source, prefix = item
    if getattr(LOCAL, "path", None) != source:
        LOCAL.file = zipfile.ZipFile(source)
        LOCAL.path = source
    read = lambda suffix: LOCAL.file.read(prefix + suffix)
    meta = json.loads(read("meta.json"))
    dirs = sorted(x["direction_id"] for x in meta["directions"] if x["direction_id"] >= 0)
    if dirs != list(range(25)):
        raise ValueError("Expected lighting directions 0–24")

    def decode(i):
        data = np.frombuffer(read(f"dir_{i}_mip2.jpg"), np.uint8)
        return cv.imdecode(data, cv.IMREAD_REDUCED_GRAYSCALE_4)

    first = decode(0)
    h, w = first.shape
    mask = Image.open(BytesIO(read("materials_mip2.png")))
    if mask.mode != "P":
        raise ValueError("Expected indexed material mask")
    material = np.asarray(mask.resize((w, h), Image.Resampling.NEAREST)).copy()
    if mask.size != (1500, 1000) or (w, h) != (375, 250):
        raise ValueError("Expected the original 1500 x 1000 MIT mip2 archive")
    # The original 6000 x 4000 coordinates are 16x our reduced JPEG.
    for name in ["chrome", "gray"]:
        box = (meta.get(name) or {}).get("bounding_box")
        if not box:
            continue
        x, y, bw, bh = [box[k] for k in ("x", "y", "w", "h")]
        x0, y0 = max(0, int(x / 16) - 4), max(0, int(y / 16) - 4)
        material[y0 : int((y + bh) / 16) + 5, x0 : int((x + bw) / 16) + 5] = 0
    # Retain only interior pixels; do not use annotation edges as highlights.
    kernel = np.ones((3, 3), np.uint8)
    stable = cv.dilate(material, kernel) == cv.erode(material, kernel)
    groups = {}
    for k in np.unique(material):
        if k not in LABELS:
            continue
        indices = np.flatnonzero(stable & (material == k))
        if len(indices) >= max(120, 0.0025 * h * w):
            groups[LABELS[k]] = indices[
                np.linspace(0, len(indices) - 1, min(1024, len(indices)), dtype=int)
            ]
    row = dict(group=meta["building"], room=meta["room_type"], directions=25, materials={})
    if not groups:
        return row
    # Global exposure/casts vary with bounce direction. Subtract the scene
    # median per frame to measure a local change relative to the same image.
    series = np.stack([first] + [decode(i) for i in dirs[1:]]).reshape(25, -1).astype(np.int16)
    reference = np.median(series[:, ::11], axis=1)[:, None]
    for key, idx in groups.items():
        v = series[:, idx].astype(np.float32)
        rel = v - reference
        high, low = np.percentile(rel, [90, 10], axis=0)
        swing = high - low
        p95 = np.percentile(v, 95, axis=1)
        center = np.median(v, axis=1)
        # Count pixels that occasionally become bright relative to the same
        # point's median and the material median for that lighting condition.
        local = rel - np.median(rel, axis=0)
        transient = np.mean((local > 36) & (v - center[:, None] > 32), axis=0)
        stats = [
            np.median(swing),
            np.percentile(swing, 90),
            np.median(p95 - center),
            np.mean((transient > 0) & (transient <= 0.2)) * 100,
            np.median(center),
        ]
        row["materials"][key] = np.round(stats, 3).tolist()
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", default=3, type=int)
    args = p.parse_args()
    if args.archive.resolve() == args.output.resolve():
        p.error("Choose a separate output file")
    cv.setNumThreads(1)
    with zipfile.ZipFile(args.archive) as z:
        scenes = sorted(n[: -len("meta.json")] for n in z.namelist() if n.endswith("/meta.json"))
    if not scenes:
        p.error("No scene metadata")
    tmp = args.output.with_name(args.output.name + ".partial")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool, tmp.open("w", encoding="utf8") as f:
        for n, row in enumerate(pool.map(measure, ((args.archive, s) for s in scenes)), 1):
            f.write(json.dumps(row, allow_nan=False) + "\n")
            if n % 100 == 0 or n == len(scenes):
                print(n, "of", len(scenes), flush=True)
                f.flush()
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
