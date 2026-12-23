"""Measure material reliability on actual Apollo background regions.

Prerequisites: local OpenSurfaces Release 0 source index and selected photos.
The first pass only computes raw DMS predictions. The room pass reuses them
bit for bit, allowing a single GPU model to be resident on small cards.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import apollo_compute as compute
import cv2 as cv
import numpy as np
from inference import Models
from labels import MATERIAL_KEYS as KEYS
from PIL import Image


def read_photo(path, edge=704):
    raw = np.fromfile(path, np.uint8)
    img = cv.imdecode(raw, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError("Unsupported JPEG")
    h, w = img.shape[:2]
    ratio = min(1.0, edge / max(h, w))
    if ratio != 1.0:
        img = cv.resize(
            img, (round(w * ratio), round(h * ratio)), interpolation=cv.INTER_AREA
        )
    return cv.cvtColor(img, cv.COLOR_BGR2RGB), hashlib.sha256(raw).hexdigest()


def grid(row, dims):
    h, w = dims
    label = np.zeros((h, w), np.uint8)
    conflict = np.zeros((h, w), bool)
    for shape in row["shapes"]:
        key = KEYS.index(shape["key"])
        raw = np.fromstring(shape["vertices"], sep=",", dtype=np.float64).reshape(-1, 2)
        xy = np.rint(raw * np.array([w, h])).astype(np.int32)
        tri = np.fromstring(shape["triangles"], sep=",", dtype=np.int32).reshape(-1, 3)
        if tri.min() < 0 or tri.max() >= len(xy) or not np.isfinite(raw).all():
            raise ValueError("Malformed crop")
        area = np.zeros_like(label)
        for face in xy[tri]:
            cv.fillConvexPoly(area, face, 1)
        interior = cv.erode(area, np.ones((5, 5), np.uint8)) > 0
        conflict |= interior & (label != 0) & (label != key)
        label[interior] = key
    label[conflict] = 0
    return label


def dms(root, limit, edge):
    import torch

    data = root / "dms"
    data.mkdir(exist_ok=True)
    if compute.ACTIVE == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.073)
    net = Models()
    if compute.ACTIVE == "cuda" and torch.cuda.mem_get_info()[0] > 950 * 1048576:
        net.dms_device = "cuda"
    ts = time.monotonic()
    num = 0
    with (root / "sources.ndjson").open(encoding="utf8") as fp:
        for text in fp:
            row = json.loads(text)
            key = str(int(row["id"]))
            file = root / "photos" / (key + ".jpg")
            dest = data / (key + ".npz")
            if not file.is_file() or dest.exists():
                continue
            with Image.open(file) as im:
                if im.format != "JPEG" or im.width * im.height > 50_000_000:
                    continue
                im.verify()
            rgb, digest = read_photo(file, edge)
            # No reference annotation or other photo is available to net.material.
            material, score = net.material(rgb)
            if not np.isfinite(score).all() or score.min() < 0 or score.max() > 1.00001:
                raise ValueError("Out-of-range material score")
            tmp = dest.with_suffix(".part")
            small = cv.resize(
                cv.cvtColor(rgb, cv.COLOR_RGB2GRAY),
                (17, 16),
                interpolation=cv.INTER_AREA,
            )
            with tmp.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    mat=material,
                    p=score,
                    sha=digest,
                    small=small,
                    backend=net.dms_device,
                    edge=edge,
                )
            tmp.replace(dest)
            num += 1
            if num in (1, 10) or num % 50 == 0:
                peak = (
                    int(torch.cuda.max_memory_allocated() / 1048576)
                    if compute.ACTIVE == "cuda"
                    else 0
                )
                print(
                    num,
                    net.dms_device,
                    peak,
                    round(time.monotonic() - ts, 2),
                    flush=True,
                )
            if limit and num >= limit:
                break
    print("done", num, net.dms_device, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--edge", type=int, default=704)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    dms(a.root, a.limit, a.edge)


if __name__ == "__main__":
    main()
