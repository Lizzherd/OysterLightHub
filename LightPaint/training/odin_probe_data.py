"""Odin, indoor direction study. Read the ICCV 2019 MIT multi-illumination ZIPs.

This script has a strict input/target boundary. A fixed rectangle from the
scene is the only feature. The measured gray sphere, the light index, room
identity, filename, materials and neighbors are never fed to the predictor.
All outputs of this step include source observations and must stay local.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

import cv2 as cv
import numpy as np

FORMAT = "OysterLightLab/Odin/IndirectLight/1"
DEV = ("kingston", "memorial")
AUDIT = ("willow", "fulkerson")
TEST = ("everett",)
TRAIN = ("main", "elm", "joy", "west", "summer", "state", "marlborough")
SPLITS = {"train": TRAIN, "dev": DEV, "audit": AUDIT, "official": TEST}
DIMS = (96, 48)
FRACTION = .56
MARGIN = 128  # full-resolution pixels above any sphere, before downsampling
LEVELS = 25
VERSION = "1.8.0"


def split_name(building):
    return next(k for k, names in SPLITS.items() if building in names)


def separated(record):
    """Coordinates in meta.json refer to the original 6000 by 4000 frame."""
    return all(float(record[key]["bounding_box"]["y"]) >= round(4000*FRACTION)+MARGIN
               for key in ("gray", "chrome"))


def read_input(buf):
    frame = cv.imdecode(np.frombuffer(buf, np.uint8), cv.IMREAD_REDUCED_GRAYSCALE_2)
    if frame is None or frame.shape != (500, 750):
        raise ValueError("Expected MIT 1500 x 1000 mip2 photographs")
    top = frame[:round(frame.shape[0]*FRACTION)]
    return cv.resize(top, DIMS, interpolation=cv.INTER_AREA)


def windows(size=256):
    y, x = np.meshgrid((np.arange(size)+.5)/size*2-1,
                       (np.arange(size)+.5)/size*2-1, indexing="ij")
    disk = x*x + y*y <= .78**2
    return [disk & (axis > .18) for axis in (-x, x, -y, y)]


PATCHES = windows()


def response(frame):
    """Return paired contrasts and a mid-disk level in JPEG code values.

    Positive X means brighter on screen-right, positive Y means brighter
    towards the bottom. These contrasts are not angles, EV or reflectance.
    """
    if frame is None or frame.shape != (256, 256):
        raise ValueError("Expected a 256 x 256 sphere")
    med = [float(np.median(frame[p])) for p in PATCHES]
    left, right, top, bottom = med
    return [(right-left)/(left+right+10.), (bottom-top)/(bottom+top+10.),
            float(np.mean(med))]


def capture(z, record):
    name = record["name"]
    if not separated(record):
        raise ValueError("Light probe inside the protected margin")
    frames, target = [], []
    for i in range(LEVELS):
        entry = f"{name}/dir_{i}_mip2.jpg"
        frames.append(read_input(z.read(entry)))
        raw = z.read(f"{name}/probes/dir_{i}_gray256.jpg")
        target.append(response(cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_GRAYSCALE)))
    return np.stack(frames), np.asarray(target, dtype=np.float32)


def records(src, split):
    seen = set()
    for rel in sorted(k for k in src.namelist() if k.endswith("/meta.json")):
        meta = json.loads(src.read(rel))
        prefix = rel.split("/")[0]
        if prefix in seen or prefix != meta["name"]:
            raise ValueError("Duplicate or mismatched scene")
        seen.add(prefix)
        if split_name(meta["building"]) == split:
            yield meta


def cache(data, folder, splits, limit=0):
    cv.setNumThreads(1)
    t = time.monotonic()
    done = 0
    for part in splits:
        source = data/("test.zip" if part == "official" else "train.zip")
        with ZipFile(source) as db:
            skipped, number = 0, 0
            (folder/part).mkdir(parents=True, exist_ok=True)
            for scene in records(db, part):
                if not separated(scene):
                    skipped += 1
                    continue
                number += 1
                key = hashlib.sha256(scene["name"].encode()).hexdigest()
                out = folder/part/(key+".npz")
                if out.is_file():
                    continue
                x, y = capture(db, scene)
                with out.with_suffix(".part").open("wb") as f:
                    np.savez(f, x=x, y=y, building=scene["building"], version=VERSION)
                out.with_suffix(".part").replace(out)
                done += 1
                if done == 1 or not done % 40:
                    print(part, number, "new", done, "elapsed", round(time.monotonic()-t,1),
                          flush=True)
                if limit and done >= limit:
                    return
            print(part, "scenes", number, "excluded", skipped, flush=True)


def dataset(folder, part):
    ns = list(sorted((folder/part).glob("*.npz")))
    if not ns:
        raise ValueError(f"Missing local cache for {part}")
    x = np.empty((len(ns)*LEVELS, DIMS[1], DIMS[0]), dtype=np.uint8)
    y = np.empty((len(x), 3), dtype=np.float32)
    group = []
    for i, f in enumerate(ns):
        with np.load(f,allow_pickle=False) as item:
            building = str(item["building"])
            if str(item["version"])!=VERSION or split_name(building)!=part:
                raise ValueError("Incompatible cache or partition")
            sl = slice(i*LEVELS,(i+1)*LEVELS)
            x[sl],y[sl] = item["x"], item["y"]
            group.append(building)
    if set(group)!=set(SPLITS[part]) or not np.isfinite(y).all():
        raise ValueError("Expected all buildings and finite targets")
    return x,y,np.asarray(group)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("splits",nargs="+",choices=SPLITS)
    p.add_argument("--limit",type=int,default=0)
    a=p.parse_args()
    cache(a.data,a.folder,a.splits,a.limit)
