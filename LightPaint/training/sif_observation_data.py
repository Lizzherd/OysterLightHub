"""Prepare the CPU-only Sif observation audit on isolated, labelled image groups.

A private, restartable cache contains Apollo predictions but no source RGB or
human labels. Do not publish the cache. Inspect only the development reports
until the observation code and metric hashes have been frozen.
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
HERE = Path(__file__).resolve().parent
APOLLO = HERE.parents[1] / "Apollo"
sys.path[:0] = [str(APOLLO), str(APOLLO / "training")]

import inference
import pyrois_data as data
import pyrois_v11_data as inputs
from inference import cv
from regions import scan

LOCK = "03a72c4786ad7c477f378c27732b8b3be9854cfa1e7a240cdb6799d707795072"
PLAN = HERE / "sif_observation_plan.json"
CFG = data.read(PLAN)
inference.THREADS = 2
cv.setNumThreads(1)


def check():
    inputs.check()
    if (
        data.digest(PLAN.read_bytes().replace(b"\r\n", b"\n")) != LOCK
        or inputs.LOCK != CFG["sourceProtocol"]
    ):
        raise ValueError("Sif observation protocol mismatch")
    if inference.compute.MODE != "cpu":
        raise ValueError("Only use CPU here")


def views(root, part):
    count = CFG["parts"][part]
    records = inputs.records(root, part)[:count]
    if len(records) != count:
        raise ValueError("Incomplete split")
    with inputs.archive(root, part) as f:
        for idx, item in enumerate(records):
            rgb, lbl = inputs.decode(f, item, part)
            h, w = rgb.shape[:2]
            if max(h, w) > 768:
                s = 768 / max(h, w)
                dims = round(w * s), round(h * s)
                rgb = cv.resize(rgb, dims, interpolation=cv.INTER_AREA)
                lbl = cv.resize(lbl, dims, interpolation=cv.INTER_NEAREST_EXACT)
            name = root / "sif-obs-1" / f"{part}-{idx:04d}.json"
            yield name, rgb, lbl, data.digest(rgb.tobytes())


def prepared(name, key):
    entry = data.read(name)
    if entry["protocol"] != LOCK or entry["digest"] != key:
        raise ValueError("Incorrect cached grid")
    if any(p != "CPU" for p in entry["devices"].values()):
        raise ValueError("Unexpected inference backend")
    return entry


def prepare(root):
    check()
    dest = root / "sif-obs-1"
    dest.mkdir(exist_ok=True)
    model = inference.Models(adapters=False)
    for part in CFG["parts"]:
        start = time.monotonic()
        for idx, (name, rgb, _, key) in enumerate(views(root, part)):
            if not name.exists():
                model.used.clear()
                face = model.sif_face(rgb)
                report = scan(model, rgb) if face is not None else None
                data.write(
                    name,
                    {
                        "protocol": LOCK,
                        "digest": key,
                        "face": face,
                        "report": report,
                        "devices": model.devices(),
                    },
                )
            prepared(name, key)
            if (idx + 1) % 16 == 0 or idx + 1 == CFG["parts"][part]:
                print(part, idx + 1, "frames", round(time.monotonic() - start, 1), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    prepare(p.parse_args().private)
