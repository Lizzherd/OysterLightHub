"""MIT train/dev crops with twice the original spatial sampling and RGB.

This optional local cache is built only from the 1.8 train/dev allowlist.
A scene must match the original building, margin and all 25 luminance crops.
The lower image, probes and labels do not go into the RGB output. Reuse the
unaltered targets and grouping from 1.8, with no new scene selection.
"""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import odin_probe_data as data
from odin_probe_fit import split_check

PARTS = ("train", "dev")
DIMS = (192, 96)
SHAPE = (data.LEVELS, DIMS[1], DIMS[0], 3)
FORMAT = "OysterLightLab/Odin/Crop/2"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def allowlist(cache):
    split_check(cache, PARTS)
    return {item.stem: part for part in PARTS for item in sorted((cache / part).glob("*.npz"))}


def crop(rgb):
    require(rgb.shape == (500, 750, 3) and rgb.dtype == np.uint8, "Unexpected scene")
    top = rgb[: round(len(rgb) * data.FRACTION)]
    return cv.resize(top, DIMS, interpolation=cv.INTER_AREA)


def decode(db, prefix, ref, part):
    require(part in PARTS, "Not a development study partition")
    meta = json.loads(db.read(prefix + "/meta.json"))
    require(
        meta["name"] == prefix and data.split_name(meta["building"]) == part and data.separated(meta),
        "Different source or insufficient crop margin",
    )
    out = np.empty(SHAPE, dtype=np.uint8)
    with np.load(ref, allow_pickle=False) as source:
        require(
            str(source["building"]) == meta["building"] and str(source["version"]) == data.VERSION,
            "Different reference split",
        )
        prior = source["x"]
    for i in range(data.LEVELS):
        raw = db.read(f"{prefix}/dir_{i}_mip2.jpg")
        require(np.array_equal(data.read_input(raw), prior[i]), "Misaligned exposure")
        image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_REDUCED_COLOR_2)
        require(image is not None, "Invalid color image")
        out[i] = cv.cvtColor(crop(image), cv.COLOR_BGR2RGB)
    return out


def verify_file(path, ref):
    with np.load(path, allow_pickle=False) as item:
        rgb = item["rgb"]
        require(
            item["format"].item() == FORMAT
            and rgb.shape == SHAPE
            and rgb.dtype == np.uint8
            and item["source"].item() == sha256(ref.read_bytes()).hexdigest()
            and item["digest"].item() == sha256(rgb.tobytes()).hexdigest(),
            "Invalid color cache",
        )
    return rgb


def prepare(source, cache, folder):
    cv.setNumThreads(1)
    begin = time.perf_counter()
    approved = allowlist(cache)
    total = len(approved)
    for part in PARTS:
        (folder / part).mkdir(parents=True, exist_ok=True)
    with ZipFile(source / "train.zip") as db:
        for name in db.namelist():
            if not name.endswith("/meta.json"):
                continue
            prefix = name.split("/")[0]
            key = sha256(prefix.encode()).hexdigest()
            if key not in approved:
                continue
            part = approved.pop(key)
            ref = cache / part / (key + ".npz")
            path = folder / part / (key + ".npz")
            if path.exists():
                verify_file(path, ref)
            else:
                rgb = decode(db, prefix, ref, part)
                with path.with_suffix(".part").open("wb") as file:
                    np.savez(
                        file,
                        format=FORMAT,
                        rgb=rgb,
                        source=sha256(ref.read_bytes()).hexdigest(),
                        digest=sha256(rgb.tobytes()).hexdigest(),
                    )
                path.with_suffix(".part").replace(path)
            if len(approved) % 75 == 0 or len(approved) == total - 1:
                print(
                    "RGB",
                    total - len(approved),
                    "/",
                    total,
                    round(time.perf_counter() - begin, 2),
                    flush=True,
                )
    require(not approved, "Missing allowlisted crops")


def dataset(cache, folder, part):
    require(part in PARTS, "Cannot load reserved images")
    paths = sorted((cache / part).glob("*.npz"))
    require(
        [p.name for p in paths] == sorted(p.name for p in (folder / part).glob("*.npz")),
        "Incomplete RGB cache",
    )
    x = np.empty((len(paths), *SHAPE), dtype=np.uint8)
    for i, p in enumerate(paths):
        x[i] = verify_file(folder / part / p.name, p)
    return x.reshape(-1, *SHAPE[1:])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    prepare(args.source, args.cache, args.out)
