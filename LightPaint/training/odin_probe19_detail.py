"""Re-extract the 1.9.1 training and development allowlist at 384 x 192.

Every exposure is matched to its previous RGB crop. No other image entries
are opened. The files are private and categorized by their existing split.
"""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import odin_probe19_rgb as rgb
import odin_probe_data as data
from odin_probe19_fit import free_ram, require

DIMS = (384, 192)
SHAPE = (data.LEVELS, DIMS[1], DIMS[0], 3)


def crop(image):
    require(image.shape == (500, 750, 3) and image.dtype == np.uint8, "Invalid input")
    return cv.resize(image[:280], DIMS, interpolation=cv.INTER_AREA)


def prepare(source, cache, prior, folder):
    cv.setNumThreads(1)
    allow = rgb.allowlist(cache)
    total = len(allow)
    start = time.perf_counter()
    for part in rgb.PARTS:
        (folder / part).mkdir(parents=True, exist_ok=True)
    with ZipFile(source / "train.zip") as db:
        for entry in db.namelist():
            if not entry.endswith("/meta.json"):
                continue
            name = entry.split("/")[0]
            key = sha256(name.encode()).hexdigest()
            if key not in allow:
                continue
            if free_ram() < 5.5 * 2**30:
                raise SystemExit(75)
            part = allow.pop(key)
            out = folder / part / (key + ".npz")
            old = cache / part / (key + ".npz")
            if out.exists():
                verify_file(out, old)
                continue
            reference = rgb.verify_file(prior / part / (key + ".npz"), old)
            meta = json.loads(db.read(entry))
            require(
                name == meta["name"]
                and data.separated(meta)
                and data.split_name(meta["building"]) == part,
                "Invalid scene, margin or building",
            )
            frames = np.empty(SHAPE, dtype=np.uint8)
            for i in range(data.LEVELS):
                raw = db.read(f"{name}/dir_{i}_mip2.jpg")
                bgr = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_REDUCED_COLOR_2)
                require(
                    bgr is not None and np.array_equal(rgb.crop(bgr)[:, :, ::-1], reference[i]),
                    "RGB mismatch",
                )
                frames[i] = crop(bgr)[:, :, ::-1]
            with out.with_suffix(".part").open("wb") as file:
                np.savez(
                    file,
                    rgb=frames,
                    ref=sha256(old.read_bytes()).hexdigest(),
                    digest=sha256(memoryview(frames)).hexdigest(),
                )
            out.with_suffix(".part").replace(out)
            if len(allow) % 100 == 0 or len(allow) == total - 1:
                print(
                    "Detail",
                    total - len(allow),
                    "/",
                    total,
                    "seconds",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    require(not allow, "Incomplete detail cache")


def verify_file(path, old):
    with np.load(path, allow_pickle=False) as f:
        x = f["rgb"]
        require(
            x.shape == SHAPE
            and x.dtype == np.uint8
            and f["ref"].item() == sha256(old.read_bytes()).hexdigest()
            and f["digest"].item() == sha256(memoryview(x)).hexdigest(),
            "Detail cache changed",
        )
    return x


def dataset(cache, folder, part):
    require(part in rgb.PARTS, "Disallowed split")
    paths = sorted((cache / part).glob("*.npz"))
    require(
        [p.name for p in paths] == sorted(p.name for p in (folder / part).glob("*.npz")),
        "Misaligned RGB",
    )
    size = len(paths) * int(np.prod(SHAPE))
    if free_ram() < 6 * 2**30 + size:
        raise SystemExit(75)
    x = np.empty((len(paths), *SHAPE), dtype=np.uint8)
    for i, p in enumerate(paths):
        x[i] = verify_file(folder / part / p.name, p)
    return x.reshape(-1, *SHAPE[1:])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache", "prior", "folder"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    prepare(args.source, args.cache, args.prior, args.folder)
