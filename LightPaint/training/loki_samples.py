"""Build Loki examples from disjoint fixed-camera MIT lighting directions.

The selected inputs and supervision are disjoint for the whole scene, not
just within an example. No thumbnail, target exposure or probe is an input.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import cv2 as cv
import numpy as np
from material import LABELS
from PIL import Image

cv.setNumThreads(1)
PROTOCOL = "Loki/MIT-5-20/1"
SPLITS = {
    "train": {"main", "elm", "willow", "kingston", "summer", "fulkerson", "state", "memorial"},
    "validation": {"joy", "marlborough", "west"},
    "test": {"everett"},
}
SIZES = {"train": 822, "validation": 163, "test": 30}
SOURCE_COUNT = 5
RESPONSE_COUNT = 20


def require(value, why):
    if not value:
        raise ValueError(why)


def directions(scene):
    seed = (PROTOCOL + "/" + scene + "/").encode()
    order = sorted(range(25), key=lambda i: sha256(seed + bytes([i])).digest())
    return sorted(order[:SOURCE_COUNT]), sorted(order[SOURCE_COUNT:])


def scene_key(prefix):
    return sha256((PROTOCOL + prefix).encode()).hexdigest()


def training_keys():
    """Short public scene fingerprints identify the original development split."""
    key_file = Path(__file__).with_name("loki-train-keys.json")
    payload = key_file.read_bytes().replace(b"\r\n", b"\n")
    require(
        sha256(payload).hexdigest() == "ad29abdffda7de9aa1c3e8dd0fbd74d2635f3cc26dfeddefcbb911bd2a5469cb",
        "Changed training allowlist",
    )
    keys = set(json.loads(payload))
    require(len(keys) == SIZES["train"], "Expected all training scene keys")
    return keys


def find_scenes(directory, archive, *, train_only=False):
    require(not train_only or archive == "train", "Training archive required")
    keys = training_keys() if train_only else None
    rows = []
    frames = set()
    with ZipFile(directory / (archive + ".zip")) as z:
        for prefix in sorted(n[:-9] for n in z.namelist() if n.endswith("/meta.json")):
            if keys is not None and scene_key(prefix)[:16] not in keys:
                continue
            meta = json.loads(z.read(prefix + "meta.json"))
            b = meta["building"]
            split = "validation" if archive == "train" and b in SPLITS["validation"] else archive
            require(not train_only or split == "train", "Unexpected building in training allowlist")
            require(b in SPLITS[split], "Unknown building or cross-building contamination")
            require(
                sorted(v["direction_id"] for v in meta["directions"] if v["direction_id"] >= 0)
                == list(range(25)),
                "Expected 25 lighting directions",
            )
            for i in range(25):
                info = z.getinfo(prefix + f"dir_{i}_mip2.jpg")
                sig = (info.CRC, info.file_size)
                require(sig not in frames, "Duplicate image signature inside archive")
                frames.add(sig)
            rows.append((archive, split, b, prefix))
    return rows, frames


def masks(data, meta):
    w, h = 375, 250
    with Image.open(BytesIO(data)) as pic:
        require(pic.mode == "P" and pic.size == (1500, 1000), "Use original indexed MIT masks")
        material = np.asarray(pic.resize((w, h), Image.Resampling.NEAREST)).copy()
    for ball in ("chrome", "gray"):
        bbox = (meta.get(ball) or {}).get("bounding_box")
        if bbox:
            x, y, a, b = (bbox[k] for k in ("x", "y", "w", "h"))
            material[
                max(0, int(y / 16) - 4) : int((y + b) / 16) + 5,
                max(0, int(x / 16) - 4) : int((x + a) / 16) + 5,
            ] = 0
    kernel = np.ones((3, 3), np.uint8)
    clean = cv.dilate(material, kernel) == cv.erode(material, kernel)
    regions = {}
    for i in np.unique(material):
        if i not in LABELS:
            continue
        positions = np.flatnonzero(clean & (material == i))
        if len(positions) >= max(120, 0.0025 * h * w):
            regions[LABELS[i]] = positions
    return regions


def stats(frames, labels):
    """Same five display-space responses as material.measure, on these frames only."""
    require(len(frames) == RESPONSE_COUNT, "Target count changed")
    values = np.asarray(frames, np.int16).reshape(len(frames), -1)
    ref = np.median(values[:, ::11], axis=1)[:, None]
    targets = {}
    for key, pixels in labels.items():
        idx = pixels[np.linspace(0, len(pixels) - 1, min(1024, len(pixels)), dtype=int)]
        y = values[:, idx].astype(np.float32)
        rel = y - ref
        p90, p10 = np.percentile(rel, [90, 10], axis=0)
        changes = p90 - p10
        middle = np.median(y, axis=1)
        upper = np.percentile(y, 95, axis=1)
        local = rel - np.median(rel, axis=0)
        bright = np.mean((local > 36) & (y - middle[:, None] > 32), axis=0)
        targets[key] = np.round(
            [
                np.median(changes),
                np.percentile(changes, 90),
                np.median(upper - middle),
                np.mean((bright > 0) & (bright <= 0.2)) * 100,
                np.median(middle),
            ],
            3,
        ).tolist()
    return targets


def quantiles(rgb):
    """First six Portrait.observe features, sampled with the same integer grid."""
    h, w = rgb.shape[:2]
    k = 2 * np.arange(48) + 1
    r, g, b = rgb[np.ix_(k * h // 96, k * w // 96)].astype(float).transpose(2, 0, 1)
    y = np.sort(np.floor(0.2126 * r + 0.7152 * g + 0.0722 * b + 0.5).ravel())
    return [int(y[(len(y) - 1) * p // 100]) for p in (5, 25, 50, 75, 95, 99)]


def source(rgb, labels):
    y = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).ravel()
    return {
        "q": quantiles(rgb),
        "luma": {
            key: np.percentile(y[indices], [10, 50, 90]).round(1).tolist()
            for key, indices in labels.items()
        },
    }


def measure(z, info):
    _, split, b, prefix = info
    key = scene_key(prefix)
    xdirs, ydirs = directions(key)
    meta = json.loads(z.read(prefix + "meta.json"))
    labels = masks(z.read(prefix + "materials_mip2.png"), meta)
    hashes = []

    def capture(i, mode):
        frame = z.read(prefix + f"dir_{i}_mip2.jpg")
        hashes.append(sha256(frame).hexdigest())
        im = cv.imdecode(np.frombuffer(frame, np.uint8), mode)
        require(im is not None and im.shape[:2] == (250, 375), "Expected MIT mip2 frame")
        return im

    examples = [
        source(cv.cvtColor(capture(i, cv.IMREAD_REDUCED_COLOR_4), cv.COLOR_BGR2RGB), labels)
        for i in xdirs
    ]
    targets = stats([capture(i, cv.IMREAD_REDUCED_GRAYSCALE_4) for i in ydirs], labels)
    return {
        "protocol": PROTOCOL,
        "key": key,
        "split": split,
        "building": b,
        "sources": xdirs,
        "responses": ydirs,
        "hashes": hashes,
        "input": examples,
        "target": targets,
    }


def extract(directory, out, split, workers, *, train_only=False):
    archive = "test" if split == "test" else "train"
    rows, _ = find_scenes(directory, archive, train_only=train_only)
    rows = [r for r in rows if r[1] == split]
    require(len(rows) == SIZES[split], "Wrong number of scenes")
    out.mkdir(exist_ok=True, parents=True)
    dest = out / (split + ".ndjson")
    require(not dest.exists(), f"Refusing to overwrite {dest.name}")
    temp = dest.with_suffix(".partial")
    seen = set()
    with (
        ZipFile(directory / (archive + ".zip")) as z,
        ThreadPoolExecutor(workers) as pool,
        temp.open("w", encoding="utf8", newline="\n") as f,
    ):
        for i, row in enumerate(pool.map(lambda t: measure(z, t), rows), start=1):
            for h in row["hashes"]:
                require(h not in seen, "Duplicate lighting image")
                seen.add(h)
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            if i % 100 == 0 or i == len(rows):
                print(split, i, "/", len(rows), flush=True)
    temp.replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="Prepare the sealed test after selection")
    mode.add_argument(
        "--train-only", action="store_true", help="Prepare only the eight training buildings"
    )
    p.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3))
    a = p.parse_args()
    splits = ["test"] if a.test else ["train"] if a.train_only else ["train", "validation"]
    for split in splits:
        extract(a.archives, a.output, split, a.jobs, train_only=a.train_only)


if __name__ == "__main__":
    main()
