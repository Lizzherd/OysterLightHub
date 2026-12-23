"""Read new ATR frames only and seal per-image partitions for Aethon 1.2."""

import argparse
import hashlib
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from registry import RUNTIME

if RUNTIME.is_dir():
    sys.path.insert(0, str(RUNTIME))

import numpy as np

PLAN_FILE = HERE / "aethon_v12-plan.json"
LOCK = "77c186e8d8fefa1847b9bb67119d17659a2b70a538463f4e0258d2a94ce9acab"
SOURCES = {
    "train": (
        "train-00000-of-00002.parquet",
        "bbda2f07f8367d65545d4943ecaa13aeec01ac9c60fa77fc1ae7f981ec1592d1",
    ),
    "validation": (
        "validation-00000-of-00001.parquet",
        "a873c845417db2a8e6cc954a645f9e1723c7a6f30dbf046485dbda7779fc9568",
    ),
}
GROUPS = ("fit", "calibration", "development", "audit")
SIZE = (128, 176)
UNIFORM = 2048


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_bytes(
        (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf8")
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text("utf8"))


def plan(out):
    encoded = PLAN_FILE.read_bytes().replace(b"\r\n", b"\n")
    require(sha(encoded) == LOCK, "Changed experiment plan")
    out.mkdir(exist_ok=True, parents=True)
    snapshot = out / "plan.json"
    if not snapshot.exists():
        snapshot.write_bytes(encoded)
    require(sha(snapshot.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Wrong local plan")
    return json.loads(encoded)


def scan_rows(folder, group, *, photos_only=False, take=None):
    import pyarrow.parquet as pq

    name, pinned = SOURCES[group]
    path = folder / name
    require(digest(path) == pinned, "Unexpected ATR archive")
    reader = pq.ParquetFile(path)
    offset = 0
    cols = ["pixel_values"] if photos_only else None
    for batch in reader.iter_batches(batch_size=48, columns=cols):
        for i in range(len(batch)):
            if take is not None and offset + i not in take:
                continue
            yield offset + i, batch.slice(i, 1).to_pylist()[0]
        offset += len(batch)


def photo(row):
    from PIL import Image

    with Image.open(BytesIO(row["pixel_values"]["bytes"])) as pic:
        return np.asarray(pic.convert("RGB"))


def perceptual(rgb):
    from PIL import Image

    x = np.asarray(Image.fromarray(rgb).convert("L").resize((9, 8), Image.Resampling.BOX))

    def bits(v):
        return int.from_bytes(np.packbits(v[:, 1:] > v[:, :-1]).tobytes(), "big")

    return bits(x), bits(x[:, ::-1])


class Near:
    def __init__(self):
        self.blocks = {}

    @staticmethod
    def parts(x):
        for i in range(5):
            yield i, (x >> (i * 13)) & 8191

    def seen(self, x):
        # Hamming distance <=4 must leave at least one of five blocks equal.
        return any(
            (x ^ y).bit_count() <= 4 for block in self.parts(x) for y in self.blocks.get(block, ())
        )

    def accept(self, pair):
        for x in set(pair):
            for part in self.parts(x):
                self.blocks.setdefault(part, []).append(x)


def inventory(folder, old, out):
    cfg = plan(out)
    dest = out / "manifest.json"
    require(not dest.exists(), "Manifest already sealed")
    old_keys = {t.stem for t in old.glob("*.npz")}
    require(
        len(old_keys) == 1000 and all(len(k) == 64 for k in old_keys),
        "Expected original frozen cache names",
    )
    previous = {k: set() for k in SOURCES}
    near = Near()
    records = {k: [] for k in SOURCES}
    scanned = {}
    for src in SOURCES:
        n = 0
        for i, row in scan_rows(folder, src, photos_only=True):
            rgb = photo(row)
            key = sha(rgb.tobytes())
            pair = perceptual(rgb)
            if key in old_keys:
                previous[src].add(key)
                near.accept(pair)
            else:
                records[src].append((key, i, pair))
            n += 1
            if n % 2000 == 0:
                print("Inventory", src, n, flush=True)
        scanned[src] = n
    old_counts = {s: len(v) for s, v in previous.items()}
    require(old_counts == {"train": 640, "validation": 160}, "Unexpected prior image overlap")
    selected = {g: [] for g in GROUPS}
    seen = set(old_keys)
    removed = {}
    for src in ("validation", "train"):
        exact = similar = used = 0
        for key, i, pair in sorted(
            records[src], key=lambda r: sha((str(cfg["seed"]) + "/" + r[0]).encode("ascii"))
        ):
            if key in seen:
                exact += 1
                continue
            if near.seen(pair[0]) or near.seen(pair[1]):
                similar += 1
                continue
            near.accept(pair)
            seen.add(key)
            if src == "train":
                group = "calibration" if used % 20 == 0 else "fit"
            else:
                group = "development" if used % 2 == 0 else "audit"
            selected[group].append({"key": key, "index": i})
            used += 1
        removed[src] = {"exact": exact, "similar": similar}
    counts = {k: len(v) for k, v in selected.items()}
    require(
        min(counts.values()) >= 100 and sum(counts.values()) == len(seen) - len(old_keys),
        "Insufficient independent samples",
    )
    report = {
        "plan": LOCK,
        "sourceRows": scanned,
        "priorImages": old_counts,
        "removed": removed,
        "selected": counts,
        "priorKeyDigest": sha("".join(sorted(old_keys)).encode("ascii")),
        "partitions": {
            k: sha("".join(t["key"] for t in rows).encode("ascii")) for k, rows in selected.items()
        },
    }
    write(dest, {"summary": report, "groups": selected})
    write(out / "split.json", dict(report, manifest=digest(dest)))
    print("Sealed partitions", counts, "rejected", removed, flush=True)


def groups(out):
    plan(out)
    audit = read(out / "split.json")
    src = out / "manifest.json"
    require(audit["plan"] == LOCK and audit["manifest"] == digest(src), "Changed split lock")
    rows = read(src)["groups"]
    keys = [r["key"] for part in rows.values() for r in part]
    require(
        len(keys) == len(set(keys)) and set(rows) == set(GROUPS), "Repeated image or missing partition"
    )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["inventory", "features", "audit"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--old", type=Path, help="Original gear-pixels directory, read names only")
    a = p.parse_args()
    if a.action == "inventory":
        require(a.old is not None, "Missing old cache index")
        inventory(a.source, a.old, a.output)
    else:
        extract(a.source, a.output, a.action == "audit")


def locations(y, key, rare_ids):
    rng = np.random.default_rng(int(key[:12], 16))
    points = rng.choice(y.size, UNIFORM, replace=False)
    selected = np.zeros(y.shape, dtype=bool)
    selected[points] = True
    extension = []
    for cls in rare_ids:
        extra = np.flatnonzero((y == cls) & ~selected)
        if len(extra):
            extension.append(rng.choice(extra, min(64, len(extra)), replace=False))
    indices = np.concatenate([points, *extension])
    weight = np.ones(len(indices), np.float32)
    observed = y[indices]
    for cls in rare_ids:
        rows = observed == cls
        if rows.any():
            weight[rows] = np.count_nonzero(y == cls) * UNIFORM / (len(y) * rows.sum())
    return indices, weight


def cache_row(model, row, key, group, cfg):
    import clothing_samples as source
    import cv2 as cv
    from PIL import Image

    rgb = photo(row)
    require(sha(rgb.tobytes()) == key, "RGB key mismatch")
    human = model.run("human", rgb, (384, 576))[0]
    mirror = model.run("human", np.ascontiguousarray(rgb[:, ::-1]), (384, 576))[0]
    body = (human + mirror[:, :, ::-1]) / 2
    gear = model.run("clothes", rgb, (512, 512))[0]
    require(model.devices() == {"human": "CUDA", "clothes": "CUDA"}, "CUDA required for both encoders")
    with Image.open(BytesIO(row["label"]["bytes"])) as pic:
        mask = np.asarray(pic.resize(SIZE, Image.Resampling.NEAREST))
    require(mask.ndim == 2 and mask.max() <= 17, "Unknown ATR label")
    labels = source.MAPPING[mask.ravel()]
    if group == "fit":
        indices, weight = locations(labels, key, cfg["rareIds"])
    elif group == "calibration":
        indices = np.random.default_rng(int(key[:12], 16)).choice(labels.size, UNIFORM, replace=False)
        weight = np.ones(UNIFORM, np.float32)
    else:
        indices = slice(None)
        weight = np.empty(0, dtype=np.float32)
    features = np.stack(
        [cv.resize(t, SIZE).ravel()[indices] for z in (body, gear) for t in z], axis=1
    ).astype(np.float16)
    y = labels[indices]
    require(np.isfinite(features).all() and features.shape == (len(y), 36), "Invalid cache features")
    return features, y, weight


def cache_name(out, group, key):
    return out / "features" / group / (key + ".npz")


def get(out, group, key):
    with np.load(cache_name(out, group, key), allow_pickle=False) as f:
        require(
            str(f["lock"]) == LOCK and str(f["group"]) == group and str(f["key"]) == key,
            "Mismatched cache row",
        )
        x, y, w = f["x"], f["y"], f["weight"]
    size = len(y)
    require(
        x.dtype == np.float16
        and y.dtype == np.uint8
        and w.dtype == np.float32
        and x.shape == (size, 36)
        and y.ndim == w.ndim == 1
        and y.max() < 15
        and np.isfinite(x).all()
        and np.isfinite(w).all(),
        "Bad logits or labels",
    )
    if group in ("fit", "calibration"):
        require(
            size == len(w) and UNIFORM <= size <= UNIFORM + 256 and (w > 0).all(), "Wrong sample count"
        )
    else:
        require(size == SIZE[0] * SIZE[1] and len(w) == 0, "Incomplete dense evaluation")
    return x, y, w


def extract(folder, out, audit):
    cfg = plan(out)
    rows = groups(out)
    if audit:
        selection = read(out / "selection.json")
        require(
            selection["eligible"]
            and selection["protocol"] == LOCK
            and digest(out / "candidate.json") == selection["sha256"]
            and selection["manifest"] == digest(out / "manifest.json"),
            "No eligible sealed candidate",
        )
    import inference
    import torch

    require(inference.compute.ACTIVE == "cuda" and torch.cuda.is_available(), "Install Apollo CUDA first")
    import PIL
    import pyarrow

    inference.THREADS = 2
    model = inference.Models(adapters=False)
    suffix = "audit" if audit else "features"
    progress = out / (suffix + "-progress.json")
    lock = out / (suffix + "-complete.json")
    group_order = ["audit"] if audit else ["fit", "calibration", "development"]
    filenames = [HERE.parent / f for f in ("models.json", "inference.py", "apollo_compute.py")] + [
        HERE / "clothing_samples.py"
    ]
    from registry import model_path

    stamp = {
        "protocol": LOCK,
        "manifest": digest(out / "manifest.json"),
        "torch": torch.__version__,
        "pillow": PIL.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "numpy": np.__version__,
        "onnx": inference.ort.__version__,
        "cv": inference.cv.__version__,
        "pyarrow": pyarrow.__version__,
        "weights": {k: digest(model_path(k)) for k in ("human", "clothes")},
        "code": sha(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in filenames)),
    }
    marker = out / "encoder-config.json"
    if marker.exists():
        require(read(marker) == stamp, "Encoder version or settings mismatch")
    else:
        write(marker, stamp)
    start = time.perf_counter()
    count = 0
    done = 0
    total = sum(len(rows[k]) for k in group_order)
    print("Encoder cache", suffix, stamp["device"], total, flush=True)
    for src in ["validation"] if audit else ["train", "validation"]:
        todo = {}
        for group in group_order:
            if (group in ("fit", "calibration")) != (src == "train"):
                continue
            for item in rows[group]:
                key = item["key"]
                dest = cache_name(out, group, key)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    get(out, group, key)
                    done += 1
                    continue
                todo[item["index"]] = (group, key, dest)
        if not todo:
            continue
        for i, row in scan_rows(folder, src, take=todo):
            group, key, dest = todo[i]
            x, y, w = cache_row(model, row, key, group, cfg)
            tmp = dest.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.savez(stream, x=x, y=y, weight=w, group=group, lock=LOCK, key=key)
            tmp.replace(dest)
            count += 1
            done += 1
            if count in (1, 10) or count % 100 == 0 or done == total:
                elapsed = time.perf_counter() - start
                state = {
                    "images": done,
                    "planned": total,
                    "elapsedSeconds": round(elapsed, 2),
                    "providers": model.devices(),
                    "imagesPerSecond": round(count / elapsed, 3),
                    "freeGPU_MiB": round(torch.cuda.mem_get_info()[0] / 2**20),
                }
                print(state, flush=True)
                write(progress, state)
    require(done == total, "Missing cache rows")
    for group in group_order:
        require(
            len(list((out / "features" / group).glob("*.npz"))) == len(rows[group]),
            "Missing or extraneous cache rows",
        )
    write(
        lock,
        {
            "protocol": LOCK,
            "encoder": digest(marker),
            "manifest": digest(out / "manifest.json"),
            "images": done,
            "providers": {"human": "CUDA", "clothes": "CUDA"},
        },
    )


if __name__ == "__main__":
    main()
