"""Match independent material labels to the exact visible, reported Apollo regions.
No photographs, source identities or geometry are exported to the application.
"""

import argparse
import base64
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import phlegon_measure as measure
import regions
from phlegon_measure import Models, compute, cv, np


def unique_rows(root):
    """Remove exact, reflected and conservative thumbnails before model fitting."""
    index = []
    blocks = []
    seen = set()
    rejected = []
    for text in (root / "sources.ndjson").read_text("utf8").splitlines():
        row = json.loads(text)
        file = root / "dms" / (str(int(row["id"])) + ".npz")
        if not file.exists():
            continue
        with np.load(file, allow_pickle=False) as z:
            x = z["small"].astype(np.float64)
            sha = z["sha"].item()
        if sha in seen:
            rejected.append(row["split"])
            continue
        seen.add(sha)
        if x.std() < 6:
            rejected.append(row["split"])
            continue
        x = (x - x.mean()) / x.std()
        blocks.append(np.stack([x.ravel(), x[:, ::-1].ravel()]))
        index.append(row)
    if not blocks:
        raise ValueError("No material outputs")
    blocks = np.stack(blocks)
    best = (
        np.maximum(blocks[:, 0] @ blocks[:, 0].T, blocks[:, 1] @ blocks[:, 0].T)
        / blocks.shape[2]
    )
    keep = []
    for i, row in enumerate(index):
        if np.any(best[i, :i] > 0.974):
            rejected.append(row["split"])
        else:
            keep.append(row)
    return keep, Counter(rejected)


class Replay(Models):
    def __init__(self, backend):
        super().__init__()
        self.backend = backend
        self.dms_device = "cpu"  # Only used for uncached foreground crops.
        self.frame = None
        self.material0 = None
        self.cached = None

    def onnx(self, key):
        if key not in self.nets:
            from inference import ort
            from registry import model_path

            cpu = self.backend == "cpu" or key not in ("ade2", "objects")
            self.nets[key] = compute.session(ort, model_path(key), 3, force_cpu=cpu)
        return self.nets[key]

    def run(self, key, *args, **kwargs):
        # Preload using the requested device. Models.run alone would select
        # the process-wide automatic provider even for a CPU-only pass.
        self.onnx(key)
        return super().run(key, *args, **kwargs)

    def scene(self, rgb, **kw):
        if self.cached is None:
            return super().scene(rgb, **kw)
        return self.cached[0]

    def instances(self, rgb):
        if self.cached is None:
            return super().instances(rgb)
        return self.cached[1]

    def material(self, rgb):
        if rgb is self.frame:
            return (self.material0.copy(), self.scores.copy())
        return super().material(rgb)

    def extract(self, rgb, mat, p):
        self.frame = rgb
        self.material0 = mat
        self.scores = p
        return regions.scan(self, rgb)


def available_mb():
    if sys.platform == "win32":
        import ctypes as c

        # MEMORYSTATUSEX begins with two DWORDs followed by seven DWORDLONGs.
        buf = (c.c_uint64 * 8)()
        buf[0] = c.sizeof(buf)
        if c.windll.kernel32.GlobalMemoryStatusEx(c.byref(buf)):
            return buf[2] // (1 << 20)
    if Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return None


def cache_file(root, row, net, stage, dest):
    key = str(int(row["id"]))
    with np.load(root / "dms" / (key + ".npz"), allow_pickle=False) as z:
        im, sha = measure.read_photo(root / "photos" / (key + ".jpg"), int(z["edge"]))
        if sha != z["sha"].item() or im.shape[:2] != z["mat"].shape:
            raise ValueError("Wrong source")
    if stage == "scene":
        labels, scores = net.scene(im)
        data = {"labels": labels, "scores": scores}
    elif stage == "objects":
        items = net.instances(im)
        pixels = im.shape[0] * im.shape[1]
        bits = np.zeros((len(items), (pixels + 7) // 8), np.uint8)
        for i, (_, _, mask) in enumerate(items):
            bits[i] = np.packbits(mask)
        data = {
            "ids": np.asarray([i[0] for i in items], np.uint16),
            "scores": np.asarray([i[1] for i in items], np.float64),
            "masks": bits,
        }
    else:
        raise ValueError("Expected scene or objects pass")
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, sha=sha, dims=im.shape[:2], **data)
    tmp.replace(dest)


def replay(root, key, digest, dims):
    saved = []
    for stage in ("scene", "objects"):
        with np.load(
            root / ("pred-" + stage) / (key + ".npz"), allow_pickle=False
        ) as z:
            if z["sha"].item() != digest or tuple(z["dims"]) != dims:
                raise ValueError("Prediction cache refers to a different image")
            if stage == "scene":
                saved.append((z["labels"], z["scores"]))
            else:
                masks = np.unpackbits(z["masks"], axis=1, count=int(np.prod(dims)))
                saved.append(
                    [
                        (int(i), float(s), m.reshape(dims).astype(bool))
                        for i, s, m in zip(z["ids"], z["scores"], masks, strict=True)
                    ]
                )
    return tuple(saved)


def measure_file(root, row, net, from_cache=False):
    key = str(int(row["id"]))
    with np.load(root / "dms" / (key + ".npz"), allow_pickle=False) as z:
        im, digest = measure.read_photo(
            root / "photos" / (key + ".jpg"), int(z["edge"])
        )
        if digest != z["sha"].item():
            raise ValueError("Source changed")
        mat, p = z["mat"], z["p"]
    _h, _w = mat.shape
    net.cached = replay(root, key, digest, mat.shape) if from_cache else None
    report = net.extract(im, mat, p)
    result = claims_for(report, mat, measure.grid(row, mat.shape))
    return {
        "sourceHash": digest,
        "split": row["split"],
        "group": hashlib.sha256(str(row["uid"]).encode()).hexdigest(),
        "claims": result,
    }


def claims_for(report, mat, gt):
    """Evaluate the original claims on the owner grid with hidden targets."""
    if mat.shape != gt.shape:
        raise ValueError("Target must align with the owner grid")
    encoded = np.frombuffer(base64.b64decode(report["mask"]), np.uint8)
    owner = cv.imdecode(encoded, cv.IMREAD_COLOR)[:, :, 2]
    if owner.shape != mat.shape:
        raise ValueError("Invalid owner grid")
    result = []
    for node in report["nodes"]:
        if node["kind"] not in ("scene", "instance"):
            continue
        mask = owner == node["id"]
        area = int(mask.sum())
        for v in node["materials"]:
            if v["conflict"]:
                continue
            claim = (mat == v["id"]) & mask
            n = int(claim.sum())
            if n < 120:
                continue
            valid = claim & (gt > 0)
            support = int(valid.sum())
            if support < 75 or support < 0.14 * n:
                continue
            hit = int((gt[valid] == v["id"]).sum())
            result.append(
                {
                    "key": v["key"],
                    "kind": node["kind"],
                    "label": node["label"],
                    "share": v["share"],
                    "confidence": v["confidence"],
                    "score": node["confidence"],
                    "coverage": node["coverage"],
                    "luma": node["luma"],
                    "uncertain": bool(v["uncertain"]),
                    "hits": hit,
                    "n": support,
                    "claim": n,
                    "area": area,
                }
            )
    return result


def run(root, backend, limit, stage="direct", reserve=0):
    pred = stage in ("scene", "objects")
    dest = root / ("pred-" + stage if pred else "claims")
    dest.mkdir(exist_ok=True)
    for key in (
        "OYSTER_PHLEGON_ADAPTER",
        "OYSTER_EOUS_ADAPTER",
        "OYSTER_PYROIS_VERSION",
        "OYSTER_APOLLO_BASELINE",
    ):
        os.environ.pop(key, None)
    net = Replay(backend)
    start = time.monotonic()
    num = 0
    count = Counter()
    rows, removed = unique_rows(root)
    print(len(rows), "unique", removed, flush=True)
    for row in rows:
        key = str(int(row["id"]))
        if (root / "claims" / (key + ".json")).is_file():
            continue
        path = dest / (key + (".npz" if pred else ".json"))
        if path.exists():
            continue
        if reserve:
            avail = available_mb()
            if avail is not None and avail < reserve:
                print("Checkpoint", num, "free MB", avail, flush=True)
                return
        if pred:
            cache_file(root, row, net, stage, path)
        else:
            value = measure_file(root, row, net, stage == "combine")
            buf = path.with_suffix(".part")
            buf.write_text(json.dumps(value, separators=(",", ":")), encoding="utf8")
            buf.replace(path)
        count[row["split"]] += 1
        num += 1
        if num == 1 or num % 40 == 0:
            print(
                num,
                count,
                round(time.monotonic() - start, 1),
                net.devices(),
                flush=True,
            )
        if limit and num >= limit:
            break
    print(
        "complete",
        num,
        count,
        round(time.monotonic() - start, 1),
        net.devices(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--backend", choices=["cpu", "auto"], default="auto")
    p.add_argument(
        "--stage", choices=("direct", "scene", "objects", "combine"), default="direct"
    )
    p.add_argument("--reserve-mb", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.backend, a.limit, a.stage, a.reserve_mb)
