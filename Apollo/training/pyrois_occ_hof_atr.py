"""Blind ATR accessory controls for the locked hand-only alert.

No updates to Aethon, trained weights, app code, action thresholds or photos.
The full experiment needs the original private caches and blind review.
"""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
import pyrois_occ_hof_fit as hand
from pyrois_occ_hof_fit import core, model

HERE = Path(__file__).resolve().parent
PLAN = HERE / "pyrois_occ_hof_atr_plan.json"
LOCK = "fedcc6ad76240fb3036f34c9098d4ba1a4eb274f539cf746d8f40eaba8d013b5"
CFG = core.read(PLAN)
GROUPS = ("plain", "glasses", "hat", "both")
LIMIT = 72
REASONS = ("possibleHand", "competingOccluder", "wrongCategory", "uncertain")


def signature():
    if core.digest(PLAN) != LOCK or hand.EXPECTED != CFG["handProtocol"] or CFG["enabled"]:
        raise ValueError("Unexpected ATR hand experiment")
    return {
        "protocol": LOCK,
        "program": core.digest(Path(__file__)),
        "geometry": core.digest(HERE / "pyrois_occ_cos.py"),
        "hand": hand.signature(),
    }


def group(label, det):
    """Return a conservative proxy from existing native-scale ATR annotations."""
    if label.ndim != 2 or label.dtype != np.uint8 or int(label.max()) > 17:
        raise ValueError("Invalid ATR labels")
    cx, cy, w, h, _ = det
    y, x = np.ogrid[: label.shape[0], : label.shape[1]]
    dx = (x + 0.5 - cx) / w
    dy = (y + 0.5 - cy) / h
    inner = (dx / 0.39) ** 2 + ((dy - 0.04) / 0.42) ** 2 <= 1
    if inner.sum() < 20:
        return "footprint"
    v = label[inner]
    if (v == 11).mean() < 0.35 or np.isin(v, [1, 2, 3, 11]).mean() < 0.90:
        return "lowCoverage"
    outer = (dx / 0.62) ** 2 + ((dy - 0.04) / 0.62) ** 2 <= 1
    if np.any(label[outer] >= 14):
        return "armBagScarf"
    glasses = (v == 3).mean() >= 0.01
    cap = (abs(dx) <= 0.85) & (dy >= -1.3) & (dy <= 0.15)
    hat = (label[cap] == 1).sum() >= 64
    if (not hat and np.any(label == 1)) or (not glasses and np.any(label == 3)):
        return "weakAccessory"
    return GROUPS[int(glasses) + 2 * int(hat)]


def fit_frames(root, work):
    from io import BytesIO

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    source = work.parent / "atr-partition/manifest.json"
    file = root / "ATR/train-00000-of-00002.parquet"
    if core.sha(source) != CFG["manifest"] or core.sha(file) != CFG["file"]:
        raise ValueError("Expected Aethon v1.2 inventory")
    rows = core.read(source)["groups"]["fit"]
    signature_bytes = "".join(r["key"] for r in rows).encode("ascii")
    if len(rows) != 7178 or hashlib.sha256(signature_bytes).hexdigest() != CFG["fit"]:
        raise ValueError("Changed fitting partition")
    offsets = {r["index"]: (i, r["key"]) for i, r in enumerate(rows)}
    idx = 0
    count = 0
    for batch in pq.ParquetFile(file).iter_batches(batch_size=32, use_threads=False):
        for j in range(len(batch)):
            pos = idx
            idx += 1
            if pos not in offsets:
                continue
            which, key = offsets[pos]
            item = batch.slice(j, 1).to_pylist()[0]
            with Image.open(BytesIO(item["pixel_values"]["bytes"])) as im:
                rgb = np.asarray(im.convert("RGB"))
            with Image.open(BytesIO(item["label"]["bytes"])) as lbl:
                label = np.asarray(lbl)
            if hashlib.sha256(rgb.tobytes()).hexdigest() != key or label.shape != rgb.shape[:2]:
                raise ValueError("Changed RGB or label geometry")
            count += 1
            yield which, rgb, label
    if count != len(rows):
        raise ValueError("Missing indexed frames")


def pair(rgb):
    from pyrois_occ_cos import hashes

    return hashlib.sha256(rgb.tobytes()).hexdigest(), hashes(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY))


def build(root, work):
    import pyrois_occ_cos as co

    out = work / "screen.json"
    if out.exists():
        raise ValueError("Already screened")
    proof = signature()
    work.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    co.inference.THREADS = 1
    net = co.inference.Models(adapters=False)
    pool = []
    counts = Counter()
    for j, (index, rgb, label) in enumerate(fit_frames(root, work)):
        state, det, crop = co.detect(net, rgb)
        result = group(label, det) if state == "single" else state
        counts[result] += 1
        if result in GROUPS:
            image = co.resize(crop)
            pool.append(
                (index, result, pair(image), cv.imencode(".png", image[:, :, ::-1])[1].tobytes())
            )
        if (j + 1) % 1000 == 0:
            print(j + 1, "screened", flush=True)
    used = co.Index()
    for r in core.dataset(work.parent)["rows"]:
        used.add(*pair(core.read_frame(work.parent, r)))
    chosen = []
    excluded = Counter()
    taken = Counter()
    for _, key, raw, png in sorted(pool):
        if taken[key] == LIMIT:
            excluded["beyondCap"] += 1
            continue
        match = used.check(*raw)
        if match:
            excluded[match] += 1
            continue
        used.add(*raw)
        rank = len(chosen)
        file = f"crop-{rank:04d}.png"
        (work / file).write_bytes(png)
        chosen.append({"group": key, "file": file, "digest": hashlib.sha256(png).hexdigest()})
        taken[key] += 1
    record = {
        "code": proof,
        "scanned": dict(counts),
        "exclusions": dict(excluded),
        "screen": dict(taken),
        "rows": chosen,
    }
    core.write(out, record)
    print("No scores opened", counts, taken, excluded, core.digest(out))


def freeze(work):
    import pyrois_occ_cos as co

    path = work / "frozen.json"
    if path.exists() or (work / "diagnostic.json").exists():
        raise ValueError("Already frozen")
    record = core.read(work / "screen.json")
    check = core.read(work / "blind-review.json")
    if record["code"] != signature() or check["input"] != core.digest(work / "screen.json"):
        raise ValueError("Changed screen")
    marks = check["marks"]
    if len(marks) != len(record["rows"]) or set(marks) - set(REASONS + ("eligible",)):
        raise ValueError("Review each frame")
    used = co.Index()
    pilot = work.parent / "vlm"
    for row in core.read(pilot / "pilot.json")["rows"]:
        used.add(*pair(core.read_frame(pilot, row)))
    output = []
    omitted = Counter()
    for row, reason in zip(record["rows"], marks, strict=True):
        if reason != "eligible":
            omitted[reason] += 1
            continue
        hit = used.check(*pair(core.read_frame(work, row)))
        if hit:
            omitted[hit] += 1
            continue
        output.append(row)
    report = {k: v for k, v in record.items() if k != "rows"}
    report.update(
        {
            "input": check["input"],
            "review": core.digest(work / "blind-review.json"),
            "pilot": core.digest(pilot / "pilot.json"),
            "excludedAfterScreen": dict(omitted),
            "rows": output,
        }
    )
    core.write(path, report)
    print("Locked", len(output), dict(omitted), core.digest(path))


def summary(votes):
    count = len(votes)
    rate = float(votes.mean()) if count else None
    return {
        "frames": count,
        "alerts": int(votes.sum()),
        "alertRate": rate,
        "warning": bool(rate > 0.15) if count >= 35 else None,
    }


def evaluate(work, gpu):
    out = work / "diagnostic.json"
    if out.exists():
        raise ValueError("Already evaluated")
    f = core.read(work / "frozen.json")
    pilot = work.parent / "vlm"
    confirm = core.read(pilot / "hand-confirm.json")
    lock, head = hand.locked(pilot)
    if (
        f["code"] != signature()
        or f["pilot"] != core.digest(pilot / "pilot.json")
        or f["input"] != core.digest(work / "screen.json")
        or f["review"] != core.digest(work / "blind-review.json")
        or confirm["lock"] != lock
    ):
        raise ValueError("Changed protocol or hand alert")
    device = core.Backend(gpu)
    net = model.checked_model(work.parent, device.device)
    rows = f.pop("rows")
    features = np.empty((len(rows), 2, model.WIDTH), np.float32)
    for i in range(0, len(rows), 2):
        pics = [core.read_frame(work, r) for r in rows[i : i + 2]]
        features[i : i + len(pics)] = model.describe(net, pics, device.device)
        if i % 100 == 0:
            device.check()
    device.check()
    tags = np.asarray([r["group"] for r in rows])
    votes = hand.logits(features, head) >= head["cutoff"]
    by_group = {key: summary(votes[tags == key]) for key in GROUPS}
    results = {
        "version": CFG["version"],
        "enabled": False,
        "lock": lock,
        "screening": f,
        "frozen": core.digest(work / "frozen.json"),
        "backend": device.stats,
        "groups": by_group,
        "accessories": summary(votes[tags != "plain"]),
        "all": summary(votes),
        "scope": "ATR training photos already used in Aethon, new for Pyrois. Accessory masks plus a single visual review, no independent hand-negative annotations. No estimate of recall, real-world prevalence or author independence.",
    }
    core.write(out, results)
    print(results["groups"], results["accessories"], results["all"], flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("stage", choices=["build", "freeze", "evaluate"])
    arg.add_argument("--cpu", action="store_true")
    args = arg.parse_args()
    folder = args.root / "pyrois-lab" / core.DIR / "atr-controls"
    if args.stage == "build":
        build(args.root, folder)
    elif args.stage == "freeze":
        freeze(folder)
    else:
        evaluate(folder, not args.cpu)
