"""Freeze locally marked RGB cases and sample distinct-account controls. No scoring."""

import argparse
from pathlib import Path

import numpy as np
import pyrois_prop_capture as cap
import pyrois_review_data as rv
from pyrois_guard_data import data, digest

LOCK = {
    "screen": "6b14f61ae4f9e14657dc709ca9de541abaca4edd0275d6a6e93066f5c48f5e49",
    "labels": "04d54f7c160b9605d82d9039d03339e88134f9e8a7bc3bea1de338e79cb23b09",
}


def select(rows, marks):
    """Keep all positive cases, admit only one negative from any other account."""
    if len(rows) != len(marks) or any(k not in [0, 1, 2, 3, 4, "?"] for k in marks):
        raise ValueError("Invalid visual references")
    positives = [i for i, k in enumerate(marks) if k not in (0, "?")]
    users = {rows[i]["author"] for i in positives}
    order = sorted(
        (i for i, k in enumerate(marks) if k == 0),
        key=lambda i: data.digest((rv.CFG["seed"] + "/" + rows[i]["sha"]).encode()),
    )
    chosen = positives.copy()
    for i in order:
        author = rows[i]["author"]
        if author not in users:
            chosen.append(i)
            users.add(author)
        if len(chosen) == 4 * len(positives):
            break
    if not positives or len(chosen) != 4 * len(positives):
        raise ValueError("Insufficient distinct-account controls")
    return sorted(chosen)


def marked(root):
    work = root / "pyrois-lab" / rv.DIR
    for k, sha in LOCK.items():
        if digest(work / (k + ".json")) != sha:
            raise ValueError("Visual review changed")
    screen = data.read(work / "screen.json")
    labels = data.read(work / "labels.json")
    if screen["protocol"] != rv.LOCK:
        raise ValueError("Wrong visual screening protocol")
    pool = rv.candidates(root)
    rows = []
    for i, row in enumerate(screen["rows"]):
        if data.digest((work / f"card-{i:04d}.png").read_bytes()) != row["rgbDigest"]:
            raise ValueError("Different RGB card")
        original = pool[row["id"]]
        rows.append({**row, "source": original, "author": original["author"]})
    selected = select(rows, labels)
    if len(selected) != 136:
        raise ValueError("Unexpected cohort size")
    for index, i in enumerate(selected):
        row = rows[i]
        rgb = rv.parent.load(row["source"])
        square, where, _ = rv.cos.crop(rgb, row["det"])
        if data.digest(square.tobytes()) != row["sha"]:
            raise ValueError("Changed source crop")
        yield {
            "index": index,
            "sha": row["sha"],
            "rgb": rgb,
            "where": where,
            "det": row["det"],
            "author": row["author"],
            "reference": labels[i],
        }


def dest(root, ex):
    return root / "pyrois-lab" / rv.DIR / f"frozen-{ex['index']:03d}.npz"


def load(path, ex):
    view = cap.load(path, ex)
    if view["reviewProtocol"] != rv.LOCK:
        raise ValueError("Wrong review fixture")
    return view


def settings():
    return {
        "protocol": rv.LOCK,
        "marks": LOCK,
        "capture": digest(Path(__file__)),
        "screen": digest(Path(rv.__file__)),
        "parentCapture": digest(Path(cap.__file__)),
        "parentScreen": digest(Path(rv.parent.__file__)),
        "app": cap.low.setup.configuration(),
        "collector": digest(Path(cap.low.setup.__file__)),
        "lowMemory": digest(Path(cap.low.__file__)),
    }


def run(root, part="capture", check=lambda: None):
    if cap.low.inference.compute.MODE != "cpu" or part != "capture":
        raise ValueError("Expected the CPU capture pass")
    check()
    work = root / "pyrois-lab" / rv.DIR
    config = settings()
    freeze = work / "capture.json"
    if freeze.exists() and data.read(freeze) != config:
        raise ValueError("Changed capture code")
    data.write(freeze, config)
    model = cap.low.setup.Recorder()
    cap.low.parity_guard(root, model)
    hands = cap.Hands(root / "pyrois-lab" / "handpose")
    check()
    total = 0
    for ex in marked(root):
        path = dest(root, ex)
        if not path.exists():
            info = cap.generate(model, hands, ex, "screen")
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(
                tmp, **info, protocolKey=cap.src.PROTOCOL, payload=ex["sha"], reviewProtocol=rv.LOCK
            )
            tmp.replace(path)
        load(path, ex)
        check()
        total += 1
        if total % 4 == 0:
            print(total, "captured", flush=True)
    print(total, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
