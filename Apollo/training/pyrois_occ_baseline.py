"""Choose independent RGB cases and record frozen dev.3 evidence without scoring."""

import argparse
from pathlib import Path

import numpy as np
import pyrois_occ_cos as co
import pyrois_prop_capture as cap
import pyrois_review_alert as old
import pyrois_review_capture as review
from pyrois_guard_data import data, digest

SCREEN = {
    "screen": "6b1faf49f7f102edd5f257902db609760285c4cc9165958e20efeb0ad9cd9fc8",
    "labels": "3ab203344ed3921bb7b155d6ba80568a9932210a8168533959759781c5e333fa",
}
SOURCE = "fe440aacbbb2858622d19e533d90b1d8ecbd6687d12b3312b147ddf3a04209d4"


def choose(pool, screen, codes):
    if len(codes) != len(screen["rows"]) or any(k not in [0, 1, 2, 3, 4, "?"] for k in codes):
        raise ValueError("Inconsistent references")

    def entry(i):
        return pool[screen["rows"][i]["id"]]

    def order(i):
        return co.rank(screen["rows"][i]["sha"])

    positive = [i for i, k in enumerate(codes) if k not in (0, "?")]
    seen = {entry(i)["author"] for i in positive}
    targets = positive.copy()
    for i in sorted([i for i, k in enumerate(codes) if k == 0], key=order):
        key = entry(i)["author"]
        if key not in seen:
            targets.append(i)
            seen.add(key)
        if len(targets) == len(positive) * 4:
            break
    return sorted(targets)


def records(root):
    path = root / "pyrois-lab" / co.DIR / "blind"
    for name, sha in SCREEN.items():
        if digest(path / (name + ".json")) != sha:
            raise ValueError("Changed visual screen")
    pool, _ = co.cohort(root)
    screen, codes = [data.read(path / (name + ".json")) for name in ("screen", "labels")]
    if screen["protocol"] != co.LOCK or len(pool) != screen["afterFilter"]:
        raise ValueError("Changed pool")
    for i, row in enumerate(screen["rows"]):
        if data.sha(path / f"card-{i:04d}.png") != row["rgbDigest"]:
            raise ValueError("RGB card changed")
    choices = choose(pool, screen, codes)
    if len(choices) != 216:
        raise ValueError("Wrong cohort")
    for i in choices:
        row = screen["rows"][i]
        source = pool[row["id"]]
        yield {**row, "index": i, "entry": source, "label": codes[i], "author": source["author"]}


def example(root, row):
    rgb = co.photo(root, row["entry"])
    square, where, _ = co.cos.crop(rgb, row["det"])
    if data.digest(square.tobytes()) != row["sha"]:
        raise ValueError("Changed source")
    return {**row, "rgb": rgb, "where": where}


def output(root, row):
    return root / "pyrois-lab" / co.DIR / "replay" / f"base-{row['index']:04d}.npz"


def settings():
    return {
        "protocol": co.LOCK,
        "marks": SCREEN,
        "code": digest(Path(__file__)),
        "inputs": digest(Path(co.__file__)),
        "capture": review.settings(),
        "reference": digest(Path(old.__file__)),
    }


def load(root, row):
    view = cap.load(output(root, row), row)
    if view["reviewProtocol"] != co.LOCK:
        raise ValueError("Wrong version")
    return view


def run(root, part="collect", check=lambda: None):
    if cap.low.inference.compute.MODE != "cpu" or part != "collect":
        raise ValueError("Separate CPU recorder required")
    path = root / "pyrois-lab" / co.DIR / "replay"
    path.mkdir(exist_ok=True)
    config = settings()
    frozen = path / "config.json"
    if frozen.exists() and data.read(frozen) != config:
        raise ValueError("Dependency changed")
    data.write(frozen, config)
    check()
    model = cap.low.setup.Recorder()
    cap.low.parity_guard(root, model)
    hands = cap.Hands(root / "pyrois-lab" / "handpose")
    for total, row in enumerate(records(root), 1):
        file = output(root, row)
        if not file.exists():
            ex = example(root, row)
            info = cap.generate(model, hands, ex, "screen")
            tmp = file.with_suffix(".partial.npz")
            np.savez_compressed(
                tmp, **info, payload=ex["sha"], protocolKey=cap.src.PROTOCOL, reviewProtocol=co.LOCK
            )
            tmp.replace(file)
        load(root, row)
        check()
        if total % 12 == 0:
            print("Stored", total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
