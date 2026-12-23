"""Local, resumable CPU capture on pre-marked inputs. Does not fit or score."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import pyrois_guard_cpu as low
import pyrois_prop_data as src
import pyrois_v11_data as paired
from pyrois_guard_data import cos, data, digest
from pyrois_guard_hands import Hands, projected_fingers

LOCK = {
    "screen": "78d45788922a46d9c0156417f60af095913af0b13d533efb979b1bdc7df8e681",
    "marks": "8ca68a4f47f68a9a15c96629f9937610fb1945d6fd1598b17af4803d322c3848",
}
KEYS = {
    "held": "heldObject",
    "worn": "headpiece",
    "cheek": "cheekControl",
    "eye": "eyeControl",
    "hand": "hand",
    "lip": "other",
}
REV = {v: k for k, v in KEYS.items()}


def screened(root):
    work = root / "pyrois-lab" / src.DIR
    for name, sha in LOCK.items():
        if digest(work / (name + ".json")) != sha:
            raise ValueError("Pre-drawn controls changed")
    items = data.read(work / "marks.json")
    screen = data.read(work / "screen.json")
    pool, stats = src.eligible(root)
    if stats != screen["stats"] or screen["protocol"] != src.PROTOCOL:
        raise ValueError("Different source manifests")
    for index, key in enumerate(items):
        card = screen["records"][int(key)]
        if card["card"] != int(key):
            raise ValueError("Mismatched card")
        source = pool[card["idx"]]
        rgb = src.load(source)
        square, where, inside = cos.crop(rgb, card["det"])
        if data.digest(square.tobytes()) != card["sha"]:
            raise ValueError("Different labelled image")
        disks = {KEYS[k]: v for k, v in items[key].items()}
        masks, omitted = cos.reference(disks, len(square), inside, eyes=True)
        yield {
            "index": index,
            "sha": card["sha"],
            "det": card["det"],
            "where": where,
            "rgb": rgb,
            "author": source["author"],
            "masks": {REV[k]: m for k, m in masks.items()},
            "omitted": omitted,
        }


def controls(root, group):
    lab = root / "pyrois-lab"
    if group == "development":
        slices = [("hold", 128, 12), ("rendertest", 128, 12)]
    elif group == "control":
        slices = [("hold", 160, 24), ("rendertest", 160, 12)]
    else:
        raise ValueError("Unknown control partition")
    idx = 0
    for part, first, count in slices:
        render = part == "rendertest"
        if group == "development" and render:
            # All 24 frozen dev.1 controls, including the eyewear strata.
            import pyrois_guard_controls as prior

            for category, rgb, labels, sha in prior.examples(lab):
                if category != "photo":
                    yield {"index": idx, "sha": sha, "rgb": rgb, "labels": labels, "render": True}
                    idx += 1
            continue
        records = paired.records(lab, part)
        if group == "control" and render:
            import pyrois_guard_controls as prior

            previous = {sha for _, _, _, sha in prior.examples(lab)}
            if any(row["image"] in previous for row in records[first : first + count]):
                raise ValueError("Earlier control reused in evaluation")
        with paired.archive(lab, part) as file:
            for row in records[first : first + count]:
                rgb, labels = paired.decode(file, row, part)
                h, w = labels.shape
                if max(w, h) > 1024:
                    s = 1024 / max(w, h)
                    shape = round(w * s), round(h * s)
                    rgb = cv.resize(rgb, shape, interpolation=cv.INTER_AREA)
                    labels = cv.resize(labels, shape, interpolation=cv.INTER_NEAREST_EXACT)
                yield {
                    "index": idx,
                    "sha": row["image"],
                    "rgb": rgb,
                    "labels": labels,
                    "render": render,
                }
                idx += 1


def subjects(root, part):
    if part == "screen":
        yield from screened(root)
    else:
        yield from controls(root, part)


def dest(root, part, ex):
    return root / "pyrois-lab" / src.DIR / f"{part}-{ex['index']:03d}.npz"


def generate(model, hands, ex, part):
    rgb = ex["rgb"]
    if part == "screen":
        det = ex["det"]
        where = ex["where"]
    else:
        detections = model.faces(rgb)
        if not detections or detections[0][2] < 48:
            return {"state": "absent"}
        det = detections[0]
        _, where, _ = cos.crop(rgb, det)
    view = model.observe({"det": det, "where": where, "rgb": rgb, "sha": ex["sha"]})
    if not view["matched"]:
        return {"state": "unmatched"}
    if str(view["aethon"]) != "aethon-1.2.0":
        raise ValueError("Unexpected garment model")
    if str(view["devices"]) != "ade2,clothes,face,human,locator,material,objects":
        raise ValueError("Expected all models")
    face = model.sif_face(rgb)
    points = face["points"] if face else []
    y, x = where
    info = {
        "state": "ok",
        "window": np.array([x.start, y.start, x.stop, y.stop], np.int32),
        "det": np.asarray(det),
        "points": np.asarray(points),
        "fingers": projected_fingers(hands.infer(rgb, det), where),
    }
    return {**view, **info}


def load(path, ex):
    with np.load(path, allow_pickle=False) as stored:
        if stored["payload"] != ex["sha"] or stored["protocolKey"] != src.PROTOCOL:
            raise ValueError("Wrong captured label data")
        return dict(stored)


def run(root, part, check=lambda: None):
    if low.inference.compute.MODE != "cpu":
        raise ValueError("CPU only")
    check()
    work = root / "pyrois-lab" / src.DIR
    config = {
        "source": src.PROTOCOL,
        "marks": LOCK,
        "capture": digest(Path(__file__)),
        "screen": digest(Path(src.__file__)),
        "app": low.setup.configuration(),
        "collector": digest(Path(low.setup.__file__)),
    }
    freeze = work / "capture.json"
    if freeze.exists() and data.read(freeze) != config:
        raise ValueError("Changed application code")
    data.write(freeze, config)
    model = low.setup.Recorder()
    low.parity_guard(root, model)
    hands = Hands(root / "pyrois-lab" / "handpose")
    check()
    total = 0
    for ex in subjects(root, part):
        path = dest(root, part, ex)
        if not path.exists():
            info = generate(model, hands, ex, part)
            temp = path.with_suffix(".partial.npz")
            np.savez_compressed(temp, **info, protocolKey=src.PROTOCOL, payload=ex["sha"])
            temp.replace(path)
        load(path, ex)
        total += 1
        check()
        if total % 4 == 0:
            print(part, total, "frames", flush=True)
    if total != {"development": 24, "screen": 64, "control": 36}[part]:
        raise ValueError("Wrong source count")
    print(part, total, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", choices=["development", "screen", "control"])
    args = parser.parse_args()
    run(args.root, args.part)
