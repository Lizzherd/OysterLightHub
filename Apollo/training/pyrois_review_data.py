"""Private visual screening for the standalone face-contact alarm experiment."""

import argparse
from pathlib import Path

import cv2 as cv
import pyrois_prop_capture as cap
import pyrois_prop_data as parent
from pyrois_guard_data import cos, data, digest, inference

PLAN = Path(__file__).with_name("pyrois_review_plan.json")
LOCK = "040c90ec8495b41933301d2f03e4ddbd1f347a09769f879b8130e99cb105c95a"
CFG = data.read(PLAN)
DIR = "review-screen-3"


def candidates(root):
    if digest(PLAN) != LOCK or CFG["oldProtocol"] != parent.PROTOCOL:
        raise ValueError("Review protocol changed")
    pool, _ = parent.eligible(root)
    source = root / "pyrois-lab" / parent.DIR / "screen.json"
    if digest(source) != cap.LOCK["screen"]:
        raise ValueError("Different screening list")
    end = data.read(source)["records"][-1]["idx"] + 1
    if end != CFG["first"]:
        raise ValueError("Wrong screening boundary")
    previous = pool[:end]
    users = {r["author"] for r in previous}
    selected = [r for r in pool[end:] if r["author"] not in users]
    if len(selected) != CFG["eligible"]:
        raise ValueError("Different remaining group")
    meta = parent.checked(root / (parent.CFG["pool"] + "-obs.ndjson"), parent.CFG["observations"])
    index = {r["bytesHash"]: r["id"] for r in meta}
    prior = {index[r["sha"]] for r in previous}
    if any(index[r["sha"]] in prior for r in selected):
        raise ValueError("Image identifier overlap")
    for k in ["author", "work", "sha"]:
        if {r[k] for r in previous} & {r[k] for r in selected}:
            raise ValueError("Source overlap")
    return selected


def prepare(root):
    folder = root / "pyrois-lab" / DIR
    folder.mkdir(exist_ok=True)
    source = folder / "screen.json"
    if source.exists():
        raise ValueError("Already screened")
    rows = candidates(root)
    model = inference.Models(adapters=False)
    result = []
    missing = small = 0
    for i, r in enumerate(rows):
        rgb = parent.load(r)
        detections = model.faces(rgb)
        if not detections:
            missing += 1
            continue
        if detections[0][2] < 48:
            small += 1
            continue
        square = cos.crop(rgb, detections[0])[0]
        n = len(result)
        patch = cv.resize(
            square,
            (192, 192),
            interpolation=cv.INTER_AREA if len(square) >= 192 else cv.INTER_LINEAR,
        )
        card = cv.imencode(".png", patch[:, :, ::-1])[1].tobytes()
        (folder / f"card-{n:04d}.png").write_bytes(card)
        result.append(
            {
                "id": i,
                "sha": data.digest(square.tobytes()),
                "rgbDigest": data.digest(card),
                "det": list(detections[0]),
            }
        )
        if len(result) % 100 == 0:
            print(len(result), "RGB cards", flush=True)
    data.write(
        source,
        {
            "protocol": LOCK,
            "total": len(rows),
            "authors": len({r["author"] for r in rows}),
            "missing": missing,
            "small": small,
            "usable": len(result),
            "rows": result,
        },
    )
    print("usable", len(result), "missing", missing, "small", small)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
