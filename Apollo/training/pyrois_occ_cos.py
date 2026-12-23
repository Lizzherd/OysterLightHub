"""Blind RGB screening of reserved COS contacts. No fitting or inferential scores."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
import pyrois_prop_data as prior
import pyrois_review_data as old
from pyrois_guard_data import cos, data, digest, inference
from pyrois_prop_disjoint import nd

LOCK = "6d9e785e88834b5bca4471baf753198bb3129ec9af4ce792066a9294fe072bdd"
PLAN = Path(__file__).with_name("pyrois_occ_plan.json")
CFG = data.read(PLAN)
DIR = "occlusion-learning-4"
SIDE = 192
SEED = CFG["seed"]
VERSION = CFG["version"]


def verify():
    if digest(PLAN) != LOCK or CFG["prior"] != old.LOCK or digest(prior.P) != prior.PROTOCOL:
        raise ValueError("Unexpected study configuration")


def rank(s):
    return data.digest((SEED + "/" + s).encode())


def hashes(gray):
    g = cv.resize(gray, (9, 8), interpolation=cv.INTER_AREA)
    return tuple(
        int.from_bytes(np.packbits(c[:, 1:] > c[:, :-1]).tobytes(), "big") for c in (g, g[:, ::-1])
    )


class Index:
    def __init__(self):
        self.cells = defaultdict(set)
        self.known = set()

    @staticmethod
    def keys(code):
        # At least one of six disjoint bands survives up to five changes.
        for shift in [0, 11, 22, 33, 44, 55]:
            yield (shift, (code >> shift) & 2047)

    def check(self, sha, codes):
        if sha in self.known:
            return "same"
        if any(
            (code ^ prev).bit_count() <= 5
            for code in codes
            for k in self.keys(code)
            for prev in self.cells.get(k, ())
        ):
            return "near"
        return None

    def add(self, sha, codes):
        self.known.add(sha)
        for code in codes:
            for key in self.keys(code):
                self.cells[key].add(code)


def cohort(root):
    verify()
    rows = prior.checked(root / "clean12-base.ndjson", prior.CFG["manifest"])
    obs = prior.checked(root / "clean12-base-obs.ndjson", prior.CFG["observations"])
    checks = Index()
    seen = {k: set() for k in prior.RESERVE}

    def reserve(r):
        for key, items in seen.items():
            items.add(r[key])
        checks.add(r["bytesHash"], (int(r["hash"], 16), int(r["mirror"], 16)))

    lookup = {k + "-obs": v for k, v in zip(prior.CFG["prior"], prior.CFG["exclude"], strict=True)}
    lookup.update(prior.CFG["reserved"])
    for key, sha in lookup.items():
        for item in prior.checked(root / (key + ".ndjson"), sha):
            reserve(item)
    possible = []
    for row, item in zip(rows, obs, strict=True):
        if any(row[k] != item[k] for k in ["author", "source", "work", "id"]):
            raise ValueError("Observation mismatch")
        if row["source"] == "mys":
            reserve(item)
        elif row["source"] in ("dy", "xhs") and row["singleFrameChecked"]:
            possible.append((row, item))
    if len(possible) != 908:
        raise ValueError("Different archive")
    selected = []
    omitted = Counter()
    for row, item in sorted(possible, key=lambda kv: rank(kv[0]["id"])):
        if any(item[k] in occupied for k, occupied in seen.items()):
            omitted["reserved"] += 1
            continue
        codes = (int(item["hash"], 16), int(item["mirror"], 16))
        drop = checks.check(item["bytesHash"], codes)
        if drop:
            omitted[drop] += 1
        else:
            selected.append({**row, "sha": item["bytesHash"], "codes": codes})
            checks.add(item["bytesHash"], codes)
    return selected, dict(omitted)


def photo(root, row):
    path = (root / row["file"]).resolve()
    if not path.is_relative_to(root.resolve()) or data.sha(path) != row["sha"]:
        raise ValueError("Changed COS image")
    frame = nd.image(root, row)
    h, w = frame.shape[:2]
    if max(h, w) > 1024:
        scale = 1024 / max(h, w)
        frame = cv.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv.INTER_AREA)
    return cv.cvtColor(frame, cv.COLOR_BGR2RGB)


def detect(model, rgb):
    detections = model.faces(rgb)
    if not detections:
        return "missing", None, None
    det = detections[0]
    if det[2] < 48:
        return "small", None, None
    square = cos.crop(rgb, det)[0]
    return ("multiple" if len(detections) > 1 else "single"), list(det), square


def resize(square):
    return cv.resize(
        square,
        (SIDE, SIDE),
        interpolation=cv.INTER_AREA if len(square) >= SIDE else cv.INTER_LINEAR,
    )


def prepare(root):
    work = root / "pyrois-lab" / DIR
    folder = work / "blind"
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "screen.json"
    if source.exists():
        raise FileExistsError("Screen already saved")
    rows, omit = cohort(root)
    cv.setNumThreads(1)
    model = inference.Models(adapters=False)
    result = []
    counts = Counter()
    for n, row in enumerate(rows):
        rgb = photo(root, row)
        state, det, square = detect(model, rgb)
        counts[state] += 1
        if det is None:
            continue
        png = cv.imencode(".png", resize(square)[:, :, ::-1])[1].tobytes()
        (folder / f"card-{len(result):04d}.png").write_bytes(png)
        result.append(
            {
                "id": n,
                "det": det,
                "sha": data.digest(square.tobytes()),
                "rgbDigest": data.digest(png),
            }
        )
        if len(result) % 100 == 0:
            print(len(result), "RGB cards", flush=True)
    info = {
        "protocol": LOCK,
        "total": 908,
        "filtered": omit,
        "afterFilter": len(rows),
        "accounts": len({r["author"] for r in rows}),
        "detection": dict(counts),
        "cards": len(result),
    }
    data.write(source, {**info, "rows": result})
    print(info, digest(source), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
