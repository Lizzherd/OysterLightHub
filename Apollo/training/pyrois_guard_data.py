"""Additional author-disjoint controls for the optional Pyrois review mask.

Privacy boundary: run with the original private research cache. No URL,
per-image key, display crop or sample positions are part of released reports.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pyrois_cos as cos
from pyrois_cos import data, digest, inference

PLAN = HERE / "pyrois_guard_plan.json"
LOCK = "bacf55def2abc061ecf061de72292fbf751b2484ea614524bd488ee5139356e6"
CFG = data.read(PLAN)
DEV = "private-cos"
TEST = "private-cos-new"


def external(root, development):
    if digest(PLAN) != LOCK or inference.compute.MODE != "cpu":
        raise ValueError("Different guard protocol")
    photos = []
    keys = ("author", "work", "id")
    old = [root / "sif-next" / n / "global.ndjson" for n in cos.CFG["sources"]]
    previous = {k: set() for k in keys}
    for file in old:
        rows = list(map(json.loads, file.read_text("utf8").splitlines()))
        for k in keys:
            previous[k] |= {r[k] for r in rows}
    if len(previous["id"]) != len(development):
        raise ValueError("Wrong original groups")
    for prefix, expected in CFG["independent"].items():
        paths = [root / (prefix + suffix) for suffix in (".ndjson", "-obs.ndjson")]
        if [digest(f) for f in paths] != expected:
            raise ValueError("Unexpected external manifests")
        rows, obs = [list(map(json.loads, p.read_text("utf8").splitlines())) for p in paths]
        for k in keys:
            ids = {r[k] for r in rows}
            if ids & previous[k]:
                raise ValueError(f"External overlap in {k}")
            previous[k] |= ids
        for row, v in zip(rows, obs, strict=True):
            if (
                not row["singleFrameChecked"]
                or row["source"] != "mys"
                or any(row[k] != v[k] for k in keys)
            ):
                raise ValueError("Unexpected input type")
            file = (root / row["file"]).resolve()
            if not file.is_relative_to(root.resolve()) or data.sha(file) != v["bytesHash"]:
                raise ValueError("External image changed")
            photos.append({"source": prefix, "author": row["author"], "file": file})
    if len(photos) != 433:
        raise ValueError("Wrong external size")
    return photos


def prepare(root):
    out = root / "pyrois-lab" / TEST
    out.mkdir(exist_ok=True)
    cos.prepare(root, external(root, cos.inputs(root)), out)


EYES_SHA = "b404cfe84b0d351232eb16cab82b583f454d1b631fb013e80914bcb5f364228d"
NEW_DIGEST = {
    "faces.json": "2c815c990fe8323bbafd1588b730dbf81eaa0788bf154fc166f2c20389d1b309",
    "marks.json": "1d8853485e04efa9f89db5a4fe0ff2004ee8d11b5dc2ce6baf8dcb5883ba43c1",
}


def reviewed(root, part):
    if digest(PLAN) != LOCK or inference.compute.MODE != "cpu":
        raise ValueError("Unexpected guard run")
    development = cos.inputs(root)
    if part == "dev":
        photos = development
        directory = root / "pyrois-lab" / DEV
        faces, marks = cos.check_marks(directory)
        source = directory / "eyes.json"
        if digest(source) != EYES_SHA:
            raise ValueError("Unfrozen development eye controls")
        controls = data.read(source)
        for i, entry in marks.items():
            if set(controls[i]) - {"eyeControl"}:
                raise ValueError("Non-eye control")
            entry.update(controls[i])
    elif part == "test":
        photos = external(root, development)
        directory = root / "pyrois-lab" / TEST
        if any(digest(directory / k) != v for k, v in NEW_DIGEST.items()):
            raise ValueError("Unfrozen independent observations")
        faces = data.read(directory / "faces.json")
        marks = data.read(directory / "marks.json")
        if faces["protocol"] != cos.PROTOCOL or len(marks) != 59:
            raise ValueError("Wrong protocol")
    else:
        raise ValueError("Unknown split")
    return directory, photos, faces, marks


def examples(root, part):
    directory, photos, faces, marks = reviewed(root, part)
    for k, entry in marks.items():
        row = faces["rows"][int(k)]
        source = photos[row["sourceRow"]]
        rgb = cos.photo(source)
        square, where, inside = cos.crop(rgb, row["det"])
        if data.digest(square.tobytes()) != row["sha"]:
            raise ValueError("Crop changed")
        masks, omitted = cos.reference(entry, len(square), inside, eyes=True)
        if not masks:
            raise ValueError("No probes")
        yield {
            "cache": directory / f"signals-{int(k):04d}.npz",
            "masks": masks,
            "dropped": omitted,
            "rgb": rgb,
            "where": where,
            "sha": row["sha"],
            "det": row["det"],
            "author": source["author"],
            "source": source["source"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("stage", choices=["crops"])
    args = parser.parse_args()
    prepare(args.private)
