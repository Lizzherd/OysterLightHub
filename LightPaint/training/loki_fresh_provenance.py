"""Audit the registered public data sources without opening any private photo.

Integrity and exact byte-level duplicate checks only. No decoding of the test
images, no candidate predictions and no read of the older MIT dev/test sets.
Inputs come from the study allowlists, never from a recursive image search.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

from loki import load, np
from loki_fresh_data import (
    complete,
    digest,
    read,
    requests_for,
    require,
    room_list,
    write,
)
from loki_fresh_samples import dataset
from loki_highlight import captures, mobile_names
from loki_highlight_data import config as stereo_config
from loki_highlight_data import manifest
from loki_highlight_industrial import RELEASE, index, records
from loki_highlight_industrial import config as industrial_config
from loki_samples import training_keys


def inside(base, path):
    candidate = path.resolve()
    require(candidate.is_relative_to(base.resolve()), "Source escaped its private study root")
    return candidate


def stream_hash(handle):
    token = sha256()
    while data := handle.read(1024 * 1024):
        token.update(data)
    return token.hexdigest()


def pooled(base, sets):
    check = inside(sets, sets / "train.ndjson")
    rows, audit = load(sets, ("train",))
    rows = rows["train"]
    receipts = read(base / "components.json")
    require(
        audit == receipts["audit"] and audit["train"]["sha256"] == digest(check),
        "Training source mismatch",
    )
    allowed = training_keys()
    require({r["key"][:16] for r in rows} == allowed, "Unknown or missing training image")
    known = {r["key"]: r["building"] for r in rows}
    d = dataset(base)
    require(len(d["x"]) == 58237 and len(set(d["scene"])) == 806, "Component coverage changed")
    require(
        all(known.get(k) == b for k, b in zip(d["scene"], d["building"], strict=True)), "Unexpected scene"
    )
    require(np.isfinite(d["x"]).all() and np.isfinite(d["y"]).all(), "Invalid training measurements")
    return [h for r in rows for h in r["hashes"]]


def rooms(base):
    table = {p["path"]: p["sha256"] for p in read(base / "rooms-manifest.json")}
    result = []
    for row in room_list(base):
        filename = inside(base, base / row["path"])
        require(table[row["path"]] == row["sha256"] == digest(filename), "Incorrect room tar")
        views = defaultdict(list)
        with open_tar(filename, "r") as archive:
            for entry in archive:
                if entry.isfile() and entry.name.lower().endswith((".cr2", ".dng")):
                    parts = Path(entry.name).stem.split("_")
                    require(parts[0] == row["scene"] and entry.size < 100_000_000, "Invalid room source")
                    views[int(parts[1])].append(entry)
            for entry in views[min(views)]:
                with archive.extractfile(entry) as handle:
                    result.append(stream_hash(handle))
    require(len(result) == 76, "Room image count changed")
    return result


def stereo(base):
    plan = stereo_config(base)
    groups = list(captures(base, plan))
    for _, _, files in groups:
        for f in files:
            inside(base, f)
    require(len(manifest(base)) == 86, "Unexpected Middlebury archive count")
    result = []
    for year, subject, files in groups:
        if year == 2014:
            result.extend(digest(f) for f in files)
            continue
        with ZipFile(files[0]) as archive:
            if year == 2021:
                paths = list(mobile_names(archive.namelist(), subject).values())
            else:
                exp = 1 if year == 2005 else 2
                paths = [f"{subject}/Illum{k}/Exp{exp}/view1.png" for k in (1, 2, 3)]
            for p in paths:
                with archive.open(p) as handle:
                    result.append(stream_hash(handle))
    require(len(result) == 187, "Unexpected stereo image count")
    return result


def objects(base):
    hashes = []
    masks = 0
    for path, *_ in requests_for(base, "objects"):
        f = inside(base, base / path)
        if not f.is_file() or not complete(f, path):
            continue
        if f.suffix == ".png":
            masks += 1
        else:
            hashes.append(digest(f))
    return hashes, masks


def industrial(base, source):
    cfg = industrial_config(base)
    require(digest(source) == RELEASE, "Controlled release changed")
    records(base, cfg)
    hashes = []
    with ZipFile(source) as archive:
        cases, missing, extras = index(archive, cfg)
        require(not missing and not extras, "Unexpected published archive")
        for (shape, material), files in cases.items():
            if shape == cfg["pilot"]:
                continue
            packet = read(base / "industrial-samples" / (f"{shape}_{material}.json"))
            positions = []
            for k in range(1, 101):
                with archive.open(files[str(k) + ".png"]) as handle:
                    positions.append(stream_hash(handle))
            require(set(positions) == set(packet["photos"]), "Photo receipt does not match archive")
            hashes.extend(positions)
    require(len(hashes) == 9000, "Unexpected stress photo count")
    return hashes


def verify(base, sets, source, destination):
    require(not destination.exists(), "Choose a new audit filename")
    receipts = {}
    seen = set()

    def record(key, values):
        require(not seen.intersection(values), "Duplicate image between data collections")
        require(len(values) == len(set(values)), "Repeated study input")
        seen.update(values)
        stamps = "\n".join(sorted(values)).encode("ascii")
        receipts[key] = {"uniquePhotos": len(values), "sortedDigestSHA256": sha256(stamps).hexdigest()}
        print("Verified", key, len(values), flush=True)

    record("MITTrain", pooled(base, sets))
    record("SyncLight", rooms(base))
    record("Middlebury", stereo(base))
    record("DiLiGenT102", industrial(base, source))
    available, masks = objects(base)
    record("OpenIllumination", available)
    report = {
        "schema": "OysterLightLab/Loki/FreshSourceAudit/1",
        "scope": "Source digests only. No scoring, model selection or host images.",
        "training": {
            "source": "MITTrain",
            "allowedCameras": 822,
            "usedCameras": 806,
            "buildings": 8,
            "pairedConditionsPerCamera": 25,
            "inputLights": 5,
            "targetLights": 20,
            "observations": 58237,
        },
        "datasets": receipts,
        "completePhotos": len(seen),
        "byteIdenticalRepeats": 0,
        "scopeLimit": "Byte-level checks do not rule out visually similar or recompressed scenes. Data coverage is not a test result. The 10 excluded BALL pilot specimens and setup-only downloads are not counted.",
        "olatMasks": masks,
        "olatMissing": 1326 - len(available) - masks,
    }
    write(destination, report)
    print("Verified unique photos", len(seen), "unavailable assets", report["olatMissing"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("sets", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    archive = args.archive or args.base / "industrial" / "DiLiGenT102.zip"
    verify(args.base, args.sets, archive, args.destination)
