"""Loki OpenIllumination registration and image integrity only.

A successful acquisition audit never stands in for the locked 1.8.0 test.
No model, annotations, corpus search, score file or test response is read.
"""

import argparse
from collections import Counter
from pathlib import Path

from loki_fresh_data import (
    CAMERAS,
    CHUNK,
    complete,
    digest,
    image_path,
    object_list,
    packets,
    require,
    sha,
    write,
)
from PIL import Image


def view_status(present):
    cases = []
    for source, target in packets():
        missing_source = len(set(source) - present)
        missing_target = len(set(target) - present)
        ready = missing_source + missing_target == 0 and None in present
        cases.append(
            {
                "missingSource": missing_source,
                "missingTarget": missing_target,
                "ready": ready,
            }
        )
    return {"mask": None in present, "case": cases}


def totals(views):
    counts = Counter()
    for row in views.values():
        object_complete = True
        for view in row.values():
            complete_view = all(c["ready"] for c in view["case"])
            counts["viewsComplete"] += int(complete_view)
            counts["missingMasks"] += int(not view["mask"])
            counts["presentMasks"] += int(view["mask"])
            for c in view["case"]:
                counts["readyPackets"] += int(c["ready"])
                counts["missingSourceFrames"] += c["missingSource"]
                counts["missingTargetFrames"] += c["missingTarget"]
                counts["packets"] += 1
            object_complete = object_complete and complete_view
        counts["objectsComplete"] += int(object_complete)
    counts["missingFrames"] = counts["missingSourceFrames"] + counts["missingTargetFrames"]
    counts["presentFrames"] = 25 * counts["packets"] - counts["missingFrames"]
    return dict(counts)


def audit(base):
    known = [None, *(light for source, target in packets() for light in source + target)]
    require(len(known) == len(set(known)) == 51, "Direction slot mismatch")
    missing = []
    signatures = set()
    scan = {}
    available_bytes = 0
    for obj in object_list(base):
        label = str(obj["id"])
        row = {}
        for camera in CAMERAS:
            present = set()
            for light in known:
                relative = image_path(obj["data_name"], camera, light)
                path = base / relative
                require(path.resolve().is_relative_to(base.resolve()), "Unexpected study path")
                if not path.is_file() or not complete(path, relative):
                    missing.append(relative)
                    continue
                require(path.stat().st_size < 2 * CHUNK, "Asset over budget")
                with Image.open(path) as image:
                    require(image.size == (3000, 4096), "Need original raw_undistorted or object mask")
                    require(image.format == ("PNG" if light is None else "JPEG"), "Wrong file type")
                    image.verify()
                stamp = digest(path)
                require(stamp not in signatures, "Unexpected duplicate")
                signatures.add(stamp)
                present.add(light)
                available_bytes += path.stat().st_size
            row[camera] = view_status(present)
        scan[label] = row
    counter = totals(scan)
    require(
        counter["missingFrames"] + counter["missingMasks"] == len(missing), "Inconsistent missing count"
    )
    require(len(missing) + len(signatures) == 1326, "Acquisition drift")
    return {
        "schema": "OysterLightLab/Loki/OLAT-Acquisition/1",
        "repository": "OpenIllumination/OpenIllumination",
        "revision": "006beced878d3fb7187ded8e20ee63d9c5020fcb",
        "registeredObjects": len(scan),
        "registeredCameras": list(CAMERAS),
        "assets": counter,
        "availableBytes": available_bytes,
        "incompleteAssets": len(missing),
        "maxRemainingBytes": len(missing) * 2 * CHUNK,
        "scope": "Header and duplicate checks. No prediction, test target statistics, tuning or deployment. Only a full separate run may assess this version.",
        "digestWithoutFilenames": sha(("\n".join(sorted(signatures))).encode("ascii")),
        "missingListSHA256": sha(("\n".join(sorted(missing))).encode("ascii")),
        "viewDetails": scan,
    }


def run(base, dest):
    require(not dest.exists(), "Choose a fresh output, leave earlier reports intact")
    report = audit(base)
    write(dest, report)
    print(report["assets"], "remaining", report["incompleteAssets"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    run(args.base, args.destination)
