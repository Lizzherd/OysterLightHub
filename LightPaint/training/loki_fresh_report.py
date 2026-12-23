"""Validate and export public numeric summaries. No source media or per-photo records."""

import argparse
from pathlib import Path

from loki import MODELS, TARGETS, TREE, np, require, rnd
from loki_fresh_controls import summarize
from loki_fresh_data import (
    CAMERAS,
    OBJECTS,
    complete,
    digest,
    image_path,
    object_list,
    packets,
    read,
    write,
)
from loki_fresh_external import ROOM_LOCK, annotations
from loki_fresh_fit import assess, predictions, replay
from loki_fresh_samples import LOCK, config, dataset
from loki_highlight import OUTLINES, check_objects, development
from loki_highlight_data import LOCK as HIGHLIGHT_LOCK
from loki_highlight_data import config as highlight_config


def validate_study(base):
    plan = config(base)
    report = read(base / "selection.json")
    ref = digest(MODELS / "loki.json")
    require(
        report["protocol"] == LOCK and report["baselineDigest"] == ref and report["baseline"] == TREE,
        "Study mismatch",
    )
    require(
        report["targets"] == TARGETS and report["inputs"] == read(base / "components.json"),
        "Changed training records",
    )
    d = dataset(base)
    old, _ = predictions(base, d, "prior")
    original = []
    for cfg in plan["models"]:
        code = cfg["version"]
        net, stats = predictions(base, d, "net-" + code)
        require(report["folds"][code] == stats, "Training provenance mismatch")
        for ratio in plan["blend"]:
            original.append({"version": code, **assess(d, old, net, ratio, plan)})
    require(original == report["results"], "Cached out-of-fold metrics changed")
    passing = [r for r in original if r["passed"]]
    require(passing, "Rejected study has no next stage")
    best = max(v["meanGainPct"] for v in passing)
    pick = min(
        (v for v in passing if v["meanGainPct"] >= best - 0.25), key=lambda v: (v["version"], v["blend"])
    )
    require(
        report["chosen"] == {k: pick[k] for k in ["version", "blend", "meanGainPct"]},
        "Selected variant inconsistent",
    )
    final = read(base / "final.json")
    net = read(base / "candidate.json")
    require(
        final["selection"] == digest(base / "selection.json")
        and final["candidate"] == digest(base / "candidate.json"),
        "Changed candidate",
    )
    require(
        net["version"] == pick["version"] and net["blend"] == pick["blend"] and net["baseline"] == ref,
        "Version drift",
    )
    require(
        final["fit"]["trainRows"] == len(d["x"])
        and final["sizePassed"]
        and final["bytes"] <= plan["externalGates"]["costLimitBytes"],
        "Invalid size or split",
    )
    test = replay(d["x"][:512], net)
    require(np.isfinite(test).all() and (np.diff(test, axis=2) >= 0).all(), "Non-monotone intervals")
    return report, final


def olat_status(base, scored):
    """Give file coverage its own field. A missing input is never a zero error."""
    counts = {key: 0 for key in OBJECTS}
    photos = masks = 0
    if (base / "catalog.json").is_file():
        for item in object_list(base):
            for camera in CAMERAS:
                for light in [None, *(i for x, y in packets() for i in x + y)]:
                    relative = image_path(item["data_name"], camera, light)
                    path = base / relative
                    if path.is_file() and complete(path, relative):
                        counts[item["id"]] += 1
                        masks += int(light is None)
                        photos += int(light is not None)
    missing = {str(k): 102 - n for k, n in counts.items() if n < 102}
    return {
        "source": "OpenIllumination OLAT",
        "registeredObjects": len(OBJECTS),
        "expectedAssets": 1326,
        "photosWithFooter": photos,
        "masksWithFooter": masks,
        "missingByObject": missing,
        "allFilesPresent": not missing,
        "scoreIncluded": scored,
        "note": "Download completeness at export. Only an included score certifies the separate checks on decoding, unique inputs and eligibility.",
    }


def export(base, dest, include_objects=False, include_middlebury=False):
    require(not dest.exists(), "New report name required")
    study, fit = validate_study(base)
    rooms = read(base / "rooms-report.json")
    require(
        rooms["annotationSHA256"] == ROOM_LOCK and rooms["totalCaptures"] == len(annotations()),
        "Different room labels",
    )
    items = {"rooms": rooms}
    if include_objects:
        items["objects"] = read(base / "objects-report.json")
    for kind, audit in items.items():
        require(
            audit["weightSHA256"] == fit["candidate"]
            and audit["protocol"] == LOCK
            and audit["candidate"] == study["chosen"],
            "Changed audit inputs",
        )
        require(
            audit["inputsSHA256"] == digest(base / (kind + "-manifest.json")), "Changed public assets"
        )
        require(audit["passed"] == all(audit["gates"].values()), "Inconsistent decision")
    independent = None
    if include_middlebury:
        highlight_config(base)
        independent = read(base / "highlight-report.json")
        require(
            independent["model"] == fit["candidate"] and independent["protocol"] == HIGHLIGHT_LOCK,
            "Highlight audit does not match",
        )
        require(
            independent["outlines"] == OUTLINES
            and independent["manifest"] == digest(base / "highlight-manifest.json"),
            "Changed stereo assets",
        )
        require(independent["development"] == development(base), "Highlight development results mismatch")
        require(
            independent["heldOut"]["passed"] == all(independent["heldOut"]["gates"].values()),
            "Inconsistent highlight decision",
        )
        independent["objects"] = check_objects(base, fit["candidate"]) if include_objects else None
        independent["eligibleForApollo"] = (
            include_objects and independent["heldOut"]["passed"] and independent["objects"]["passed"]
        )
    data = {
        "schema": "OysterLightLab/Loki/ConnectedSurface/1",
        "scope": "Private experiments. Numeric results only. No promotion without external checks and separate Apollo review.",
        "baseline": TREE,
        "selection": study,
        "refit": fit,
        "external": items,
        "objectAcquisition": olat_status(base, include_objects),
        "externalPassed": len(items) == 2 and all(i["passed"] for i in items.values()),
        "highlightProtocol": HIGHLIGHT_LOCK,
        "highlightOnly": independent,
    }
    stress = base / "sensitivity.json"
    if stress.is_file():
        sensitivity = read(stress)
        require(
            sensitivity["weightSHA256"] == fit["candidate"],
            "Sensitivity measurements came from other weights",
        )
        data["maskSensitivity"] = sensitivity
    controls = base / "controls.json"
    if controls.is_file():
        retrospective = read(controls)
        require(
            retrospective == summarize(base)
            and retrospective["protocol"] == LOCK
            and retrospective["decisionSHA256"] == fit["selection"]
            and retrospective["comparisons"][-1]["meanGainPct"] == study["chosen"]["meanGainPct"],
            "Controls do not reproduce the original comparison",
        )
        data["developmentAblation"] = retrospective
    write(dest, data)
    print(
        "Wrote numeric audit",
        dest.name,
        fit["candidate"][:12],
        rnd(study["chosen"]["meanGainPct"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--objects", action="store_true")
    p.add_argument("--middlebury", action="store_true")
    a = p.parse_args()
    export(a.base, a.dest, a.objects, a.middlebury)
