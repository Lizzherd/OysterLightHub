"""Full-label collateral checks for the fixed review guard. Research only.

Use the Pyrois 1.1 evaluation partitions. Skip Sif's 128 sampled images from
each partition. Take 12 LaPa images and six renders from each eyewear stratum
in manifest order. No replacements for absent or unsuitable faces. This split
was previously used to test the separate 1.1 model, never to develop this rule.
The primary COS gates are unchanged.
"""

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pyrois_guard as guard
from pyrois_guard_inspect import proposals

SKIP = 128
COUNTS = {"photo": 12, "render": 6, "renderGlasses": 6}


def examples(lab):
    import cv2 as cv
    import pyrois_v11_data as src

    src.check()
    seen = set()
    for part, groups in (("hold", ("photo",)), ("rendertest", ("render", "renderGlasses"))):
        count = Counter()
        source = src.records(lab, part)
        seen.update(row["image"] for row in source[:SKIP])
        with src.archive(lab, part) as archive:
            for row in source[SKIP:]:
                if all(count[g] >= COUNTS[g] for g in groups):
                    break
                rgb, labels = src.decode(archive, row, part)
                group = (
                    "photo"
                    if part == "hold"
                    else ("renderGlasses" if np.any(labels == 16) else "render")
                )
                if count[group] >= COUNTS[group]:
                    continue
                if row["image"] in seen:
                    raise ValueError("Duplicate image")
                seen.add(row["image"])
                h, w = labels.shape
                if max(w, h) > 1024:
                    scale = 1024 / max(w, h)
                    size = (round(w * scale), round(h * scale))
                    rgb = cv.resize(rgb, size, interpolation=cv.INTER_AREA)
                    labels = cv.resize(labels, size, interpolation=cv.INTER_NEAREST_EXACT)
                yield group, rgb, labels, row["image"]
                count[group] += 1
        if any(count[g] != COUNTS[g] for g in groups):
            raise ValueError("Incomplete control selection")


def impact(labels, truth, view, code):
    same = view["samePerson"]
    merged = view["merged"]
    if labels.shape != truth.shape or labels.shape != merged.shape or same.shape != labels.shape:
        raise ValueError("Unaligned labels")
    if code is None:
        code = np.zeros_like(labels)
    active = (merged >= 1) & (merged <= 7) & same
    flagged = code > 0
    if flagged.shape != active.shape or np.any(flagged & ~active):
        raise ValueError("Unexpected proposal target")
    valid = labels != 255
    face = (truth >= 1) & (truth <= 7)
    zones = {
        "facial": face,
        "skin": truth == 1,
        "brows": truth == 2,
        "eyes": truth == 3,
        "otherFace": (truth >= 4) & (truth <= 7),
        "nonFacial": ~face,
        "glasses": truth == 8,
    }
    row = Counter(
        {
            "covered": int(active.any()),
            "advice": int(flagged.any()),
            "unknown": int((flagged & ~valid).sum()),
        }
    )
    for region, zone in zones.items():
        overlap = zone & valid & active
        row[region + "Pixels"] = int(overlap.sum())
        row[region + "Held"] = int((overlap & flagged).sum())
        row[region + "AffectedFrames"] = int((overlap & flagged).any())
    return row


def evaluate(rgb, labels, group, model, hands):
    import pyrois_evaluate as metrics
    import pyrois_guard_scan as scan
    from pyrois_guard_hands import projected_fingers

    detections = model.faces(rgb)
    if not detections or detections[0][2] < 48:
        return {"noSuitableFace": 1}
    det = detections[0]
    square, where, _ = scan.src.cos.crop(rgb, det)
    view = model.observe(
        {"rgb": rgb, "det": det, "where": where, "sha": scan.src.data.digest(square.tobytes())}
    )
    if not view["matched"]:
        return {"unmatched": 1}
    fingers = projected_fingers(hands.infer(rgb, det), where)
    result = proposals(rgb, where, view, fingers, experiment=guard.VERSION)
    lookup = metrics.REAL if group == "photo" else metrics.SYN
    original = labels[where]
    return dict(impact(original, lookup[original], view, None if result is None else result[where]))


def run(root, stage, check=lambda: None):
    os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
    os.environ["OYSTER_APOLLO_LOW_MEMORY"] = "1"
    import pyrois_guard_audit as audit
    import pyrois_guard_cpu as low
    import pyrois_v11_data as src
    from pyrois_guard_data import data, digest

    lab = root / "pyrois-lab"
    dev = lab / audit.src.DEV
    work = lab / "guard-controls"
    work.mkdir(exist_ok=True)
    rule = data.read(dev / "guard-freeze.json")
    if rule["signature"] != audit.signature(root) or rule["mode"] != "corroborated":
        raise ValueError("Unmatched rule")
    sourceFiles = [Path(__file__)] + [
        Path(__file__).with_name(n)
        for n in (
            "pyrois_guard_inspect.py",
            "pyrois_evaluate.py",
            "pyrois_v11_data.py",
            "pyrois_guard_cpu.py",
        )
    ]
    lock = {
        "version": guard.VERSION,
        "protocol": src.LOCK,
        "guard": audit.src.LOCK,
        "scripts": {f.name: digest(f) for f in sourceFiles},
        "skipPerSource": SKIP,
        "groups": COUNTS,
        "selectionDigest": data.digest(
            "\n".join(g + " " + key for g, _, _, key in examples(lab)).encode()
        ),
    }
    target = work / "freeze.json"
    if stage == "freeze":
        if (target.exists() and data.read(target) != lock) or (work / "report.json").exists():
            raise ValueError("Existing control audit")
        data.write(target, lock)
        return
    if data.read(target) != lock:
        raise ValueError("Control selection changed")
    if audit.scan.inference.compute.MODE != "cpu":
        raise ValueError("CPU only")
    check()
    recorder = audit.scan.Recorder()
    low.parity_guard(root, recorder)
    check()
    hands = audit.Hands(lab / "handpose")
    rows = {g: Counter() for g in COUNTS}
    for idx, (group, rgb, labels, sha) in enumerate(examples(lab)):
        dest = work / f"control-{idx:02d}.json"
        if not dest.exists():
            result = evaluate(rgb, labels, group, recorder, hands)
            data.write(dest, {"group": group, "sha": sha, "result": result})
        cached = data.read(dest)
        if (group, sha) != (cached["group"], cached["sha"]):
            raise ValueError("Changed control order")
        rows[group].update(cached["result"])
        rows[group]["frames"] += 1
        if (idx + 1) % 4 == 0:
            print(idx + 1, "control frames", flush=True)
        check()
    data.write(
        work / "report.json",
        {
            "lock": lock,
            "results": {g: dict(r) for g, r in rows.items()},
            "note": "Proposed review among original facial assignments on the same person and all pixels of the detected face window with independent semantic labels. Non-facial labels include hair, glasses, clothing and other content. Missing detections are recorded separately. Prior Pyrois 1.1 assessment images. No new fit or release gate.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["freeze", "confirm"])
    args = parser.parse_args()
    run(args.root, args.stage)
