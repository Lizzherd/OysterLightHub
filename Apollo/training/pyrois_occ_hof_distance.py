"""Post-hoc diagnostic of existing false alarms. No candidate selection.

Only the original hand.dev.5 primary confirmation is replayed. No additional
frames, no new model, no score changes and no assertion of independence.
"""

import argparse
from pathlib import Path

import numpy as np
import pyrois_occ_hof_fit as hand
from pyrois_occ_hof_fit import core

REFERENCE = "bb790cff38caf1a5ab23857206ddacc130730b95ed40d4a96e252b66f464c5d4"


def reference(work):
    if core.digest(work / "hand-confirm.json") != REFERENCE:
        raise ValueError("Only the original confirmation is allowed")
    src = core.read(work / "hand-confirm.json")
    if (
        src["code"] != hand.signature()
        or core.digest(work / "pilot.json") != src["features"]["input"]
    ):
        raise ValueError("Changed data or candidate")
    return src


def close(mask, det):
    import cv2 as cv

    x0, y0, w, h, _ = det
    if mask.shape != (1080, 1920) or mask.dtype != np.uint8 or min(w, h) <= 0:
        raise ValueError("Expected native hand mask and valid detection")
    y, x = np.where(cv.resize(mask, (1024, 576), interpolation=cv.INTER_NEAREST_EXACT) > 0)
    if not len(x):
        raise ValueError("Missing mask foreground")
    d = np.hypot((x + 0.5 - x0) / (0.39 * w), (y + 0.5 - y0 - 0.04 * h) / (0.42 * h))
    return bool(d.min() <= 1.25)


def prepare(work):
    import cv2 as cv
    import pyrois_occ_hof_data as h

    out = work / "distance-geometry.json"
    if out.exists():
        raise ValueError("Already calculated")
    expected = reference(work)
    declared = core.read(work / "pilot.json")
    cv.setNumThreads(1)
    h.co.inference.THREADS = 1
    net = h.co.inference.Models(adapters=False)
    z, _, entries = h.paired(work)
    all_frames = sorted(entries)
    flags = {}
    for r in declared["rows"]:
        if r["part"] != "test" or r["label"]:
            continue
        members = entries[all_frames[r["index"]]]
        fb = z.read(members[".jpg"])
        mb = z.read(members[".png"])
        if h.data.digest(fb) != r["sha"] or h.data.digest(mb) != r["mask"]:
            raise ValueError("Frame or annotation changed")
        rgb = cv.cvtColor(
            cv.resize(h.data.image(fb, cv.IMREAD_COLOR), (1024, 576), interpolation=cv.INTER_AREA),
            cv.COLOR_BGR2RGB,
        )
        state, det, _ = h.co.detect(net, rgb)
        if state != "single":
            raise ValueError("Face count mismatch")
        mask = h.data.image(mb, cv.IMREAD_UNCHANGED)
        if mask.ndim == 3:
            mask = mask[:, :, :3].max(-1)
        label, pct = h.part(mask, det)
        if label != 0 or abs(pct - r["fraction"]) > 1e-10:
            raise ValueError("Different region")
        flags[r["sha"]] = close(mask, det)
    z.close()
    if len(flags) != expected["handAlert"]["negative"]["frames"]:
        raise ValueError("Incomplete replay")
    core.write(out, {"program": core.digest(Path(__file__)), "flags": flags})
    print("Geometry matched", len(flags), flush=True)


def group_summary(votes, people, near):
    result = {}
    for category, mask in (("insideExpanded", near), ("outsideExpanded", ~near)):
        item = hand.rates(votes[mask], people[mask])
        if item["people"] < 3:
            raise ValueError("Insufficient participant support")
        result[category] = item
    return result


def replay(work):
    out = work / "distance-replay.json"
    if out.exists():
        raise ValueError("Already replayed")
    source = reference(work)
    proof = core.read(work / "distance-geometry.json")
    lock, head = hand.locked(work)
    if proof["program"] != core.digest(Path(__file__)) or lock != source["lock"]:
        raise ValueError("Unexpected experiment")
    rows, x, _ = hand.features(work, "confirm", core.Backend(False))
    pred = hand.logits(x, head) >= head["cutoff"]
    y = np.array([r["label"] for r in rows])
    people = np.array([r["person"] for r in rows])
    if hand.describe(pred, y, people) != source["handAlert"]:
        raise ValueError("Aggregate disagreement")
    near = np.array([proof["flags"][r["sha"]] for r in rows if not r["label"]], bool)
    stats = group_summary(pred[y == 0], people[y == 0], near)
    core.write(
        out,
        {
            "version": hand.VERSION,
            "enabled": False,
            "postHoc": True,
            "device": "cpu",
            "program": proof["program"],
            "primary": REFERENCE,
            "input": core.digest(work / "distance-geometry.json"),
            "groups": stats,
            "scope": "Controls of the original confirmation only. Inner ellipse radii expanded by 25 percent. Alert counts and participant means may point in opposite directions. No new sample or estimate of causation.",
        },
    )
    print("Control geometry", stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("phase", choices=("prepare", "replay"))
    args = cli.parse_args()
    folder = args.root / "pyrois-lab" / core.DIR / "vlm"
    if args.phase == "prepare":
        prepare(folder)
    else:
        replay(folder)
