"""Descriptive error localization. Run after the selected guard is confirmed.

No threshold fitting, rescoring, or feedback to the selector. Results explain
which signals were present on the residual errors, not how to classify them.
Only aggregated inconclusive/positive pixel counts leave the local archive.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import pyrois_guard_audit as audit
from inference import np
from pyrois_guard_audit import guard, src


def where_still_face(view, region, review):
    merged = view["merged"]
    retained = region & (merged >= 1) & (merged <= 7) & ~review
    body = view["body"]
    gear = view["gear"]
    face = view["face"]
    protected = np.isin(merged, (2, 3)) | np.isin(face, (2, 3))
    border = cv.dilate(protected.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    body_face = body == 1
    gear_face = gear == 11
    standalone = (face >= 1) & (face <= 7)

    def count(m):
        return int(np.count_nonzero(m & retained))

    return {
        "held": int(np.count_nonzero(review & region)),
        "stillFacial": int(retained.sum()),
        "partSkin": count(merged == 1),
        "eyeOrBrowGuard": count(border),
        "originalFacial": count(standalone),
        "bodyFace": count(body_face),
        "bodyNoPrediction": count(view["bodyConfidence"] == 0),
        "bodyBackground": count((body == 0) & (view["bodyConfidence"] > 0)),
        "gearBackground": count((gear == 0) & (view["gearConfidence"] > 0)),
        "bodyAndGearBackground": count(
            (body == 0) & (gear == 0) & (view["bodyConfidence"] > 0) & (view["gearConfidence"] > 0)
        ),
        "fusedFace": count(gear_face),
        "allThreeFacial": count(body_face & gear_face & standalone),
        "bodyHandOrArm": count(np.isin(body, (12, 13))),
        "fusedArm": count(np.isin(gear, (14, 15))),
        "bodyGlasses": count(body == 11),
        "fusedGlasses": count(gear == 3),
        "bodyHair": count(body == 2),
        "fusedHair": count(gear == 2),
        "noMatchedSubject": count(~view["samePerson"]),
    }


def record(root, stage, detector):
    folder = root / "pyrois-lab" / src.DEV
    reference = src.data.read(folder / ("guard-" + stage + ".json"))
    mode = reference["selection"]
    if reference["signature"] != audit.signature(root):
        raise ValueError("Changed guard version")
    expected = reference["result"]
    rows = defaultdict(Counter)
    for ex in src.examples(root, expected["part"]):
        view = audit.fetch(ex)
        fingers = audit.projected_fingers(detector.infer(ex["rgb"], ex["det"]), ex["where"])
        code = guard.propose(view, mode=mode, experiment=guard.VERSION, fingers=fingers)
        review = (code > 0) if code is not None else np.zeros_like(view["merged"], bool)
        for k, area in audit.targets(ex["masks"]).items():
            if k in audit.CONTROLS:
                continue
            rows[k].update(where_still_face(view, area, review))
    for k, r in rows.items():
        summary = expected["summary"]
        if (
            r["stillFacial"] != summary[mode][k]["count"]
            or r["held"] + r["stillFacial"] != summary["merged"][k]["count"]
        ):
            raise ValueError("Residual counts changed")
    return {k: dict(v) for k, v in rows.items()}


def main(root):
    folder = root / "pyrois-lab" / src.DEV
    ref = src.data.read(folder / "guard-confirmation.json")
    detector = audit.Hands(root / "pyrois-lab" / "handpose")
    result = {
        "version": guard.VERSION,
        "protocol": src.LOCK,
        "mode": ref["selection"],
        "postHoc": True,
        "scriptDigest": src.digest(Path(__file__)),
        "note": "Pixel counts among the marked occluders still receiving facial labels. Columns can overlap. Body/gear agreement uses top predicted class regardless of confidence. The fused gear result depends on body logits. These are not three independent votes. No fitting or re-selection.",
    }
    for stage in ("development", "confirmation"):
        result[stage] = record(root, stage, detector)
    src.data.write(folder / "guard-residuals.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
