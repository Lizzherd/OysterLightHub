"""Explicit single-image diagnosis for Pyrois' experimental overlap guard.

Run this command in a separate process. It never edits an Apollo result, loads a
Photoshop document or changes the image. A white pixel of the optional mask is
a request for inspection. Black pixels carry no occlusion or exposure claim.
"""

import argparse
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
import pyrois_guard as guard
from pyrois_guard_hands import Hands, projected_fingers

MODE = "corroborated"
DEVICES = "ade2,clothes,face,human,locator,material,objects"


def proposals(rgb, where, view, fingers, *, experiment=None):
    """Return review reasons in the preview frame, with no image identifiers."""
    if (
        experiment != guard.VERSION
        or not isinstance(rgb, np.ndarray)
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
        or min(rgb.shape[:2]) < 20
        or max(rgb.shape[:2]) > 1024
        or not isinstance(view, dict)
        or not view.get("matched")
        or str(view.get("devices")) != DEVICES
        or str(view.get("aethon")) != "aethon-1.2.0"
        or not isinstance(where, tuple)
        or len(where) != 2
    ):
        return None
    for bound, size in zip(where, rgb.shape[:2], strict=True):
        if (
            not isinstance(bound, slice)
            or bound.step not in (None, 1)
            or not isinstance(bound.start, int)
            or not isinstance(bound.stop, int)
            or not (0 <= bound.start < bound.stop <= size)
        ):
            return None
    local = guard.propose(view, experiment=experiment, mode=MODE, fingers=fingers)
    if local is None or local.shape != rgb[where].shape[:2] or not np.any(local):
        return None
    out = np.zeros(rgb.shape[:2], np.uint8)
    out[where] = local
    return out


def summarize(result):
    info = {"version": guard.VERSION, "mode": MODE, "researchOnly": True, "state": "abstained"}
    if result is not None:
        info.update(
            state="review",
            reviewPixels=int(np.count_nonzero(result)),
            reasons={
                key: int(np.count_nonzero(result == n)) for key, n in guard.REASONS.items() if n
            },
        )
    return info


def write_mask(path, result):
    """Optional private preview-size binary mask. Never overwrite an existing file."""
    if result is None:
        return False
    if path.suffix.lower() != ".png":
        raise ValueError("Use a new .png for the optional mask")
    ok, encoded = cv.imencode(".png", (result > 0).astype(np.uint8) * 255)
    if not ok:
        raise ValueError("Review mask could not be encoded")
    with path.open("xb") as out:
        out.write(encoded.tobytes())
    return True


def run(source, hands, *, experiment=None):
    if experiment != guard.VERSION:
        return None
    # Import the CPU-only replay code solely inside this explicit research run.
    os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
    os.environ["OYSTER_APOLLO_LOW_MEMORY"] = "1"
    import pyrois_guard_scan as scan

    if scan.inference.compute.MODE != "cpu":
        raise ValueError("This independent tool only supports CPU replay")
    detector = Hands(hands)
    rgb = scan.src.cos.photo({"file": source})
    if min(rgb.shape[:2]) < 20:
        return None
    recorder = scan.Recorder()
    detections = recorder.faces(rgb)
    if not detections or detections[0][2] < 48:
        return None
    det = detections[0]
    square, where, _ = scan.src.cos.crop(rgb, det)
    capture = recorder.observe(
        {"rgb": rgb, "where": where, "det": det, "sha": scan.src.data.digest(square.tobytes())}
    )
    fingers = projected_fingers(detector.infer(rgb, det), where)
    return proposals(rgb, where, capture, fingers, experiment=experiment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local opaque RGB research image")
    parser.add_argument("--experiment", required=True, choices=[guard.VERSION])
    parser.add_argument(
        "--hands",
        type=Path,
        required=True,
        help="Directory containing the two verified OpenCV Zoo ONNX exports",
    )
    parser.add_argument(
        "--mask", type=Path, help="Optional new private PNG at the overview dimensions"
    )
    args = parser.parse_args()
    if args.mask and (args.mask.suffix.lower() != ".png" or args.mask.exists()):
        parser.error("Choose a new .png path. Existing files cannot be changed.")
    result = run(args.source, args.hands, experiment=args.experiment)
    report = summarize(result)
    report["maskWritten"] = bool(args.mask and write_mask(args.mask, result))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
