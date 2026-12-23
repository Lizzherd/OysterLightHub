"""Standalone inspection of the selected 'linked' research rule, CPU only.

This tool loads neither hand models nor logistic weights. It never touches
Photoshop or production state. An empty result is not a claim of visibility.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyrois_guard_inspect as single
import pyrois_prop as branch

MODE = "linked"


def preview(rgb, view, *, experiment=None):
    if experiment != branch.VERSION or not isinstance(view, dict):
        return None
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
    ):
        return None
    if max(rgb.shape[:2]) > 1024 or min(rgb.shape[:2]) < 20:
        return None
    if view.get("devices") != single.DEVICES or view.get("aethon") != "aethon-1.2.0":
        return None
    if not view.get("matched"):
        return None
    roi = view.get("window")
    if not isinstance(roi, np.ndarray) or roi.shape != (4,) or roi.dtype.kind not in ("i", "u"):
        return None
    x, y, x1, y1 = map(int, roi)
    if not (0 <= x < x1 <= rgb.shape[1] and 0 <= y < y1 <= rgb.shape[0]):
        return None
    try:
        info = branch.evidence(view, rgb)
        local = branch.propose(info, None, mode=MODE, experiment=experiment)
    except (ValueError, KeyError, AttributeError, TypeError, IndexError):
        return None
    if local is None or not local.any():
        return None
    out = np.zeros(rgb.shape[:2], bool)
    out[y:y1, x:x1] = local
    return out


def run(source, *, experiment=None):
    if experiment != branch.VERSION:
        return None
    import os

    os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
    os.environ["OYSTER_APOLLO_LOW_MEMORY"] = "1"
    import pyrois_guard_scan as scan

    if scan.inference.compute.MODE != "cpu":
        raise ValueError("Only direct CPU research mode")
    rgb = scan.src.cos.photo({"file": source})
    if min(rgb.shape[:2]) < 20:
        return None
    model = scan.Recorder()
    faces = model.faces(rgb)
    if not faces or faces[0][2] < 48:
        return None
    det = faces[0]
    square, where, _ = scan.src.cos.crop(rgb, det)
    view = model.observe(
        {"rgb": rgb, "where": where, "det": det, "sha": scan.src.data.digest(square.tobytes())}
    )
    y, x = where
    face = model.sif_face(rgb)
    view.update(
        window=np.array([x.start, y.start, x.stop, y.stop]),
        det=np.asarray(det),
        points=np.asarray(face["points"] if face else []),
    )
    return preview(rgb, view, experiment=experiment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--experiment", required=True, choices=[branch.VERSION])
    parser.add_argument(
        "--mask", type=Path, help="Optional new private PNG of proposed review pixels"
    )
    args = parser.parse_args()
    if args.mask and (args.mask.suffix.lower() != ".png" or args.mask.exists()):
        parser.error("Choose a new .png path. Existing files cannot be changed.")
    output = run(args.source, experiment=args.experiment)
    print(
        json.dumps(
            {
                "version": branch.VERSION,
                "mode": MODE,
                "researchOnly": True,
                "state": "review" if output is not None else "abstained",
                "reviewPixels": int(output.sum()) if output is not None else 0,
                "maskWritten": bool(args.mask and single.write_mask(args.mask, output)),
            }
        )
    )
