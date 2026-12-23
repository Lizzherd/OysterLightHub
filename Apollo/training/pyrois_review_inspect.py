"""Research-only dry run of the frozen text alert for one local RGB photo.

An explicit experiment name, a matching aggregate decision and both verified
OpenCV Zoo exports are required. This command never calls Astra or Photoshop,
updates Apollo, exports a spatial label or saves an image.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pyrois_review_alert as alert

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def selected():
    development = HERE / "pyrois_review_development.json"
    confirmation = HERE / "pyrois_review_confirmation.json"
    report = json.loads(development.read_text("utf8"))
    check = json.loads(confirmation.read_text("utf8"))
    mode = report["chosen"]
    if (
        report["enabled"]
        or check["enabled"]
        or mode not in alert.MODES
        or report["version"] != alert.VERSION
        or check["version"] != alert.VERSION
        or check["seal"] != {"choice": mode, "report": digest(development)}
        or report["input"]["sourceCode"]["pyrois_review_alert.py"] != digest(Path(alert.__file__))
    ):
        raise ValueError("Inconsistent review report")
    return mode


def run(source, hands, *, experiment=None):
    if experiment != alert.VERSION:
        return None
    mode = selected()
    os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
    os.environ["OYSTER_APOLLO_LOW_MEMORY"] = "1"
    import pyrois_prop_capture as capture

    if capture.low.inference.compute.MODE != "cpu":
        raise ValueError("Expected CPU research environment")
    rgb = capture.cos.photo({"file": source})
    if min(rgb.shape[:2]) < 20:
        return None
    model = capture.low.setup.Recorder()
    detector = capture.Hands(hands)
    tracks = model.faces(rgb)
    if not tracks or tracks[0][2] < 48:
        return None
    det = tracks[0]
    square, where, _ = capture.cos.crop(rgb, det)
    ex = {"rgb": rgb, "where": where, "det": det, "sha": capture.data.digest(square.tobytes())}
    view = capture.generate(model, detector, ex, "screen")
    return alert.reminder(rgb, view, experiment=experiment, mode=mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--hands", type=Path, required=True)
    parser.add_argument("--experiment", required=True, choices=[alert.VERSION])
    args = parser.parse_args()
    result = run(args.source, args.hands, experiment=args.experiment)
    print(
        json.dumps(
            result or {"version": alert.VERSION, "state": "abstained", "researchOnly": True},
            ensure_ascii=False,
        )
    )
