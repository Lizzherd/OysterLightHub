"""Optional local, text-only face-contact inspection with the sealed research head.

The frozen confirmation did not meet its COS recall requirement. This
command never transmits a prompt or touches Photoshop. Keep weights private.
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pyrois_occ_fit as fit
import pyrois_occ_model as model


def predict(work, card, *, experiment=None):
    if experiment != model.VERSION:
        return None
    if not isinstance(card, np.ndarray) or card.shape != (192, 192, 3) or card.dtype != np.uint8:
        return None
    seal, head = fit.sealed(work)
    record = fit.read(work / "confirmation.json")
    if record["lock"] != seal or record["enabled"]:
        raise ValueError("Changed confirmation")
    cv.setNumThreads(1)
    network = model.checked_model(work, "cpu")
    features = model.describe(network, [card], "cpu")
    return model.reminder(features, head, experiment=experiment)


def run(work, source, *, experiment=None):
    if experiment != model.VERSION:
        return None
    import torch

    torch.set_num_threads(1)
    cv.setNumThreads(1)
    import pyrois_occ_cos as co

    rgb = co.cos.photo({"file": source})
    if min(rgb.shape[:2]) < 20:
        return None
    co.inference.THREADS = 1
    _, det, square = co.detect(co.inference.Models(adapters=False), rgb)
    if det is None:
        return None
    return predict(work, co.resize(square), experiment=experiment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path, help="Private occlusion-learning-4 folder")
    parser.add_argument("source", type=Path)
    parser.add_argument("--experiment", required=True, choices=[model.VERSION])
    args = parser.parse_args()
    hint = run(args.private, args.source, experiment=args.experiment)
    print(
        json.dumps(
            hint or {"version": model.VERSION, "state": "abstained", "researchOnly": True},
            ensure_ascii=False,
        )
    )
