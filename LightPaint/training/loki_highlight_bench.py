"""Numerical parity and speed on deterministic synthetic regions only.

No actual images or test inputs are used, and no runtime model is changed.
"""

import argparse
import json
import subprocess
from base64 import b64encode
from pathlib import Path

from loki import HERE, LABELS
from loki_fresh_data import digest, read, require, write
from loki_fresh_external import estimate, row_features
from loki_fresh_samples import frame_terms, region
from loki_highlight_support import check_source
from loki_samples import cv, np


def synthetic():
    rng = np.random.default_rng(7659)
    records = []
    for k in range(20):
        h, w = rng.integers(48, 195, size=2).tolist()
        image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        if k % 2 == 0:
            y, x = np.indices((h, w))
            grid = np.rint(255 * ((x / w) * 0.55 + (y / h) * 0.45))
            image = np.rint(0.77 * grid[:, :, None] + 0.23 * image).astype(np.uint8)
        luma = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
        scene = frame_terms(image)
        sample = []
        for j, key in enumerate(LABELS):
            a, b = rng.integers([0, 0], [w // 2, h // 2]).tolist()
            c, d = rng.integers([w // 2 + 1, h // 2 + 1], [w + 1, h + 1]).tolist()
            if j % 4 == 0:
                a = 0
            if j % 4 == 1:
                b = 0
            if j % 4 == 2:
                c = w
            if j % 4 == 3:
                d = h
            mask = np.zeros((h, w), np.uint8)
            mask[b:d, a:c] = 1
            if j % 3 == 1:
                mask[b : (b + d) // 2, a : (a + c) // 2] = 0
            if j % 3 == 2:
                mask[(b + d) // 2 : d, (a + c) // 2 : c] = 0
            positions = np.flatnonzero(mask)
            geo = region(positions, w=w, h=h)
            values = np.percentile(luma.ravel()[positions], [10, 50, 90]).round(1).tolist()
            features = row_features(image, positions, key)
            require(features is not None, "Invalid synthetic exposure")
            sample.append(
                {
                    "box": geo[:4],
                    "anchor": geo[4:6],
                    "coverage": geo[6],
                    "key": key,
                    "luma": values,
                    "features": features,
                }
            )
        rgba = cv.cvtColor(image, cv.COLOR_RGB2RGBA)
        records.append(
            {
                "width": w,
                "height": h,
                "scene": scene,
                "regions": sample,
                "rgba": b64encode(rgba.tobytes()).decode("ascii"),
            }
        )
    return records


def run(base, destination):
    require(not destination.exists(), "Use a new benchmark destination")
    token = check_source(base)
    images = synthetic()
    rows = [x for frame in images for x in frame["regions"]]
    _, pred = estimate([x["features"] for x in rows], read(base / "candidate.json"))
    for row, value in zip(rows, pred[:, 2], strict=True):
        row["reference"] = value.tolist()
    bench = HERE / "loki_highlight_bench.js"
    payload = json.dumps({"cases": images, "labels": LABELS, "repetitions": 21}, allow_nan=False).encode(
        "utf8"
    )
    child = subprocess.run(
        ["node", str(bench), str(base)], input=payload, stdout=subprocess.PIPE, check=True, timeout=100
    )
    result = json.loads(child.stdout)
    require(
        result["processed"] == 380 and result["labels"] == 19 and result["outputDrift"] < 1e-5,
        "Runtime mismatch",
    )
    result.update({"network": token, "benchmark": digest(bench), "probes": digest(Path(__file__))})
    write(destination, result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    run(args.base, args.destination)
