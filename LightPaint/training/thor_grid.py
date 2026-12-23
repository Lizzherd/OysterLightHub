"""Mask-free Thor features from the same 48 by 48 RGB grid as portrait.observe.

Accept only the uncropped reference photograph after its recorded crop and orientation.
There are deliberately no inputs for person, object or material annotations.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from extract import context
from segment import pixels
from surface_candidate import ART, EXTERNAL, MAIN, records

TERMS = [
    "meanLuma",
    "edgeDeviation",
    "coreDeviation",
    "upperDeviation",
    "lowerDeviation",
    "edgeTexture",
    "coreTexture",
    "diagonalGap",
    "wideCenterMinusEdge",
    "haloMinusBoundary",
    "verticalGradient",
    "redBlueMean",
    "redBlueCenterGap",
    "redBlueVertical",
    "warmLumaCov",
    "greenLumaCov",
    "greenMean",
    "redBlueDeviation",
    "greenDeviation",
    "chromaCenterGap",
    "brightCenterGap",
    "darkCenterGap",
    "brightUpperGap",
    "darkUpperGap",
]
GRID = 48
Y, X = np.indices((GRID, GRID))
RAD = np.maximum(abs(X - 23.5), abs(Y - 23.5))
CORE = RAD < 12
EDGE = RAD >= 16
UPPER = Y < 16
LOWER = Y >= 32
HALO = (RAD >= 12) & (RAD < 20)
BOUNDARY = RAD >= 20
DIAGONAL = (X < 24) == (Y < 24)
WIDE = (X >= 14) & (X < 34)


def grid(rgb):
    h, w = rgb.shape[:2]
    points = 2 * np.arange(GRID) + 1
    return rgb[np.ix_(h * points // 96, w * points // 96)]


def values(sample):
    """Integer grid measurements, rounded to 1e-4 identically to JavaScript."""
    r, g, b = sample.astype(np.float64).transpose(2, 0, 1)
    y = np.floor(0.2126 * r + 0.7152 * g + 0.0722 * b + 0.5)
    red = r - b
    green = 2 * g - r - b
    chroma = sample.max(2).astype(np.float64) - sample.min(2)
    texture = np.zeros((GRID, GRID))
    texture[1:] += np.minimum(np.abs(np.diff(y, axis=0)), 80)
    texture[:, 1:] += np.minimum(np.abs(np.diff(y, axis=1)), 80)

    def dev(v):
        return np.sqrt(max(0.0, (v * v).mean() - v.mean() ** 2))

    def gap(v, a=CORE, b=EDGE):
        return v[a].mean() - v[b].mean()

    def cov(v):
        return ((v * y).mean() - v.mean() * y.mean()) / max(10.0, dev(y))

    bright, dark = y >= 205, y <= 48
    response = [
        y.mean(),
        dev(y[EDGE]),
        dev(y[CORE]),
        dev(y[UPPER]),
        dev(y[LOWER]),
        texture[EDGE].mean() / 2,
        texture[CORE].mean() / 2,
        abs(gap(y, DIAGONAL, ~DIAGONAL)),
        gap(y, WIDE, ~WIDE),
        gap(y, HALO, BOUNDARY),
        gap(y, Y < 6, Y >= 42),
        red.mean(),
        gap(red),
        gap(red, UPPER, LOWER),
        cov(red),
        cov(green),
        green.mean(),
        dev(red),
        dev(green),
        gap(chroma),
        gap(bright),
        gap(dark),
        gap(bright, UPPER, LOWER),
        gap(dark, UPPER, LOWER),
    ]
    if len(response) != len(TERMS) or not np.isfinite(response).all():
        raise ValueError("Invalid Thor context")
    return (np.floor(np.array(response) * 1e4 + 0.5) / 1e4).tolist()


def measure(root, row):
    image = pixels(root, row)
    return dict(id=row["id"], scene=context(image), context=values(grid(image)))


def collect(root, name, cache, jobs=2):
    manifest = list(records(root / (name + ".ndjson")))
    old = list(records(root / (name + "-obs.ndjson")))
    out = cache / (name + "-context.ndjson")
    tmp = out.with_suffix(".part")
    existing = {}
    if out.exists():
        existing = {r["id"]: r for r in records(out)}

    def fetch(row):
        return existing.get(row["id"]) or measure(root, row)

    with ThreadPoolExecutor(max_workers=jobs) as pool, tmp.open("w", encoding="utf8") as stream:
        for i, (prior, now) in enumerate(zip(old, pool.map(fetch, manifest), strict=True), 1):
            if now["id"] != prior["id"] or now["scene"] != prior["scene"]:
                raise ValueError("Original photo / measurements mismatch")
            stream.write(json.dumps(now, allow_nan=False, separators=(",", ":")) + "\n")
            if i % 1000 == 0 or i == len(old):
                print("Thor context", name, i, "of", len(old), flush=True)
    tmp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--jobs", type=int, default=2, choices=[1, 2])
    args = parser.parse_args()
    cache = args.cache or args.root / "thor-next"
    cache.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    for name in (MAIN, ART, EXTERNAL):
        collect(args.root, name, cache, args.jobs)


if __name__ == "__main__":
    main()
