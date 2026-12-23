"""Measure highlight stability under small mask changes on training inputs only.

The weights saw these scenes. The diagnostic is sensitivity against an identical
underlying surface, never a second estimate of generalization or a new gate.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from loki import LABELS, TREE, load, rnd
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_external import estimate, row_features
from loki_fresh_samples import HEIGHT, LOCK, WIDTH, components, cv, dataset, np
from loki_samples import masks, scene_key


def perturb(pos):
    """One grid-pixel displacement or one-pixel boundary adjustment."""
    source = np.zeros((HEIGHT, WIDTH), np.uint8)
    source.ravel()[pos] = 1
    for kind, (dx, dy) in {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}.items():
        changed = np.roll(source, (dy, dx), axis=(0, 1))
        if dy:
            changed[0 if dy > 0 else -1, :] = 0
        else:
            changed[:, 0 if dx > 0 else -1] = 0
        yield kind, np.flatnonzero(changed)
    kernel = np.ones((3, 3), np.uint8)
    for name, function in [("eroded", cv.erode), ("dilated", cv.dilate)]:
        changed = function(source, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0)
        yield name, np.flatnonzero(changed)


def collect(archives, sets, base):
    data = dataset(base)
    rows, audit = load(sets, ("train",))
    require(audit == read(base / "components.json")["audit"], "Input split changed")
    by_scene = {r["key"]: r for r in rows["train"]}
    j0 = {
        (s, k, i): pos
        for pos, (s, k, i, v) in enumerate(
            zip(data["scene"], data["label"], data["patch"], data["view"], strict=True)
        )
        if v == 0
    }
    vectors = []
    observations = []
    skipped = defaultdict(int)
    with ZipFile(archives / "train.zip") as z:
        prefixes = [
            name[:-9]
            for name in sorted(z.namelist())
            if name.endswith("/meta.json") and scene_key(name[:-9]) in by_scene
        ]
        require(len(prefixes) == 822, "Different training set")
        for n, prefix in enumerate(prefixes):
            s = scene_key(prefix)
            row = by_scene[s]
            meta = json.loads(z.read(prefix + "meta.json"))
            require(row["building"] == meta["building"] and row["split"] == "train", "Unexpected scene")
            payload = z.read(prefix + f"dir_{row['sources'][0]}_mip2.jpg")
            require(sha(payload) == row["hashes"][0], "Unexpected photo")
            rgb = cv.cvtColor(
                cv.imdecode(np.frombuffer(payload, np.uint8), cv.IMREAD_REDUCED_COLOR_4), cv.COLOR_BGR2RGB
            )
            patches = components(masks(z.read(prefix + "materials_mip2.png"), meta))
            for (material, index), pos in patches.items():
                original = j0.get((s, material, index))
                if original is None:
                    continue
                x = row_features(rgb, pos, material)
                require(np.allclose(x, data["x"][original], rtol=0, atol=1e-8), "Clean vector drift")
                ix = len(vectors)
                vectors.append(x)
                for kind, changed in perturb(pos):
                    if not 120 <= len(changed) < WIDTH * HEIGHT * 0.8:
                        skipped[kind] += 1
                        continue
                    observations.append((kind, row["building"], material, ix, len(vectors)))
                    vectors.append(row_features(rgb, changed, material))
            if n % 100 == 99:
                print(
                    "Measured training inputs", n + 1, "surface variants", len(observations), flush=True
                )
    return vectors, observations, dict(skipped), len(j0)


def evaluate(archives, sets, base):
    target = base / "sensitivity.json"
    require(not target.exists(), "Fresh report path required")
    info = read(base / "final.json")
    net = read(base / "candidate.json")
    require(
        info["candidate"] == digest(base / "candidate.json") and info["protocol"] == LOCK,
        "Different weights",
    )
    vectors, records, skipped, regions = collect(archives, sets, base)
    forecasts = []
    for offset in range(0, len(vectors), 2048):
        predictions = estimate(vectors[offset : offset + 2048], net)
        forecasts.append(np.column_stack([a[:, 2, 1] for a in predictions]))
    forecasts = np.concatenate(forecasts)
    kind, building, material, old, new = map(np.asarray, zip(*records, strict=True))
    require(len(set(old)) <= regions and len(forecasts) == len(kind) + regions, "Invalid variant count")
    shift = np.abs(forecasts[new] - forecasts[old])

    def summary(ix):
        s = shift[ix]
        return {
            "observations": int(ix.sum()),
            "meanAbsoluteShift": np.round(s.mean(axis=0), 4).tolist(),
            "medianAbsoluteShift": np.round(np.median(s, axis=0), 4).tolist(),
            "p95AbsoluteShift": np.round(np.percentile(s, 95, axis=0), 4).tolist(),
            "shiftOver8Pct": np.round(100 * (s > 8).mean(axis=0), 4).tolist(),
            "shiftOver16Pct": np.round(100 * (s > 16).mean(axis=0), 4).tolist(),
            "meanExtraShift": rnd((s[:, 1] - s[:, 0]).mean()),
        }

    report = {
        "scope": "Numerical sensitivity only. Weights have seen these eight training buildings. No new targets.",
        "design": "First predefined light only. Four cardinal one-pixel translations, 3x3 erosion, 3x3 dilation. Recompute luma and all geometry and local context. Preserve material, original pixels and scene. No wrapped pixels.",
        "columns": [TREE, "1.8.0 (highlight output identical to 1.7.0 at blend 0.65)"],
        "weightSHA256": info["candidate"],
        "regions": regions,
        "belowOrAboveAreaThreshold": skipped,
        "overall": summary(np.ones(len(records), bool)),
        "byOperation": {str(k): summary(kind == k) for k in sorted(set(kind))},
        "byMaterial": {str(k): summary(material == k) for k in LABELS if (material == k).any()},
        "byBuilding": {str(k): summary(building == k) for k in sorted(set(building))},
    }
    write(target, report)
    print("Sensitivity", report["overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["archives", "sets", "base"]:
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    evaluate(a.archives, a.sets, a.base)
