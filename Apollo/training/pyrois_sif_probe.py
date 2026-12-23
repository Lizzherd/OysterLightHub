"""Descriptive Sif sampler audit on the Pyrois 1.1 development sets only.

No predictions, holdouts, crops, identifiers or model fitting. The reference
segmentation is read solely for measuring which pixels enter the existing
photometric targets. Mask purity is not a relighting quality measure.
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
import pyrois_data as data
import pyrois_v11_data as inputs

sys.path.insert(0, str(data.HERE.parent))
from registry import model_path

sys.path.insert(0, str(data.HERE.parents[1] / "LightPaint" / "training"))
import extract
import sif_direction as side
from sif_samples import FACE_HASH, locate


def stats(values):
    v = np.asarray(values, float)
    if not v.size:
        return {"samples": 0}
    return {
        "samples": len(v),
        "mean": float(v.mean()),
        "p10": float(np.quantile(v, 0.1)),
        "median": float(np.median(v)),
        "p90": float(np.quantile(v, 0.9)),
    }


def luminance(rgb):
    return rgb.astype(float) @ [0.2126, 0.7152, 0.0722]


def measure(raw, labels, geometry, rendered):
    pieces = []
    for point, radius in geometry[6]:
        rc = side.disk(raw.shape, point, radius)
        pieces.append((raw[rc], labels[rc]))
    if len(pieces) != 14 or any(len(v) < 4 for v, _ in pieces):
        return None
    observations = {}
    facial = [float(np.mean(lbl == 1)) for _, lbl in pieces[:2]]
    observations["weakerCheekSkinShare"] = min(facial)
    observations["eitherCheekUnder80Pct"] = float(min(facial) < 0.8)
    eyes = (3, 4) if rendered else (4, 5)
    observed_eye = [np.mean(np.isin(lbl, eyes)) for _, lbl in pieces[2:4]]
    observations["averageEyeLabelShare"] = float(np.mean(observed_eye))
    observations["eitherEyeMissingEyeLabel"] = float(min(observed_eye) == 0)
    reflect = []
    warm = []
    if min(facial) >= 0.5 and all((lbl == 1).sum() >= 9 for _, lbl in pieces[:2]):
        for pixels, lbl in pieces[:2]:
            values = []
            for subset in (pixels, pixels[lbl == 1]):
                c = np.median(subset, axis=0)
                values.append(luminance(c))
            reflect.append(values)
            raw_rgb = np.median(pixels, axis=0)
            clean_rgb = np.median(pixels[lbl == 1], axis=0)
            warm.append(abs((clean_rgb[0] - clean_rgb[2]) - (raw_rgb[0] - raw_rgb[2])))
        left, right = map(np.array, reflect)
        observations["maxAbsCheekLumaShift"] = max(abs(np.diff(left)[0]), abs(np.diff(right)[0]))
        observations["absReserveShift"] = abs(np.diff(np.maximum(left, right))[0])
        observations["absGapShift"] = abs(np.diff(np.abs(left - right))[0])
        observations["maxAbsRedBlueShift"] = max(warm)
    hair = 13 if rendered else 10
    shares = []
    median = []
    for offset in [4, 9]:
        px = np.concatenate([p[0] for p in pieces[offset : offset + 5]])
        lbl = np.concatenate([p[1] for p in pieces[offset : offset + 5]])
        shares.append(float(np.mean(lbl == hair)))
        median.append(np.median(luminance(px)))
    observations["averageSideHairShare"] = float(np.mean(shares))
    observations["eitherSideUnder20PctHair"] = float(min(shares) < 0.2)
    observations["eitherSideNoHair"] = float(min(shares) == 0)
    if all(x >= 0.2 for x in shares):
        hair_luma = []
        for offset in [4, 9]:
            px = np.concatenate([p[0] for p in pieces[offset : offset + 5]])
            lbl = np.concatenate([p[1] for p in pieces[offset : offset + 5]])
            hair_luma.append(np.median(luminance(px[lbl == hair])))
        observations["maxAbsSideHairVsOriginal"] = max(
            abs(a - b) for a, b in zip(hair_luma, median, strict=True)
        )
    return observations


def probe(root, part):
    if part not in ("dev", "renderdev"):
        raise ValueError("Only the Pyrois development groups")
    rows = inputs.records(root, part)
    rendered = part == "renderdev"
    groups = defaultdict(list)
    omitted = Counter()
    with inputs.archive(root, part) as z:
        for item in rows:
            rgb, labels = inputs.decode(z, item, part)
            observed = extract.candidate(rgb)
            if not isinstance(observed, dict):
                omitted[observed] += 1
                continue
            face = locate(cv.cvtColor(rgb, cv.COLOR_RGB2BGR), extract.DETECTOR)
            geometry = side.geometry(face) if face else None
            if geometry is None:
                omitted["geometry"] += 1
                continue
            if abs(abs(side.target(rgb, geometry)) - observed["light"][0]) > 0.00051:
                raise ValueError("Cheek geometry drift")
            row = measure(rgb, labels, geometry, rendered)
            if row is None:
                omitted["patch"] += 1
                continue
            for k, v in row.items():
                groups[k].append(float(v))
    return {
        "total": len(rows),
        "eligible": len(rows) - sum(omitted.values()),
        "excluded": dict(omitted),
        "measurement": {k: stats(v) for k, v in groups.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    cv.setNumThreads(1)
    extract.DETECTOR = model_path("locator")
    if data.sha(extract.DETECTOR) != FACE_HASH:
        raise ValueError("Change in facial locator")
    inputs.check()
    report = {
        "version": "1.1.0-dev-probe.1",
        "purpose": "Retrospective input audit only. Full-resolution reference labels. No fit, no lighting utility score.",
        "protocol": inputs.LOCK,
    }
    for part in ("dev", "renderdev"):
        report[part] = probe(root, part)
        print(part, report[part]["eligible"], report[part]["excluded"], flush=True)
    data.write(root / "v11" / "pyrois_sif_probe.json", report)
