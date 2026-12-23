"""Single external material stress check on the registered DiLiGenT-Pi objects.

Keep masks and images in the research directory. Never select a candidate
from these data. A separate command verifies the public totals from the
local sealed record without computing any further predictions.
"""

import argparse
from pathlib import Path

import numpy as np
from loki import HERE, gain, valid
from loki_fresh_data import digest, read, require, write
from loki_fresh_samples import cv, features, frame_terms, neighborhood, region
from loki_mask_measure import graph, local
from loki_pi_acquire import LOCK, config, objects, root, sources, verify
from loki_steady import LOCK as MODEL_LOCK
from loki_steady_profile import context, estimate

SUMMARY = HERE / "loki-pi.json"


def lut():
    z = np.arange(65536, dtype=float) / 65535
    return (
        np.rint(255 * np.where(z <= 0.0031308, 12.92 * z, 1.055 * z ** (1 / 2.4) - 0.055))
        .clip(0, 255)
        .astype(np.uint8)
    )


def patch(mask):
    require(
        mask.ndim == 2 and mask.dtype == np.uint8 and np.isin(mask, [0, 255]).all() and mask.any(),
        "Wrong mask",
    )
    x, y, w, h = cv.boundingRect(mask)
    a, b = round(w * 0.05), round(h * 0.05)
    bounds = (
        slice(max(0, y - b), min(len(mask), y + h + b)),
        slice(max(0, x - a), min(mask.shape[1], x + w + a)),
    )
    focus = mask[bounds]
    size = tuple(round(320 * k / max(focus.shape)) for k in focus.shape[::-1])
    pixels = cv.resize(focus, size, interpolation=cv.INTER_NEAREST_EXACT)
    inner = cv.erode(pixels, np.ones((3, 3), np.uint8), iterations=1)
    pos = np.flatnonzero(inner)
    require(len(pos) >= 120 and min(size) >= 48, "Insufficient object")
    return bounds, size, pos


def read_png(file):
    img = cv.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv.IMREAD_UNCHANGED)
    require(img is not None, "PNG not readable")
    return img


def rgb_png(file, mask_shape, bounds, size, lookup):
    bgr = read_png(file)
    require(bgr.shape == (*mask_shape, 3) and bgr.dtype == np.uint16, "Expected native 16-bit RGB")
    return cv.resize(lookup[bgr[bounds][:, :, ::-1]], size, interpolation=cv.INTER_AREA)


def geometry(name):
    return name[:-2] if name.endswith(("-R", "-T")) else name


def capture(camera, group, name, plan, lookup):
    from io import BytesIO

    lamps, source, target = sources(plan)
    directions = np.loadtxt(BytesIO((camera / "light_directions.txt").read_bytes()))
    intensity = np.loadtxt(BytesIO((camera / "light_intensities.txt").read_bytes()))
    require(
        directions.shape == intensity.shape == (100, 3)
        and np.isfinite(directions).all()
        and np.isfinite(intensity).all()
        and (intensity > 0).all(),
        "Missing lamp metadata",
    )
    names = (camera / "filenames.txt").read_text("ascii").splitlines()
    require(names == [f"{i:03d}.png" for i in range(1, 101)], "Different light labels")
    mask = read_png(camera / "mask.png")
    bounds, size, pos = patch(mask)
    links = graph(pos, *size)
    geo = region(pos, *size)
    sample = pos[np.linspace(0, len(pos) - 1, min(1024, len(pos)), dtype=int)]
    material = plan["materialKeys"][group]
    x, extra, answers = [], [], []
    for lamp in lamps:
        img = rgb_png(camera / f"{lamp:03d}.png", mask.shape, bounds, size, lookup)
        gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
        if lamp in source:
            terms = frame_terms(img)
            if valid(terms):
                p, values = local(img, gray, pos, links)
                light = p.tolist()
                x.append(features(terms, light, material, geo, neighborhood(img, geo, light, terms)))
                extra.append(values)
        else:
            require(lamp in target, "Source split changed")
            mid, hi = np.percentile(gray.reshape(-1)[sample], [50, 95])
            answers.append(float(hi - mid))
    require(len(answers) == 20 and len(x) == len(extra) <= 5, "Incorrect lamp counts")
    return {
        "group": group,
        "name": name,
        "shape": geometry(name),
        "x": x,
        "extra": extra,
        "answer": float(np.median(answers)),
    }


def errors(answer, values):
    require(values.ndim == 3 and values.shape[1:] == (4, 3) and len(values), "Missing predictions")
    diff = answer - values
    abs_error = np.abs(diff[:, :, 1]).mean(axis=0)
    q = np.asarray([0.25, 0.5, 0.75])
    pin = np.maximum(diff * q, diff * (q - 1)).mean(axis=(0, 2))
    coverage = ((diff[:, :, 0] >= 0) & (diff[:, :, 2] <= 0)).mean(axis=0)
    sd = values[:, :, 1].std(axis=0)
    return np.column_stack([abs_error, pin, coverage, sd])


def grouped(rows, column=None):
    if column is None:
        return [r["metrics"] for r in rows]
    keys = sorted({r[column] for r in rows})
    return [np.mean([r["metrics"] for r in rows if r[column] == key], axis=0) for key in keys]


def summary(rows, plan, paired=False):
    valid_rows = [r for r in rows if r["n"] > 0]
    result = {
        "objects": len(rows),
        "eligibleObjects": len(valid_rows),
        "eligibleInputs": sum(r["n"] for r in rows),
        "eligibleShapes": len({r["shape"] for r in valid_rows}),
        "inputsPerObject": [r["n"] for r in rows],
    }
    if not valid_rows:
        return result
    unit = "shape" if paired else None
    matrix = np.asarray(grouped(valid_rows, unit))
    avg = matrix.mean(axis=0)
    repeat = [r for r in valid_rows if r["n"] >= 2]
    result.update(
        {
            "mae": avg[:, 0].round(6).tolist(),
            "pinball": avg[:, 1].round(6).tolist(),
            "coverage": avg[:, 2].round(6).tolist(),
            "maeGainPctVs18": gain(avg[:, 0], avg[1, 0]).round(6).tolist(),
            "pinballGainPctVs18": gain(avg[:, 1], avg[1, 1]).round(6).tolist(),
            "repeatedObjects": len(repeat),
            "repeatSD": np.mean(grouped(repeat, unit), axis=0)[:, 3].round(6).tolist()
            if repeat
            else None,
        }
    )
    if paired:
        idx = np.random.default_rng(plan["seed"]).integers(
            0, len(matrix), size=(plan["draws"], len(matrix))
        )
        means = matrix[idx, :, 0].mean(axis=1)
        result["maeGainVs18CI95Pct"] = (
            np.percentile(gain(means, means[:, 1:2]), [2.5, 97.5], axis=0).T.round(6).tolist()
        )
    return result


def gates(result, plan):
    main = result["overall"]
    by_group = result["byGroup"]
    eligible = main["eligibleInputs"] > 0
    flags = {
        "objectCount": main["eligibleObjects"] >= plan["minObjects"],
        "shapeCount": main["eligibleShapes"] >= plan["minShapes"],
        "inputCount": main["eligibleInputs"] >= plan["minInputs"],
        "materialSupport": all(g["eligibleObjects"] >= plan["minEach"] for g in by_group.values()),
        "priorMAE": eligible and main["mae"][3] <= main["mae"][0],
        "priorPinball": eligible and main["pinball"][3] <= main["pinball"][0],
        "fixedMAE": eligible and main["mae"][3] <= main["mae"][1],
        "fixedPinball": eligible and main["pinball"][3] <= main["pinball"][1],
        "materialFloor": all(
            g["eligibleObjects"] > 0 and g["maeGainPctVs18"][3] >= -plan["maxGroupRegressionPct"]
            for g in by_group.values()
        ),
        "maskBenefit": eligible and main["mae"][3] < main["mae"][2],
        "pairedImprovement": eligible and main["maeGainVs18CI95Pct"][3][0] > 0,
        "preservedAndMonotone": result["checkedBoundsAndOtherTasks"],
    }
    return {"checks": flags, "passed": all(flags.values())}


def score(base):
    destination = base / "pi-result.json"
    require(not destination.exists(), "This independent check is already sealed")
    plan = config(base)
    ctx = context(base)
    require(
        plan["modelPlan"] == MODEL_LOCK and plan["fixedModelSha256"] == ctx["digest"],
        "Private study weights differ from registration",
    )
    cv.setNumThreads(1)
    verify(base)
    records = []
    observed = []
    details = []
    curve = lut()
    for group, name in objects(plan):
        row = capture(root(base) / name, group, name, plan, curve)
        observed.extend(row.pop("x"))
        extra = row.pop("extra")
        details.extend(extra)
        row["n"] = len(extra)
        records.append(row)
    require(len(records) == 20 and len(observed) == len(details), "Incomplete data")
    checked = False
    if observed:
        bands = estimate(np.asarray(observed, float), np.asarray(details, float), ctx)[:, :, 2, :]
        start = 0
        for row in records:
            n = row["n"]
            if n:
                row["metrics"] = errors(row["answer"], bands[start : start + n])
                start += n
        require(start == len(observed), "Incomplete assessments")
        checked = True
    result = {
        "protocol": LOCK,
        "versions": plan["versions"],
        "model": ctx["digest"],
        "scope": "One frozen external stress evaluation. Deliberately outside the room gate. Includes metallic coins, matte spray and translucent printed resin. No mixed badges. No claim about ordinary opaque plastic or Apollo performance.",
        "data": digest(root(base) / "receipt.json"),
        "photos": 500,
        "sourcePhotos": 100,
        "targetPhotos": 400,
        "aggregation": "Equal inputs in object. Equal finishes within geometry. Equal eligible geometries in overall values. Inputs per object follow the registered group order. Repeat SD requires at least two valid source photos.",
        "checkedBoundsAndOtherTasks": checked,
        "overall": summary(records, plan, paired=True),
        "byGroup": {k: summary([r for r in records if r["group"] == k], plan) for k in plan["groups"]},
    }
    result["screen"] = gates(result, plan)
    write(destination, result)
    print(result["overall"], result["screen"])


def audit(base):
    record = read(base / "pi-result.json")
    plan = config(base)
    require(
        record == read(SUMMARY)
        and record["protocol"] == LOCK
        and record["model"] == plan["fixedModelSha256"],
        "Report mismatch",
    )
    require(record["screen"] == gates(record, plan), "Wrong test conclusion")
    print("Sealed report matches the published summary")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["score", "audit"])
    p.add_argument("base", type=Path)
    args = p.parse_args()
    (score if args.operation == "score" else audit)(args.base)
