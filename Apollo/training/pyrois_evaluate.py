"""Evaluate one locked Pyrois candidate after validation-only selection."""

import time
from collections import Counter

import cv2 as cv
import numpy as np
import pyrois as py
import pyrois_data as data

# Eval IDs: other 0, skin 1, brow 2, eye 3, nose 4, mouth 5, upper 6, lower 7, glasses 8.
MODEL = np.array([0, 1, 2, 2, 3, 3, 8, 0, 0, 0, 4, 5, 6, 7, 0, 0, 0, 0, 0], np.uint8)
REAL = np.array([0, 1, 2, 2, 3, 3, 4, 6, 5, 7, 0], np.uint8)
SYN = np.zeros(256, np.uint8)
SYN[:19] = [0, 1, 4, 3, 3, 2, 2, 0, 0, 5, 6, 7, 0, 0, 0, 0, 8, 0, 0]
NAMES = ("other", "skin", "brow", "eye", "nose", "mouth", "upperLip", "lowerLip", "glasses")
PARTS = np.arange(2, 8)
GATES = data.read(data.HERE / "pyrois_plan.json")["gates"]
BASELINE = "base"
EDGE_KERNEL = np.ones((3, 3), np.uint8)


def replay(z, span):
    """Equivalent to inference.paste_scores; compute argmax only once per image.

    OpenCV's reduction uses the first winning index. Keep the same interpolation,
    max subtraction, float32 exponential, class order and summation as production.
    """
    where = cv.reduceArgMax(z.reshape(19, -1), 0).ravel()
    present = np.flatnonzero(np.bincount(where, minlength=19))
    best = np.full((span, span), -np.inf, np.float32)
    labels = np.zeros((span, span), np.uint8)
    for k in present:
        value = cv.resize(z[k], (span, span))
        labels[value > best] = k
        np.maximum(best, value, out=best)
    z -= z.max(0)
    np.exp(z, out=z)
    confidence = 1 / z.sum(0)
    return labels, cv.resize(confidence, (span, span))


def project(z, item, where, inside, span, verify=False):
    import inference

    # Replay the native resolution. No body masks or heuristic side flips.
    if verify:
        native, probability = inference.paste_scores(z.copy(), span, span)
    labels, conf = replay(z, span)
    if verify and (not np.array_equal(labels, native) or not np.array_equal(conf, probability)):
        raise ValueError("Optimized replay drifted from native scores")
    seg = MODEL[labels[inside]]
    fx, fy, fw, fh, _ = item["det"]
    x0, y0 = where[1].start, where[0].start
    yy, xx = np.ogrid[: seg.shape[0], : seg.shape[1]]
    prior = ((xx + x0 - fx) / fw) ** 2 + ((yy + y0 - fy) / fh) ** 2
    seg[(conf[inside] <= 0.38) | (prior >= 0.64)] = 0
    return seg


def edge(mask):
    return mask - cv.erode(mask, EDGE_KERNEL)


def score(truth, prediction, valid, facewear, radius):
    t = truth.copy()
    p = prediction.copy()
    t[~valid] = 0
    p[~valid] = 0
    joint = np.bincount((t.ravel() * 9 + p.ravel()), minlength=81).reshape(9, 9)
    joint[0, 0] -= (~valid).sum()
    rows = []
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for k in PARTS:
        a = edge((t == k).astype(np.uint8))
        b = edge((p == k).astype(np.uint8))
        recall = cv.countNonZero(a & cv.dilate(b, kernel))
        precision = cv.countNonZero(b & cv.dilate(a, kernel))
        rows.extend([recall, cv.countNonZero(a), precision, cv.countNonZero(b)])
    spill = np.count_nonzero((p > 0) & (p < 8) & facewear)
    return np.concatenate([joint.ravel(), np.array(rows), [spill, np.count_nonzero(facewear)]])


def aggregate(records):
    joined = records[:81].reshape(9, 9)
    diagonal = np.diagonal(joined)
    iou = diagonal / np.maximum(joined.sum(0) + joined.sum(1) - diagonal, 1)
    boundary = records[81:105].reshape(6, 4)
    recall = boundary[:, 0] / np.maximum(boundary[:, 1], 1)
    precision = boundary[:, 2] / np.maximum(boundary[:, 3], 1)
    f1 = 2 * recall * precision / np.maximum(recall + precision, 1e-10)
    return {
        "meanIoU": float(iou[PARTS].mean()),
        "meanBoundaryF1": float(f1.mean()),
        "skinIoU": float(iou[1]),
        "glassesIoU": float(iou[8]),
        "facewearSpill": float(records[-2] / records[-1]) if records[-1] else None,
        "parts": {
            NAMES[k]: {
                "iou": float(iou[k]),
                "boundaryF1": float(f1[j]),
                "pixels": int(joined[k].sum()),
            }
            for j, k in enumerate(PARTS)
        },
    }


def interval(raw, adapted, keys):
    # A LaPa source key may have multiple face crops in test. Bootstrap whole photos.
    counts = np.unique(keys, return_inverse=True)[1]
    n = counts.max() + 1

    def stats(values):
        hist = values[:, :81].reshape(-1, 9, 9)
        correct = np.diagonal(hist, axis1=1, axis2=2)
        total = hist.sum(1) + hist.sum(2) - correct
        joined = np.zeros((n, 12), np.float64)
        np.add.at(joined, counts, np.hstack([correct[:, PARTS], total[:, PARTS]]))
        return joined

    both = np.hstack([stats(raw), stats(adapted)])
    rng = np.random.default_rng(data.SEED)
    differences = []
    for _ in range(20):
        draws = rng.integers(n, size=(100, n))
        hits = np.zeros((100, n))
        np.add.at(hits, (np.arange(100)[:, None], draws), 1)
        num0, den0, num1, den1 = np.split(hits @ both, 4, axis=1)
        differences.extend((num1 / np.maximum(den1, 1) - num0 / np.maximum(den0, 1)).mean(1))
    return np.quantile(differences, [0.025, 0.975]).tolist()


def compare(base, model):
    result = {
        key: model[key] - base[key] if None not in (model[key], base[key]) else None
        for key in ["meanIoU", "meanBoundaryF1", "skinIoU", "glassesIoU", "facewearSpill"]
    }
    result["parts"] = {
        key: model["parts"][key]["iou"] - v["iou"] for key, v in base["parts"].items()
    }
    return result


def real_gate(d, count, *, test):
    return bool(
        count >= GATES["minimumTestFaces" if test else "minimumValidationFaces"]
        and d["meanIoU"] >= GATES["minimumGain"]
        and d["meanBoundaryF1"] >= GATES["minimumBoundaryGain"]
        and min(d["parts"].values()) >= -GATES["maximumSinglePartDrop"]
        and d["skinIoU"] >= -GATES["maximumSkinDrop"]
    )


def compare_frame(
    item, native, square, where, inside, span, truth, valid, facewear, predictions, check
):
    if not np.isfinite(native).all():
        raise ValueError("Nonfinite base scores")
    radius = max(1, round(max(item["det"][2:4]) * 0.01))
    pos, z, x = py.sparse(native, square)
    base = project(native.copy(), item, where, inside, span, check)
    values = {BASELINE: score(truth, base, valid, facewear, radius)}
    changes = {}
    for name, predict in predictions.items():
        refined = py.apply(native, pos, z, predict(x))
        seg = project(refined, item, where, inside, span, check)
        values[name] = score(truth, seg, valid, facewear, radius)
        changes[name] = int(((seg != base) & valid).sum())
    return values, changes


def evaluate(root, part, states, *, supplement=None, engine=None):
    import json
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    import inference

    if engine is None:
        import pyrois_train as run
    else:
        run = engine

    begin = time.monotonic()
    if supplement is None:
        syn = part == "synthetic"
        rows = run.located(root, part)
        repository, dest = data, root
    else:
        syn = supplement.is_rendered(part)
        rows = supplement.records(root, part)
        repository, dest = supplement, root / "v11"
    provider = run.network()
    predictions = {
        name: py.compile_model(state, experimental=True) for name, state in states.items()
    }
    if not all(predictions.values()):
        raise ValueError("Invalid candidate")
    scores = {name: [] for name in [BASELINE, *states]}
    changed = Counter()
    total = 0
    counts = Counter()
    keys = []
    parity = 0
    pending = deque()
    start = 0
    checkpoint = dest / (part + "-resume.json")
    backend = inference.compute.name(provider)
    protocol = data.digest(json.dumps([part, backend, states, rows], sort_keys=True).encode())
    if checkpoint.is_file():
        saved = data.read(checkpoint)
        if saved["protocol"] != protocol:
            raise ValueError("Checkpoint uses different inputs")
        start = saved["next"]
        keys, total, parity = saved["keys"], saved["total"], saved["parity"]
        changed.update(saved["changed"])
        counts.update(saved["counts"])
        for name, destination in scores.items():
            rows_saved = saved["scores"][name]
            if len(rows_saved) != len(keys) or start != len(keys) + counts["noDetection"]:
                raise ValueError("Incomplete score checkpoint")
            destination.extend(np.asarray(row, np.int64) for row in rows_saved)
        begin -= saved["elapsed"]

    def drain():
        values, changes = pending.popleft().result()
        for name, v in values.items():
            scores[name].append(v)
        changed.update(changes)

    with repository.archive(root, part) as f, ThreadPoolExecutor(max_workers=2) as workers:
        for i, item in enumerate(rows[start:], start):
            rgb, label = repository.decode(f, item, part)
            if syn:
                counts["allGlassesFrames"] += int((label == 16).any())
                counts["allFacewearFrames"] += int((label == 18).any())
            if item["det"] is None:
                counts["noDetection"] += 1
                continue
            crop, where, inside = run.patch(rgb, item["det"])
            square = cv.resize(crop, (512, 512), interpolation=cv.INTER_LINEAR)
            native = run.raw(provider, square)
            if engine is None:
                native = native.cpu().numpy()
            truth = (SYN if syn else REAL)[label[where]]
            valid = label[where] != 255
            facewear = label[where] == 18
            check = len(keys) % 100 == 0
            parity += int(check) * (len(states) + 1)
            pending.append(
                workers.submit(
                    compare_frame,
                    item,
                    native,
                    square,
                    where,
                    inside,
                    len(crop),
                    truth,
                    valid,
                    facewear,
                    predictions,
                    check,
                )
            )
            if len(pending) >= 4:
                drain()
            keys.append(item["key"] if syn else data.source_key(item["key"]))
            total += int(valid.sum())
            if syn:
                counts["glassesFrames"] += int((truth == 8).any())
                counts["facewearFrames"] += int(facewear.any())
                counts["glassesPixels"] += int((truth == 8).sum())
                counts["facewearPixels"] += int(facewear.sum())
            if i % 20 == 0:
                try:
                    run.enforce()
                except RuntimeError:
                    # Retain measured samples when the foreground desktop reclaims memory.
                    while pending:
                        drain()
                    data.write(
                        checkpoint,
                        {
                            "protocol": protocol,
                            "next": i + 1,
                            "keys": keys,
                            "total": total,
                            "parity": parity,
                            "counts": counts,
                            "changed": changed,
                            "scores": {k: [r.tolist() for r in v] for k, v in scores.items()},
                            "elapsed": time.monotonic() - begin,
                        },
                    )
                    raise
            if i % 200 == 0:
                print(
                    "Scored", part, i + 1, len(rows), round(time.monotonic() - begin, 1), flush=True
                )
        while pending:
            drain()
    counts["fastNativeParityChecks"] = parity
    values = {k: np.stack(v) for k, v in scores.items()}
    np.savez(dest / (part + "-scores.npz"), **values, group=np.asarray(keys))
    if checkpoint.is_file():
        checkpoint.unlink()
    summary = {name: aggregate(v.sum(0)) for name, v in values.items()}
    deltas = {name: compare(summary[BASELINE], summary[name]) for name in predictions}
    for name, delta in deltas.items():
        if not syn:
            delta["pairedIoUGain95"] = interval(values[BASELINE], values[name], keys)
            delta["passesPoints"] = real_gate(delta, len(keys), test=part == "test")
    if not syn:
        for table in [summary, deltas]:
            for value in table.values():
                del value["facewearSpill"], value["glassesIoU"]
    return {
        "split": part,
        "images": len(rows),
        "detected": len(keys),
        "photoGroups": len(set(keys)),
        "validPixels": total,
        "counts": dict(counts),
        "changedPixels": dict(changed),
        "scores": summary,
        "delta": deltas,
        "device": run.stamp(),
        "provider": inference.compute.name(provider),
        "seconds": round(time.monotonic() - begin, 2),
    }


def validation(root):
    import pyrois_train as run

    fit = data.read(root / "fit.json")
    samples = data.read(root / "samples.json")
    if fit["protocol"] != run.LOCK or fit["features"] != data.sha(root / "samples.json"):
        raise ValueError("Mismatched fit or inputs")
    states = {}
    for entry in fit["candidates"]:
        file = root / "candidates" / (entry["name"] + ".json")
        if data.sha(file) != entry["sha256"]:
            raise ValueError("Candidate changed")
        states[entry["name"]] = data.read(file)
    result = evaluate(root, "val", states)
    passing = [key for key, d in result["delta"].items() if d["passesPoints"]]
    best = max(passing or list(states), key=lambda key: result["scores"][key]["meanIoU"])
    data.write(root / "frozen.json", states[best])
    report = {
        "version": data.VERSION,
        "protocol": run.LOCK,
        "training": {k: v for k, v in samples.items() if k != "files"},
        "fit": fit,
        "validation": result,
        "choice": best,
        "validationPass": bool(passing),
        "frozenSha256": data.sha(root / "frozen.json"),
    }
    data.write(root / "selection.json", report)
    print("Locked", best, report["validationPass"], result["delta"][best], flush=True)


def confirm(root):
    import pyrois_train as run

    report = data.read(root / "selection.json")
    chosen = report["choice"]
    if (
        report["protocol"] != run.LOCK
        or data.sha(root / "frozen.json") != report["frozenSha256"]
        or not any(
            r["name"] == chosen and r["sha256"] == report["frozenSha256"]
            for r in report["fit"]["candidates"]
        )
    ):
        raise ValueError("Model not frozen")
    state = data.read(root / "frozen.json")
    for part in ["test", "synthetic"]:
        dest = root / (part + "-confirmation.json")
        if dest.exists():
            result = data.read(dest)
            if result.get("confirmedSha256") != report["frozenSha256"]:
                raise ValueError("Other checkpoint was already tested")
        else:
            result = evaluate(root, part, {chosen: state})
            result["confirmedSha256"] = report["frozenSha256"]
            data.write(dest, result)
        report[part] = result
        print("Scored", part, result["counts"], result["delta"][chosen], flush=True)
    publish_summary(root, report, state)


def publish_summary(root, report, state):
    """Summarize locked measurements. Missing reference pixels are unscored."""
    chosen = report["choice"]
    test = report["test"]["delta"][chosen]
    syn = report["synthetic"]["delta"][chosen]
    n = report["synthetic"]["counts"]
    if not n["facewearPixels"]:
        for entry in report["synthetic"]["scores"].values():
            entry["facewearSpill"] = None
        syn["facewearSpill"] = None
    checks = {
        "validation": report["validationPass"],
        "test": test["passesPoints"],
        "testPairedLowerBound": test["pairedIoUGain95"][0] > GATES["minimumBootstrapLow"],
        "glassesSupport": n["glassesFrames"] >= GATES["minimumSyntheticGlasses"],
        "facewearSupport": n["facewearFrames"] >= GATES["minimumSyntheticFacewear"],
        "glasses": syn["glassesIoU"] >= -GATES["maximumGlassesDrop"],
        "facewear": syn["facewearSpill"] <= GATES["maximumSpillIncrease"]
        if syn["facewearSpill"] is not None
        else None,
    }
    report["gates"] = checks
    report["qualified"] = all(checks.values())
    report["runtimeDefault"] = False
    report["sourceCounts"] = {
        "LaPa": data.read(root / "real.json")["counts"],
        "FaceSynthetics": data.read(root / "synthetic.json")["counts"],
    }
    if report["qualified"]:
        state.update(version="1.0.0", accepted=True)
        data.write(root / "pyrois-adapter.json", state)
        report["candidateReleaseSha256"] = data.sha(root / "pyrois-adapter.json")
    data.write(root / "pyrois_validation.json", report)
    print("Gates", checks, "qualified", report["qualified"], flush=True)
