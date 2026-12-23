"""Frozen image-level metrics and acceptance checks for Aethon 1.2."""

import numpy as np

N = 15


def require(valid, message):
    if not valid:
        raise ValueError(message)


def matrix(truth, pred):
    """Vector of per-image confusion matrices, one vote per pixel."""
    where = np.asarray(truth)
    guess = np.asarray(pred)
    require(
        where.shape == guess.shape and where.ndim == 2 and where.size > 0,
        "Expected matching image batches",
    )
    require(
        min(where.min(), guess.min()) >= 0 and max(where.max(), guess.max()) < N, "Label outside mapping"
    )
    n = where.shape[0]
    indices = np.arange(n)[:, None] * N * N + where.astype(np.int64) * N + guess
    return np.bincount(indices.ravel(), minlength=n * N * N).reshape(n, N, N)


def per_class(tables):
    diag = np.diagonal(tables, axis1=-2, axis2=-1)
    total = tables.sum(axis=-1) + tables.sum(axis=-2) - diag
    return np.divide(diag, total, out=np.full(diag.shape, np.nan), where=total > 0)


def metrics(cms, nll):
    require(
        cms.ndim == 3 and cms.shape[1:] == (N, N) and cms.min() >= 0 and cms.sum() > 0,
        "Invalid confusion",
    )
    raw = cms.sum(axis=0)
    counts = raw.sum(axis=1)
    iou = per_class(raw)
    fg = iou[1:]
    require(np.isfinite(fg).any(), "No foreground score")
    return {
        "images": len(cms),
        "pixels": int(raw.sum()),
        "pixelAccuracy": float(raw.trace() / raw.sum()),
        "foregroundMIoU": float(np.nanmean(fg)),
        "foregroundClassesScored": int(np.isfinite(fg).sum()),
        "nll": float(nll) if nll is not None else None,
        "support": counts.tolist(),
        "supportImages": (cms.sum(axis=2) > 0).sum(axis=0).tolist(),
        "classIoU": [float(v) if np.isfinite(v) else None for v in iou],
    }


def bootstrap(before, after, seed, repetitions):
    require(
        before.shape == after.shape and np.array_equal(before.sum(axis=2), after.sum(axis=2)),
        "Paired image resampling requires matching labels",
    )
    n = len(before)
    rng = np.random.default_rng(seed)
    values = []
    for step in range(0, repetitions, 64):
        copies = rng.multinomial(n, np.full(n, 1 / n), size=min(64, repetitions - step))

        def average(cms, copies=copies):
            total = (copies @ cms.reshape(n, -1)).reshape(-1, N, N)
            return np.nanmean(per_class(total)[:, 1:], axis=1)

        values.extend((average(after) - average(before)).tolist())
    return np.percentile(values, [2.5, 97.5]).tolist()


def compare(before, after, cfg, interval=None):
    limits = cfg["gates"]
    old, new = before["dense"], after["dense"]
    for k in ("dense", "uniform"):
        require(
            before[k]["support"] == after[k]["support"]
            and before[k]["supportImages"] == after[k]["supportImages"],
            "Different evaluation pixels",
        )
    gain = new["foregroundMIoU"] - old["foregroundMIoU"]
    simple = after["uniform"]["foregroundMIoU"] - before["uniform"]["foregroundMIoU"]
    change = new["pixelAccuracy"] - old["pixelAccuracy"]
    class_changes = [
        None if a is None or b is None else b - a
        for a, b in zip(old["classIoU"], new["classIoU"], strict=True)
    ]
    cores = [k for k in limits["coreIds"] if old["support"][k] >= limits["coreMinPixels"]]
    present = [k for k in range(N) if old["supportImages"][k] >= limits["minimumImagesForClassGuard"]]
    rare = [k for k in cfg["rareIds"] if old["support"][k] > 0]
    rare_gain = float(np.mean([class_changes[k] for k in rare])) if rare else None
    nll = new["nll"] - old["nll"]
    checks = {
        "denseGain": gain >= limits["minDenseGain"],
        "uniformGain": simple >= limits["minSampleGain"],
        "accuracy": change >= -limits["maximumAccuracyDrop"],
        "core": bool(cores) and all(class_changes[k] >= -limits["coreMaxDrop"] for k in cores),
        "visibleClasses": bool(present)
        and all(class_changes[k] >= -limits["anyClassMaxDrop"] for k in present),
        "rareMean": rare_gain is not None and rare_gain >= limits["rareMeanMinGain"],
        "nll": nll <= limits["maxNllIncrease"],
    }
    if interval is not None:
        checks["positiveImageBootstrap"] = interval[0] > limits["auditBootstrapMinGain"]
    return {
        "gain": gain,
        "uniformGain": simple,
        "pixelAccuracyChange": change,
        "nllChange": nll,
        "classGains": class_changes,
        "rareIdsWithSupport": rare,
        "meanRareGain": rare_gain,
        "guardedIds": present,
        "bootstrap95": interval,
        "checks": checks,
        "passed": all(checks.values()),
    }


def choose(records):
    eligible = [r for r in records if r["check"]["passed"]]

    def criterion(r):
        return (
            r["metrics"]["dense"]["foregroundMIoU"],
            r["metrics"]["dense"]["pixelAccuracy"],
            -r["fraction"],
            -r["power"],
        )

    return max(eligible, key=criterion) if eligible else None
