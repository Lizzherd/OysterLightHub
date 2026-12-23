"""Train and evaluate a local, optional context model for Sif.

All labels use the existing portrait study's units. Training and scoring use
author-separated rows. The fit command never selects on test or external scores.
The audit command requires frozen release weights and an unchanged split.
"""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
from fit import TARGETS, counts, dedupe, partition, predict, sample_weights, tree_output
from sif_samples import hash_file, read
from sklearn.ensemble import HistGradientBoostingRegressor
from upgrade import export_booster

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
VERSION = "1.3.0"
FORMAT = "OysterLightLab/Sif/1"
BASE = ASSETS / "portrait-model.json"
NAMES = TARGETS["light"]
QUANTILES = (0.25, 0.50, 0.75)
LIMITS = [[0, 255], [-8, 255], [0, 255], [0, 255], [-510, 510], [0, 510], [-255, 255], [0, 255]]
FEATURE_PROTOCOL = "OysterLightLab/SifFeatures/1"
POLICY = {
    "version": VERSION,
    "baseline": "portrait-model 1.2.0 including art supplement",
    "metric": "Within-author MAE, averaged over authors. Average relative change across eight targets.",
    "minTargetReductionPercent": 3.0,
    "keepPinballNoWorse": True,
    "minMeanReductionPercent": 8.0,
    "minReplacedTargets": 4,
    "minEligiblePercent": 90.0,
    "maxAuxiliaryWeightPercent": 10.0,
    "tieMarginPP": 0.35,
    "seed": 743,
    "textDigest": "SHA-256 after converting CRLF to LF",
    "fallback": "Use the deployed 1.2.0 estimate for every skipped target, photo or incompatible model.",
}
# Leaves, stages, learning rate, minimum observations per leaf.
SCHEDULE = [
    ("1.3.0-alpha.1", "pose", 6, 52, 0.081, 54),
    ("1.3.0-alpha.2", "context", 8, 74, 0.069, 38),
    ("1.3.0-beta.1", "context", 12, 112, 0.055, 36),
]


def write(path, value, compact=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
    )
    path.write_bytes((text + "\n").encode("utf8"))


def release():
    model = json.loads(BASE.read_text("utf-8-sig"))
    if (
        model["version"] != "1.2.0"
        or model["light"]["targets"] != NAMES
        or model["light"].get("supplementCount") != 72
    ):
        raise ValueError("Use the 1.2.0 deployment including its 72 supplementary photos")
    return model["light"]


def load(path, contract=None):
    meta, *rows = read(path)
    if (
        meta.get("protocol") != FEATURE_PROTOCOL
        or meta.get("targets") != NAMES
        or (contract is not None and meta.get("names") != contract)
    ):
        raise ValueError("Unexpected feature or target layout")
    if not rows:
        raise ValueError("Empty input")
    for row in rows:
        x = row["sif"]
        if (
            x is not None
            and (len(x) != len(meta["names"]) or not np.isfinite(x).all())
            or len(row["light"]) != 8
            or not np.isfinite(row["light"]).all()
        ):
            raise ValueError("Invalid measurement")
    return meta["names"], rows


def audit_groups(groups):
    seen, works, all_rows = {}, {}, []
    for name, rows in groups.items():
        # COS and art photos by the same author stay in the training partition.
        name = "train" if name in ("trainExtra", "art") else name
        for row in rows:
            if not row["author"] or seen.setdefault(row["author"], name) != name:
                raise ValueError("Author spans partitions")
            if not row["work"] or works.setdefault(row["work"], row["author"]) != row["author"]:
                raise ValueError("Work spans authors")
            all_rows.append(row)
    if len({r["id"] for r in all_rows}) != len(all_rows) or len(list(dedupe(all_rows))) != len(
        all_rows
    ):
        raise ValueError("Duplicate detected across input rows")
    return {
        "images": len(all_rows),
        "works": len(works),
        "authors": len(seen),
        "duplicateImages": 0,
        "groupOverlap": 0,
    }


def source_rows(args):
    names, cos = load(args.cos)
    _, art = load(args.art, names)
    groups = {
        s: [r for r in cos if partition(r["author"]) == s] for s in ["train", "validation", "test"]
    }
    groups["art"] = art
    if any(partition(r["author"]) != "train" for r in art):
        raise ValueError("Only the supplementary training fold may be used")
    if args.extra:
        _, extra = load(args.extra, names)
        if any(partition(r["author"]) != "train" for r in extra):
            raise ValueError("Only COS training authors can extend the training fold")
        groups["trainExtra"] = extra
    if [len(groups[k]) for k in ("train", "validation", "test", "art")] != [4213, 1001, 1178, 72]:
        raise ValueError("Different 1.2.0 split; use a separate predeclared protocol")
    return names, groups


def eligible(rows):
    return np.asarray([r["sif"] is not None for r in rows], bool)


def data(rows):
    return np.asarray([r["sif"] for r in rows if r["sif"] is not None], float)


def baseline(rows, old):
    return np.asarray([predict(old, r["scene"], deployed=True) for r in rows])


def weighted(rows):
    keep = [r for r in rows if r["sif"] is not None]
    weights = sample_weights(keep)
    weights /= weights.mean()
    y = np.asarray([r["light"] for r in keep])
    return data(keep), y, weights


def balance(rows):
    _, inv = np.unique([r["author"] for r in rows], return_inverse=True)
    return 1.0 / (np.bincount(inv)[inv] * len(np.unique(inv)))


def comparison(rows, old, before, after):
    y = np.asarray([r["light"] for r in rows])
    w = balance(rows)
    fixed = np.asarray(old["baseline"])[:, 1]
    const = w @ np.abs(y - fixed)

    def measure(f):
        mae = w @ np.abs(y - f[:, :, 1])
        coverage = w @ ((y >= f[:, :, 0]) & (y <= f[:, :, 2]))
        residue = y[..., None] - f
        pin = w @ np.maximum(
            residue * np.array(QUANTILES), -residue * (1.0 - np.array(QUANTILES))
        ).mean(2)
        return mae, coverage, pin

    b, cb, pb = measure(before)
    a, ca, pa = measure(after)

    def gains(x, y):
        return 100 * (1 - x / np.maximum(y, 1e-8))

    def mean(x):
        return round(float(x.mean()), 4)

    table = np.column_stack(
        [const, b, a, gains(a, b), gains(a, const), cb, ca, pb, pa, gains(pa, pb)]
    )
    cols = [
        "fixedMAE",
        "previousMAE",
        "mae",
        "vsPreviousPct",
        "vsFixedPct",
        "previousCoverage",
        "coverage",
        "previousPinball",
        "pinball",
        "pinballGainPct",
    ]
    return {
        "images": len(rows),
        "used": int(eligible(rows).sum()),
        "authors": len({r["author"] for r in rows}),
        "meanReductionVsPreviousPct": mean(gains(a, b)),
        "previousMeanReductionVsFixedPct": mean(gains(b, const)),
        "meanReductionVsFixedPct": mean(gains(a, const)),
        "meanPinballReductionPct": mean(gains(pa, pb)),
        "meanCoverage": mean(ca),
        "targets": {
            k: dict(zip(cols, v.tolist(), strict=True))
            for k, v in zip(NAMES, table.round(5), strict=True)
        },
    }


def sorted_rows(raw):
    # Keep the chosen central estimate when quantile surfaces cross.
    v = np.asarray(raw).copy()
    for j, (low, high) in enumerate(LIMITS):
        v[:, j] = np.clip(v[:, j], low, high)
    v[:, :, 0] = np.minimum(v[:, :, 0], v[:, :, 1])
    v[:, :, 2] = np.maximum(v[:, :, 2], v[:, :, 1])
    return v


def train(rows, validation, prev, config):
    tag, kind, leaves, stages, rate, minimum = config
    x, y, w = weighted(rows)
    v = data(validation)
    width = 15 if kind == "pose" else x.shape[1]
    x, v = x[:, :width], v[:, :width]
    check = np.concatenate([x[:97], v])
    result = prev.copy()
    keep = eligible(validation)
    heads, maxerr = [], 0.0
    for j in range(y.shape[1]):
        triple = []
        for col, q in enumerate(QUANTILES):
            algo = HistGradientBoostingRegressor(
                loss="absolute_error" if q == 0.5 else "quantile",
                quantile=None if q == 0.5 else q,
                l2_regularization=2.0,
                max_leaf_nodes=leaves,
                min_samples_leaf=minimum,
                max_iter=stages,
                learning_rate=rate,
                early_stopping=False,
                random_state=POLICY["seed"],
            )
            algo.fit(x, y[:, j], sample_weight=w)
            result[keep, j, col] = algo.predict(v)
            tree, err = export_booster(algo, check)
            triple.append(tree)
            maxerr = max(maxerr, float(err))
        heads.append(triple)
        if (j + 1) % 4 == 0:
            print(tag, "fit", j + 1, "heads", flush=True)
    return heads, result, maxerr


def predict_serialized(model, rows, previous):
    out = previous.copy()
    for i, row in enumerate(rows):
        vec = row["sif"]
        if vec is None:
            continue
        for j, head in enumerate(model["heads"]):
            if not head:
                continue
            out[i, j] = [v["base"] + sum(tree_output(t, vec) for t in v["trees"]) for v in head]
    return sorted_rows(out)


def check_vectors(model, rows, prev, forecast):
    """JS export parity on every row. Numerical vectors only, via stdin."""
    test = HERE / "sif_verify.js"
    payload = [
        json.dumps({"model": model}),
        *(
            json.dumps([r["sif"], p.tolist()], separators=(",", ":"))
            for r, p in zip(rows, prev, strict=True)
        ),
    ]
    arr = subprocess.run(
        ["node", str(test)],
        input="\n".join(payload) + "\n",
        capture_output=True,
        text=True,
        encoding="utf8",
        check=True,
    )
    actual = np.asarray([json.loads(s) for s in arr.stdout.splitlines()])
    if actual.shape != forecast.shape:
        raise ValueError("JS output shape mismatch")
    diff = float(np.max(np.abs(actual - forecast)))
    if not np.isfinite(diff) or diff > 1e-6:
        raise ValueError("JS output mismatch")
    return diff


def calibration(groups, chosen, schedule, old, val, prev, best):
    """Learn offsets from four new author-held folds of training only.

    Validation can keep a calibrated endpoint pair only if quantile loss
    improves and the middle-half coverage moves closer to 50%. Median
    estimates are unchanged. Skip the calibration without changing labels.
    """
    recipe = {row[0]: row for row in schedule}
    train = groups["train"]

    def fold(r):
        return int(sha256(("sif-cal/" + r["author"]).encode("utf8")).hexdigest()[:8], 16) % 4

    accum = []
    for hold in range(4):
        check = [r for r in train if fold(r) == hold and r["sif"] is not None]
        y = np.asarray([r["light"] for r in check])
        xt = data(check)
        correction = np.zeros((len(check), len(NAMES), 2))
        for key in set(chosen) - {None}:
            _, kind, leaves, stages, rate, minimum = recipe[key]
            rows = train + (groups["trainExtra"] if "rc." in key else []) + groups["art"]
            x, labels, w = weighted([r for r in rows if fold(r) != hold])
            width = 15 if kind == "pose" else x.shape[1]
            for j, tag in enumerate(chosen):
                if tag != key:
                    continue
                for k, q in enumerate((0.25, 0.75)):
                    learner = HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=q,
                        l2_regularization=2.0,
                        max_leaf_nodes=leaves,
                        min_samples_leaf=minimum,
                        max_iter=stages,
                        learning_rate=rate,
                        early_stopping=False,
                        random_state=POLICY["seed"],
                    )
                    learner.fit(x[:, :width], labels[:, j], sample_weight=w)
                    correction[:, j, k] = y[:, j] - learner.predict(xt[:, :width])
        print("Interval calibration, fold", hold, len(check), flush=True)
        accum.extend(zip(check, correction, strict=True))
    weight = balance([r for r, _ in accum])
    allres = np.stack([r for _, r in accum])
    shifts = np.zeros((len(NAMES), 3))
    for j, key in enumerate(chosen):
        if not key:
            continue
        for k, q in enumerate((0.25, 0.75)):
            y = allres[:, j, k]
            order = np.argsort(y)
            shifts[j, k * 2] = round(
                float(np.interp(q, np.cumsum(weight[order]) - 0.5 * weight[order], y[order])), 6
            )
    before = comparison(val, old, prev, sorted_rows(best))
    attempt = best.copy()
    attempt[eligible(val)] += shifts
    trial = comparison(val, old, prev, sorted_rows(attempt))
    adopted = []
    for j, key in enumerate(NAMES):
        b, a = before["targets"][key], trial["targets"][key]
        if a["pinball"] < b["pinball"] and abs(a["coverage"] - 0.5) < abs(b["coverage"] - 0.5):
            adopted.append(key)
        else:
            shifts[j] = 0
    return shifts, {
        "version": "1.3.0-rc.2",
        "samples": len(accum),
        "folds": 4,
        "method": "Training-only group-held quantile residuals, per-endpoint offsets. No median shift.",
        "decision": "Keep intervals only if validation pinball improves and absolute coverage gap from 0.5 narrows.",
        "before": before,
        "trial": trial,
        "adopted": adopted,
        "shifts": shifts.tolist(),
    }


def confidence(rows, before, after):
    """Paired resampling by platform account. Covers variation across grouped observations."""
    _, inv = np.unique([r["author"] for r in rows], return_inverse=True)
    y = np.asarray([r["light"] for r in rows])
    n = len(np.unique(inv))

    def mae(pred):
        err = np.abs(y - pred[:, :, 1])
        return np.stack([err[inv == i].mean(0) for i in range(n)])

    a, b = mae(before), mae(after)
    rng = np.random.default_rng(POLICY["seed"])
    gain = []
    for _ in range(20):
        m = rng.integers(n, size=(100, n))
        gain.append((1.0 - b[m].mean(1) / np.maximum(a[m].mean(1), 1e-8)).mean(1) * 100)
    return np.round(np.percentile(np.concatenate(gain), [2.5, 97.5]), 3).tolist()


def scores(rows, old, before, after):
    report = comparison(rows, old, before, after)
    report["pairedBootstrap95Pct"] = confidence(rows, before, after)

    def bright(r):
        return r["scene"][2]

    tests = {
        "lowKey": lambda r: bright(r) < 80,
        "highKey": lambda r: bright(r) > 162,
        "smallFace": lambda r: r["sif"] is not None and r["sif"][6] < 0.16,
        "offAxis": lambda r: r["sif"] is not None and r["sif"][10] > 0.21,
        "highCheekContrast": lambda r: r["light"][0] > 24,
    }
    tests.update({s: lambda r, s=s: r["source"] == s for s in sorted({r["source"] for r in rows})})
    report["slices"] = {}
    for key, select in tests.items():
        take = np.asarray([select(r) for r in rows])
        if take.sum() < 15:
            continue
        current = [r for r, yes in zip(rows, take, strict=True) if yes]
        s = comparison(current, old, before[take], after[take])
        report["slices"][key] = {
            k: s[k]
            for k in ["images", "authors", "used", "meanReductionVsPreviousPct", "meanCoverage"]
        }
    return report


def audit(args):
    out = args.output
    reportfile = out / "sif-validation.json"
    weights = out / "sif-model.json"
    report = json.loads(reportfile.read_text("utf8"))
    model = json.loads(weights.read_text("utf8"))
    names, groups = source_rows(args)
    if report["policy"] != POLICY:
        raise ValueError("Locked validation policy changed")
    if not report["validationPassed"] or report["modelDigest"] != hash_file(weights):
        raise ValueError("Check validation and lock before evaluation")
    if report["baselineDigest"] != hash_file(BASE) or model["features"] != names:
        raise ValueError("Base or feature layout changed")
    inputs = {
        k: hash_file(getattr(args, k)) for k in ["cos", "art", "extra"] if getattr(args, k, None)
    }
    if report["inputDigest"] != inputs:
        raise ValueError("Keep the development rows fixed")
    _, groups["external"] = load(args.external, names)
    if args.blind:
        _, groups["blind"] = load(args.blind, names)
    report["audit"] = audit_groups(groups)
    report["audit"]["sources"] = {k: counts(v) for k, v in groups.items()}
    report["audit"]["externalDigest"] = hash_file(args.external)
    if args.blind:
        report["audit"]["blindDigest"] = hash_file(args.blind)
    old = release()
    assembled = [r for v in groups.values() for r in v]
    default = baseline(assembled, old)
    allpred = predict_serialized(model, assembled, default)
    error = check_vectors(model, assembled, default, allpred)
    report["nodeParity"] = {
        "images": len(assembled),
        "targets": len(NAMES),
        "quantilesPerTarget": 3,
        "maxError": error,
    }
    start = 0
    for name, rows in groups.items():
        end = start + len(rows)
        before, after = default[start:end], allpred[start:end]
        start = end
        if name in ("test", "external", "blind"):
            s = scores(rows, old, before, after)
            print(
                name,
                "gain",
                s["meanReductionVsPreviousPct"],
                s["pairedBootstrap95Pct"],
                "fixed",
                s["meanReductionVsFixedPct"],
                "MAE gain by target",
                [round(t["vsPreviousPct"], 2) for t in s["targets"].values()],
            )
            report[name] = s
        elif name == "validation" and comparison(rows, old, before, after) != report["validation"]:
            raise ValueError("Validation did not reproduce")
    print("Node parity", report["nodeParity"])
    write(reportfile, report)


def fit(args):
    names, groups = source_rows(args)
    old = release()
    report = {
        "version": VERSION,
        "format": FORMAT,
        "baselineVersion": "1.2.0",
        "baselineDigest": hash_file(BASE),
        "policy": POLICY,
        "sourceAudit": audit_groups(groups),
        "counts": {k: counts(v) for k, v in groups.items()},
    }
    val = groups["validation"]
    prev = baseline(val, old)
    best = prev.copy()
    old_stats = comparison(val, old, prev, prev)
    if abs(old_stats["previousMeanReductionVsFixedPct"] - 4.04) > 0.03:
        raise ValueError("Validation baseline changed unexpectedly")
    chosen = [None] * len(NAMES)
    heads = [None] * len(NAMES)
    pct = [0.0] * len(NAMES)
    candidates = {}
    maxerr = 0.0
    schedule = list(SCHEDULE)
    if args.extra:
        schedule.append(("1.3.0-rc.1", *SCHEDULE[-1][1:]))
    for config in schedule:
        tag = config[0]
        extra = groups.get("trainExtra", []) if "rc." in tag else []
        trainrows = groups["train"] + extra + groups["art"]
        weights = weighted(trainrows)[2]
        art_count = int(eligible(groups["art"]).sum())
        fraction = float(weights[-art_count:].sum() / weights.sum()) * 100
        if fraction > POLICY["maxAuxiliaryWeightPercent"]:
            raise ValueError("Too much non-COS weight")
        models, est, err = train(trainrows, val, prev, config)
        maxerr = max(maxerr, err)
        stats = comparison(val, old, prev, sorted_rows(est))
        print(
            tag,
            "validation MAE gain",
            stats["meanReductionVsPreviousPct"],
            "pinball gain",
            stats["meanPinballReductionPct"],
            flush=True,
        )
        candidates[tag] = {
            "config": config,
            "cosRows": len(trainrows) - len(groups["art"]),
            "fittedRows": len(weights),
            "supplementRows": art_count,
            "supplementWeightPct": round(fraction, 4),
            "validation": stats,
        }
        for j, k in enumerate(NAMES):
            score = stats["targets"][k]
            if score["vsPreviousPct"] < POLICY["minTargetReductionPercent"]:
                continue
            if (
                score["pinball"] > score["previousPinball"]
                or score["vsPreviousPct"] < pct[j] + POLICY["tieMarginPP"]
            ):
                continue
            chosen[j] = tag
            heads[j] = models[j]
            pct[j] = score["vsPreviousPct"]
            best[:, j] = est[:, j]
    offsets, cal = calibration(groups, chosen, schedule, old, val, prev, best)
    for j, h in enumerate(heads):
        if h:
            for branch, offset in zip(h, offsets[j], strict=True):
                branch["base"] += float(offset)
    best[eligible(val)] += offsets
    best = sorted_rows(best)
    report["intervalCalibration"] = cal
    model = {
        "format": FORMAT,
        "version": VERSION,
        "baselineVersion": "1.2.0",
        "protocol": FEATURE_PROTOCOL,
        "targets": NAMES,
        "features": names,
        "limits": LIMITS,
        "heads": heads,
        "selected": chosen,
    }
    published = predict_serialized(model, val, prev)
    maxerr = max(maxerr, float(np.max(np.abs(published - best))))
    if maxerr > 1e-6:
        raise ValueError("Portable estimate changed after export")
    stats = comparison(val, old, prev, published)
    passed = (
        stats["meanReductionVsPreviousPct"] >= POLICY["minMeanReductionPercent"]
        and sum(v is not None for v in chosen) >= POLICY["minReplacedTargets"]
        and stats["used"] * 100 >= stats["images"] * POLICY["minEligiblePercent"]
        and stats["meanPinballReductionPct"] >= 0
    )
    report.update(
        candidates=candidates,
        selected=dict(zip(NAMES, chosen, strict=True)),
        validation=stats,
        maxExportError=maxerr,
        validationPassed=passed,
    )
    report["inputDigest"] = {
        k: hash_file(getattr(args, k)) for k in ["cos", "art", "extra"] if getattr(args, k, None)
    }
    write(args.output / "sif-model.json", model, compact=True)
    report["modelDigest"] = hash_file(args.output / "sif-model.json")
    write(args.output / "sif-validation.json", report)
    print("Selected", chosen, stats["meanReductionVsPreviousPct"], passed, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True, dest="mode")
    for mode in ["fit", "audit"]:
        m = modes.add_parser(mode)
        for key in ("cos", "art", "output"):
            m.add_argument(key, type=Path)
        m.add_argument("--extra", type=Path)
        if mode == "audit":
            m.add_argument("--external", type=Path, required=True)
            m.add_argument("--blind", type=Path)
    args = p.parse_args()
    if args.mode == "fit":
        fit(args)
    else:
        audit(args)


if __name__ == "__main__":
    main()
