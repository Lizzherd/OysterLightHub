"""Training-building cross-validation for Loki 1.5. Never open the sealed test or validation sets."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path

from loki import (
    FEATURES,
    HERE,
    LABELS,
    TARGETS,
    TREE,
    digest,
    gain,
    load,
    make_model,
    matrix,
    metrics,
    np,
    predict,
    require,
    rnd,
    save,
    tree_model,
    vector,
)
from loki_gpu import fit as fit_gpu
from loki_gpu import transform
from loki_scene import EXTRA, expand

PLAN = HERE / "loki-hybrid-plan.json"
LOCK = "7442629f421d3013ae32699f7319305aa5ee8420dcb07e4109aaddb8f91ab3fa"
NAMES = FEATURES[: -len(LABELS)] + EXTRA + LABELS


def fingerprint(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def locked(out):
    require(fingerprint(PLAN) == LOCK, "Changed selection gates")
    plan = json.loads(PLAN.read_text("utf8"))
    out.mkdir(parents=True, exist_ok=True)
    snap = out / "protocol.json"
    if not snap.exists():
        snap.write_bytes(PLAN.read_bytes())
    require(fingerprint(snap) == LOCK, "Wrong selection gates")
    return plan


def dataset(sets, scene):
    rows, audit = load(sets, ("train",))
    measured = json.loads(scene.read_text("utf8"))
    require(
        measured["audit"] == audit and measured["extra"] == EXTRA, "Expected train-only frame features"
    )
    require(set(measured["scenes"]) == {r["key"] for r in rows["train"]}, "Unexpected scenes")
    raw = matrix(rows["train"], {})
    raw["small"] = raw["x"]
    expand(rows["train"], raw, measured["scenes"], len(LABELS))
    d = subset(raw, raw["use"])
    d["old"].fill(0)
    require(len(d["x"]) == 22097 and d["use"].all(), "Unexpected eligibility")
    h = sha256((audit["train"]["sha256"] + digest(scene) + LOCK).encode("ascii")).hexdigest()
    return d, audit, h


def subset(d, take):
    return {k: d[k][take] for k in ("building", "use", "x", "small", "y", "scene", "label", "old")}


def folds(d):
    buildings = sorted(set(d["building"]))
    require(len(buildings) == 8, "Expected eight training buildings")
    for name in buildings:
        i = d["building"] == name
        fit = subset(d, ~i)
        read = subset(d, i)
        require(not (set(fit["scene"]) & set(read["scene"])), "Shared room")
        yield str(name), np.flatnonzero(i), fit, read


def trees(d, h, out):
    for name, indices, train, read in folds(d):
        dest = out / ("forest-" + name + ".npz")
        if dest.exists():
            continue
        train["x"] = train["small"]
        read["x"] = read["small"]
        params, error = tree_model(train, read["x"])
        outputs = predict(read, make_model(TREE, params))
        save_fold(dest, h, indices, outputs, error)
        print("Sealed tree fold", name, len(read["x"]), error, flush=True)


def save_fold(dest, h, indices, pred, error):
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, digest=h, indices=indices, pred=pred, error=error)
    tmp.replace(dest)


def compact(model):
    norm = model["normal"]
    data = {
        "version": model["version"],
        "status": "researchOnly",
        "features": model["features"],
        "targets": TARGETS[:2],
        "normal": {
            "mu": norm["mu"],
            "sd": norm["sd"],
            "center": norm["center"][:2],
            "scale": norm["scale"][:2],
        },
        "nets": [],
    }
    for net in model["nets"]:
        nodes = []
        for index, layer in enumerate(net):
            w, b = np.array(layer["w"]), np.array(layer["b"])
            if index == len(net) - 1:
                w, b = w[[0, 3]], b[[0, 3]]
            nodes.append({"w": w.round(7).tolist(), "b": b.round(7).tolist()})
        data["nets"].append(nodes)
    return data


def medians(X, model):
    norm = model["normal"]
    x = transform(norm, X)
    values = []
    for layers in model["nets"]:
        h = x
        for i, layer in enumerate(layers):
            h = h @ np.asarray(layer["w"]).T + layer["b"]
            if i < len(layers) - 1:
                h = h / (1 + np.exp(-np.clip(h, -50, 50)))
        values.append(h)
    y = np.clip(np.mean(values, axis=0) * norm["scale"] + norm["center"], 0, 510)
    y[:, 1] = np.maximum(y[:, 0], y[:, 1])
    return y


def blend(old, new, weight):
    pred = old.copy()
    shift = weight * (new - old[:, :2, 1])
    pred[:, :2] = np.clip(pred[:, :2] + shift[:, :, None], 0, 510)
    pred[:, 1] = np.maximum(pred[:, 1], pred[:, 0])
    return pred


def train_compact(train, read, plan):
    from loki_gpu import replay

    arch = plan["network"]
    full, stats = fit_gpu(
        train,
        read,
        NAMES,
        plan["version"],
        hidden=tuple(arch["trainLayers"][1:3]),
        seeds=tuple(arch["seeds"]),
        epochs=arch["epochs"],
    )
    model = compact(full)
    output = medians(read["x"], model)
    error = float(np.max(abs(output - replay(read["x"], full)[:, :2, 1])))
    require(error < 0.001, "Inaccurate compact network")
    return model, stats, output, error


def nets(d, h, out, plan):
    for name, indices, train, read in folds(d):
        dest = out / ("net-" + name + ".npz")
        if dest.exists():
            continue
        model, stats, outputs, error = train_compact(train, read, plan)
        save(out / ("net-" + name + ".json"), stats)
        save_fold(dest, h, indices, outputs, error)
        print("Sealed GPU fold", name, len(read["x"]), error, flush=True)
    # This fit is kept for isolated synthetic benchmarking only. It is never
    # scored in cross-validation and cannot change the frozen selection.
    file = out / "loki-1.5.0-net.json"
    if not file.exists():
        model, stats, _, error = train_compact(d, subset(d, np.arange(64)), plan)
        save(file, model, True)
        stats["roundingError"] = error
        save(out / "full-fit.json", stats)


def restore(d, h, out):
    base = np.full((len(d["x"]), 5, 3), np.nan)
    neural = np.full((len(d["x"]), 2), np.nan)
    audit = {}
    for name, i, train, val in folds(d):
        entry = {
            "trainingInputs": len(train["x"]),
            "heldOutInputs": len(i),
            "heldOutScenes": len(set(val["scene"])),
        }
        for key, dest in [("forest", base), ("net", neural)]:
            with np.load(out / (key + "-" + name + ".npz"), allow_pickle=False) as outputs:
                require(
                    str(outputs["digest"]) == h and np.array_equal(outputs["indices"], i),
                    "Wrong fold metadata",
                )
                require(np.isnan(dest[i]).all(), "Repeated held-out rows")
                dest[i] = outputs["pred"]
                entry[key + "ExportError"] = float(outputs["error"])
        stats = json.loads((out / ("net-" + name + ".json")).read_text("utf8"))
        require(
            stats["trainingRows"] == entry["trainingInputs"] and stats["validationRows"] == len(i),
            "Wrong neural fold",
        )
        entry["gpuSteps"] = len(stats["seeds"]) * stats["stepsEach"]
        entry["gpuPeakReservedMiB"] = stats["peakReservedMiB"]
        audit[name] = entry
    require(np.isfinite(base).all() and np.isfinite(neural).all(), "Incomplete predictions")
    return base, neural, audit


def expected_bounds(pred):
    return bool(
        np.isfinite(pred).all()
        and (pred >= 0).all()
        and (pred <= np.array([510, 510, 255, 100, 255])[None, :, None]).all()
        and (np.diff(pred, axis=2) >= 0).all()
        and (pred[:, 1] >= pred[:, 0]).all()
    )


def active(a, b):
    return gain(a["mae"][:2], b["mae"][:2]).mean()


def sensitivity(new, old):
    order = sorted(old["each"])
    picks = np.random.default_rng(743).integers(0, len(order), size=(2000, len(order)))

    def sample(stat):
        err = np.stack([stat["each"][k][0, :2] for k in order])
        return err[picks].mean(axis=1)

    values = gain(sample(new), sample(old)).mean(axis=1)
    return np.percentile(values, [2.5, 97.5])


def assess(d, base, neural, alpha, plan):
    bounds = plan["gates"]
    candidate = blend(base, neural, alpha)
    old = metrics(d, base)
    new = metrics(d, candidate)
    delta = gain(new["mae"], old["mae"])
    pin = gain(new["pinball"][:2], old["pinball"][:2])
    buildings = {str(k): np.mean(gain(new["each"][k][0, :2], v[0, :2])) for k, v in old["each"].items()}
    common = []
    by_material = {}
    for label in LABELS:
        keep = d["label"] == label
        group = subset(d, keep)
        count = len(set(group["scene"]))
        groups = len(set(group["building"]))
        if not count:
            continue
        before = metrics(group, base[keep])
        after = metrics(group, candidate[keep])
        change = active(after, before)
        use = (
            count >= bounds["commonMaterialMinRegionCount"]
            and groups >= bounds["commonMaterialMinBuildingCount"]
        )
        if use:
            common.append(change)
        by_material[label] = {
            "regions": count,
            "buildings": groups,
            "common": use,
            "pairGainPct": rnd(change),
        }
    coverage = new["coverage"][:2]
    error = np.abs(coverage - 0.5) - np.abs(old["coverage"][:2] - 0.5)
    interval = sensitivity(new, old)
    require(len(common) > 0, "No common labels")
    tests = {
        "activeAverage": delta[:2].mean() >= bounds["meanActiveMAEGainMinPct"],
        "bothImprove": delta[:2].min() >= bounds["eachActiveMAEGainMinPct"],
        "buildingsImproved": sum(v > 0 for v in buildings.values()) >= bounds["improvedBuildingMinCount"],
        "worstBuilding": min(buildings.values()) >= bounds["worstBuildingGainMinPct"],
        "eachPinball": pin.min() >= bounds["eachActivePinballGainMinPct"],
        "coverageLimits": coverage.min() >= bounds["calibratedCoverageMin"]
        and coverage.max() <= bounds["calibratedCoverageMax"],
        "coverageCalibration": error.max() <= bounds["maxIncreaseInDeviationFromHalf"],
        "mostCommonImprove": np.mean(np.asarray(common) > 0) >= bounds["minShareImprovedCommonMaterials"],
        "worstCommon": min(common) >= bounds["worstCommonMaterialGainMinPct"],
        "orderedBounded": expected_bounds(candidate),
        "otherTargetsUnchanged": np.array_equal(base[:, 2:], candidate[:, 2:]),
        "positiveBootstrap": interval[0] > 0,
    }
    return {
        "weight": alpha,
        "mae": [rnd(v) for v in new["mae"]],
        "gainPct": [rnd(v) for v in delta],
        "meanActiveGainPct": rnd(delta[:2].mean()),
        "meanAllGainPct": rnd(delta.mean()),
        "activePinballGainPct": [rnd(v) for v in pin],
        "activeCoverage": [rnd(v) for v in coverage],
        "activeMeanByBuildingPct": {k: rnd(v) for k, v in buildings.items()},
        "commonMaterials": len(common),
        "commonImproved": sum(float(z) > 0 for z in common),
        "worstCommonGainPct": rnd(min(common)),
        "activeBootstrapPct": [rnd(v) for v in interval],
        "material": by_material,
        "checks": {k: bool(v) for k, v in tests.items()},
        "passed": all(tests.values()),
    }


def choose(rows):
    passing = [r for r in rows if r["passed"]]
    if not passing:
        return 0
    best = max(r["meanActiveGainPct"] for r in passing)
    return min(r["weight"] for r in passing if r["meanActiveGainPct"] >= best - 0.25)


def benchmark(path):
    output = subprocess.run(
        ["node", str(HERE / "loki_bench.js"), str(path.resolve())],
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    )
    data = json.loads(output.stdout)
    rows = data["samples"]

    def sample(row):
        x = vector(row["scene"][:6], row["luma"], row["key"])
        return x[: -len(LABELS)] + row["scene"][6:] + x[-len(LABELS) :]

    inputs = np.array([sample(r) for r in rows])
    y = medians(inputs, json.loads(path.read_text("utf8")))
    base = np.array([r["base"] for r in rows])
    expected = blend(base, y, 0.5)
    point = np.max(abs(y - np.array([r["estimates"] for r in rows])))
    error = np.max(abs(expected - np.array([r["after"] for r in rows])))
    require(max(error, point) < 1e-7 and expected_bounds(expected), "Node replay differs")
    stats = data["measure"]
    stats.update(
        inputs=len(rows),
        maxAbsoluteError=float(max(error, point)),
        budgetPass=path.stat().st_size <= 160 * 1024
        and stats["hybrid"]["p50Ms"] < 2
        and stats["hybrid"]["p95Ms"] < 5,
    )
    return stats


def report(d, h, audit, out, plan):
    base, neural, fold_audit = restore(d, h, out)
    require(expected_bounds(base), "Bad baseline")
    baseline = metrics(d, base)
    results = [assess(d, base, neural, alpha, plan) for alpha in plan["weights"]]
    selected = choose(results)
    fit = json.loads((out / "full-fit.json").read_text("utf8"))
    fit["trainingRowsUsedForExportCheck"] = fit.pop("validationRows")
    artifact = out / "loki-1.5.0-net.json"
    r = {
        "model": "Loki",
        "version": plan["version"],
        "status": "trainCrossValidationOnly",
        "deployed": TREE,
        "planSha256": LOCK,
        "protocol": plan["protocol"],
        "inputDigest": h,
        "audit": audit,
        "eligibleInputs": len(base),
        "folds": fold_audit,
        "targets": TARGETS,
        "baselineMAE": [rnd(v) for v in baseline["mae"]],
        "baselineActiveCoverage": [rnd(v) for v in baseline["coverage"][:2]],
        "choices": results,
        "chosenWeight": selected,
        "fullFitForBenchmarkOnly": fit,
        "artifactSha256": digest(artifact),
        "artifactBytes": artifact.stat().st_size,
        "cost": benchmark(artifact),
    }
    save(out / "loki-hybrid.json", r)
    for item in results:
        print({k: v for k, v in item.items() if k != "material"})
    print("Training-only selection", selected, flush=True)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("trees", "nets", "report"))
    p.add_argument("sets", type=Path)
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    return p.parse_args()


if __name__ == "__main__":
    args = parse()
    protocol = locked(args.output)
    data, audit, token = dataset(args.sets, args.scene)
    if args.action == "trees":
        trees(data, token, args.output)
    elif args.action == "nets":
        nets(data, token, args.output, protocol)
    else:
        report(data, token, audit, args.output, protocol)
