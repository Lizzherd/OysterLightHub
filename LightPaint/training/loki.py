"""Loki material response experiment. No model is fitted on a held-out building.

The 'select' command only opens training and validation data. The 'test'
command checks the sealed selection before opening the final building.
'verify' checks numerical parity for all eligible observations in Node.
"""

import argparse
import json
import os
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import sklearn
from fit import weighted_quantile
from loki_samples import PROTOCOL, SIZES, SPLITS, directions, require
from sklearn.ensemble import HistGradientBoostingRegressor
from surfaces import bands

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "assets"
VERSION = "OysterLightLab/Loki/1"
BASE_FILE = MODELS / "surface-model.json"
BASE = json.loads(BASE_FILE.read_text("utf8"))
BASELINE = json.loads((HERE / "surface-validation.json").read_text("utf8"))["materials"][
    "trainingBaseline"
]
MATERIALS = BASE["materials"]["classes"]
LABELS = sorted(MATERIALS)
TARGETS = [
    "directionRange",
    "directionRangeTail",
    "highlightSpan",
    "temporaryBrightPercent",
    "medianLuma",
]
FEATURES = [
    "q05",
    "q25",
    "q50",
    "q75",
    "q95",
    "q99",
    "p10",
    "p50",
    "p90",
    "q50-q05",
    "q95-q50",
    "q75-q25",
    "p50-p10",
    "p90-p50",
    "p90-p10",
    "p50-q50",
    "p10-q05",
    "p90-q95",
    "abs(p50-q50)",
] + LABELS
LIMITS = [510, 510, 255, 100, 255]
Q = [0.25, 0.5, 0.75]
OLD, STATIC, ROBUST, TREE = "1.0.0", "1.0.1", "1.1.0", "1.2.0"
POLICY = {
    "selection": "largest mean relative reduction vs 1.0.0 passing all validation gates; 1.1.0 wins ties",
    "weights": "same count per available material; mean over 5 source directions, then all region errors in building, then buildings equally",
    "validationMinimumVsBothPct": 3.0,
    "validationNoTargetWorseVsOld": True,
    "validationAllBuildingsImproveVsOld": True,
    "validationPinballNoWorseVsBoth": True,
    "excludedLabels": "common fixed 1.0.0 fallback in every score; no unsupported materials emitted",
    "outOfDomain": "same 1.0.0 prior if q95-q05 <25 or q50 outside 15..250",
}
require(
    len(LABELS) == 19 and BASE["version"] == OLD and BASE["materials"]["features"] == TARGETS,
    "Incompatible Loki baseline",
)


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        while data := f.read(1024 * 1024):
            h.update(data)
        return h.hexdigest()


def save(path, value, compact=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
    )
    tmp = path.with_suffix(".partial")
    tmp.write_bytes((text + "\n").encode("utf8"))
    tmp.replace(path)


def load(folder, splits=("train", "validation")):
    data, audit = {}, {}
    photos, scenes = set(), set()
    for split in splits:
        path = folder / (split + ".ndjson")
        rows = [json.loads(s) for s in path.read_text("utf8").splitlines() if s.strip()]
        require(len(rows) == SIZES[split], "Incorrect scene count")
        require({r["building"] for r in rows} == SPLITS[split], "Building contamination")
        n = 0
        for row in rows:
            key = row["key"]
            require(
                row["protocol"] == PROTOCOL and row["split"] == split and key not in scenes,
                "Repeated scene or incorrect split",
            )
            scenes.add(key)
            require(
                (row["sources"], row["responses"]) == directions(key) and len(row["input"]) == 5,
                "Incorrect lighting split",
            )
            hashes = set(row["hashes"])
            require(
                len(hashes) == len(row["hashes"]) == 25 and not (photos & hashes),
                "Duplicate lighting image or incomplete scene",
            )
            photos.update(hashes)
            n += len(row["target"])
            for values in row["target"].values():
                v = np.array(values)
                require(
                    v.shape == (5,) and (v >= 0).all() and (v <= LIMITS).all() and v[1] >= v[0],
                    "Bad response vector",
                )
            for ex in row["input"]:
                require(set(ex["luma"]) == set(row["target"]), "Mismatched regions")
                for count, features in [(6, ex["q"])] + [(3, l) for l in ex["luma"].values()]:
                    require(
                        len(features) == count
                        and sorted(features) == features
                        and all(0 <= x <= 255 for x in features),
                        "Bad input vector",
                    )
        data[split] = rows
        audit[split] = {
            "sha256": digest(path),
            "scenes": len(rows),
            "buildings": len(SPLITS[split]),
            "regions": n,
            "sourceFrames": 5 * len(rows),
            "targetFrames": 20 * len(rows),
            "sceneSources": n * 5,
        }
    return data, audit


def old_prior(key):
    return np.asarray([MATERIALS[key]["bands"][t] if key in MATERIALS else BASELINE[t] for t in TARGETS])


def static(train):
    # Same weighting as the public all-25 static estimator. 20-way labels only.
    obs = [(r["building"], k, v) for r in train for k, v in r["target"].items()]
    result = {}
    for k in LABELS:
        sample = [r for r in obs if r[1] == k]
        require(
            len(sample) == MATERIALS[k]["regions"]
            and len({a[0] for a in sample}) == MATERIALS[k]["groups"],
            "Changed material split",
        )
        result[k] = bands(sample)
    return result


def vector(q, l, k):
    a, b, c, d, e, _ = q
    x, y, z = l
    return (
        q
        + l
        + [c - a, e - c, d - b, y - x, z - y, z - x, y - c, x - a, z - e, abs(y - c)]
        + [int(k == j) for j in LABELS]
    )


def valid(q):
    return q[4] - q[0] >= 25 and 15 <= q[2] <= 250


def matrix(rows, stat):
    source, inputs, truth, groups, kinds, keys, usable = [], [], [], [], [], [], []
    fixed, updated = [], []
    for row in rows:
        for k, v in row["target"].items():
            for info in row["input"]:
                q, l = info["q"], info["luma"][k]
                source.append((q, k, l))
                inputs.append(vector(q, l, k))
                truth.append(v)
                groups.append(row["building"])
                kinds.append(k)
                keys.append(row["key"])
                usable.append(k in LABELS and valid(q))
                prior = old_prior(k)
                fixed.append(prior)
                updated.append(stat.get(k, prior))
    return {
        "source": source,
        "x": np.array(inputs),
        "y": np.array(truth),
        "building": np.array(groups),
        "label": np.array(kinds),
        "scene": np.array(keys),
        "use": np.array(usable),
        "old": np.stack(fixed),
        "static": np.stack(updated),
    }


def weighted_train(data):
    valid_rows = data["use"]
    group = data["building"][valid_rows]
    counts = Counter(group)
    w = np.array([counts[g] ** -0.5 for g in group])
    return data["x"][valid_rows], data["y"][valid_rows], w / w.mean()


def linear(train):
    # Huber M-estimate with ridge shrinkage. Shared slopes, class intercepts.
    x, y, w = weighted_train(train)
    n = len(FEATURES) - len(LABELS)
    center = np.median(x, axis=0)
    scale = np.maximum(1, (np.quantile(x, 0.75, axis=0) - np.quantile(x, 0.25, axis=0)) / 1.35)
    z = np.column_stack([np.ones(len(x)), np.clip((x - center) / scale, -3, 3)])
    penalty = np.diag([0] + [55] * n + [85] * len(LABELS))
    coef = []
    for col in y.T:
        delta = max(1.0, 0.8 * np.median(abs(col - np.median(col))))
        weights = w.copy()
        for _ in range(14):
            zw = weights[:, None] * z
            beta = np.linalg.solve(zw.T @ z + penalty, zw.T @ col)
            residual = col - z @ beta
            weights = w * np.minimum(1.0, delta / np.maximum(0.001, np.abs(residual)))
        coef.append(beta)
    # Quantile offsets from training residuals, partially pooled by class.
    residual = y - z @ np.stack(coef).T
    allq = weighted_quantile(residual, w)
    offsets = {}
    for i, k in enumerate(LABELS):
        take = x[:, n + i] > 0
        own = weighted_quantile(residual[take], w[take])
        ratio = take.sum() / (take.sum() + 280.0)
        offsets[k] = np.round(ratio * own + (1 - ratio) * allq, 8).tolist()
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "beta": np.round(coef, 9).tolist(),
        "offsets": offsets,
    }


def as_trees(est):
    trees = []
    for stage in est._predictors:
        (tree,) = stage
        nodes = []
        for node in tree.nodes:
            if node["is_leaf"]:
                nodes.append(round(float(node["value"]), 9))
            else:
                require(not node["is_categorical"], "Numeric features only")
                nodes.append(
                    [
                        int(node["feature_idx"]),
                        float(node["num_threshold"]),
                        int(node["left"]),
                        int(node["right"]),
                    ]
                )
        trees.append(nodes)
    return {"start": float(est._baseline_prediction[0, 0]), "trees": trees}


def tree_model(train, check):
    x, y, w = weighted_train(train)
    all_trees = []
    worst = 0.0
    for name, col in zip(TARGETS, y.T, strict=True):
        triple = []
        for quantile in Q:
            est = HistGradientBoostingRegressor(
                loss="absolute_error" if quantile == 0.5 else "quantile",
                quantile=None if quantile == 0.5 else quantile,
                learning_rate=0.075,
                max_iter=64,
                max_leaf_nodes=9,
                min_samples_leaf=95,
                l2_regularization=4.0,
                early_stopping=False,
                random_state=743,
            )
            est.fit(x, col, sample_weight=w)
            model = as_trees(est)
            delta = np.max(abs(est.predict(check) - predict_tree(model, check)))
            require(delta < 1e-5, "Tree export drift")
            worst = max(worst, float(delta))
            triple.append(model)
        all_trees.append(triple)
        print("Fitted Loki", name, flush=True)
    return {"models": all_trees}, worst


def predict_tree(model, x):
    y = np.full(len(x), model["start"], dtype=float)

    def visit(index, selected):
        node = tree[index]
        if isinstance(node, list):
            j, edge, l, r = node
            left = x[selected, j] <= edge
            visit(l, selected[left])
            visit(r, selected[~left])
        else:
            y[selected] += node

    all_rows = np.arange(len(x))
    for tree in model["trees"]:
        visit(0, all_rows)
    return y


def make_model(version, weights):
    return {
        "format": VERSION,
        "version": version,
        "baseVersion": OLD,
        "protocol": PROTOCOL,
        "features": FEATURES,
        "labels": LABELS,
        "targets": TARGETS,
        "quantiles": Q,
        "limits": LIMITS,
        "responseDirections": 20,
        "weights": weights,
    }


def predict(data, model):
    pred = data["old"].astype(float).copy()
    use = data["use"]
    if not np.any(use):
        return pred
    x = data["x"][use]
    m = model["weights"]
    if model["version"] == ROBUST:
        z = np.column_stack([np.ones(len(x)), np.clip((x - m["center"]) / m["scale"], -3, 3)])
        y = (z @ np.asarray(m["beta"]).T)[:, :, None] + np.array(
            [m["offsets"][k] for k in data["label"][use]]
        )
    elif model["version"] == TREE:
        y = np.stack(
            [np.stack([predict_tree(t, x) for t in triple], axis=1) for triple in m["models"]], axis=1
        )
    else:
        raise ValueError("Unknown Loki candidate")
    y = np.clip(y, 0, np.asarray(LIMITS)[None, :, None])
    y[:, :, 0] = np.minimum(y[:, :, 0], y[:, :, 1])
    y[:, :, 2] = np.maximum(y[:, :, 2], y[:, :, 1])
    y[:, 1] = np.maximum(y[:, 1], y[:, 0])
    pred[use] = y
    return pred


def losses(data, pred):
    err = data["y"][:, :, None] - pred
    mae = np.abs(err[:, :, 1])
    pinball = np.maximum(err * Q, err * (np.array(Q) - 1)).mean(axis=2)
    inside = ((err[:, :, 0] >= 0) & (err[:, :, 2] <= 0)).astype(float)
    return np.stack([mae, pinball, inside], axis=1)


def metrics(data, pred):
    group = data["building"]
    values = losses(data, pred)
    each = {b: values[group == b].mean(axis=0) for b in sorted(set(group))}
    mean = np.mean(list(each.values()), axis=0)
    return {"mae": mean[0], "pinball": mean[1], "coverage": mean[2], "each": each}


def gain(values, ref):
    return (1 - values / np.maximum(ref, 0.00001)) * 100.0


def improvement(current, prior):
    return np.mean(gain(current["mae"], prior["mae"]))


def pin_delta(current, prior):
    return np.mean(gain(current["pinball"], prior["pinball"]))


def buildings(current, prior):
    return {str(k): np.mean(gain(z[0], prior["each"][k][0])) for k, z in current["each"].items()}


def gates(current, old, updated):
    return {
        "threePercentVsOld": bool(improvement(current, old) >= 3.0),
        "threePercentVsRecomputed": bool(improvement(current, updated) >= 3.0),
        "noTargetWorseVsOld": bool(np.all(current["mae"] <= old["mae"])),
        "allBuildingsImproveVsOld": bool(min(buildings(current, old).values()) > 0),
        "pinballNoWorseVsOld": bool(
            pin_delta(current, old) >= 0 and current["pinball"].mean() <= old["pinball"].mean()
        ),
        "pinballNoWorseVsRecomputed": bool(
            pin_delta(current, updated) >= 0 and current["pinball"].mean() <= updated["pinball"].mean()
        ),
    }


def rnd(x):
    return round(float(x), 6)


def summarize(data, predictions, validation=False):
    scores = {version: metrics(data, p) for version, p in predictions.items()}
    old, updated = scores[OLD], scores[STATIC]
    results = {}
    for version, s in scores.items():
        record = {
            "mae": [rnd(v) for v in s["mae"]],
            "pinball": [rnd(v) for v in s["pinball"]],
            "coverage": [rnd(v) for v in s["coverage"]],
            "gainVsOldPct": [rnd(v) for v in gain(s["mae"], old["mae"])],
            "meanGainVsOldPct": rnd(improvement(s, old)),
            "meanGainVsRecomputedPct": rnd(improvement(s, updated)),
            "meanPinballGainVsOldPct": rnd(pin_delta(s, old)),
            "meanPinballGainVsRecomputedPct": rnd(pin_delta(s, updated)),
            "gainByBuildingVsOldPct": {k: rnd(v) for k, v in buildings(s, old).items()},
        }
        if validation and version not in (OLD, STATIC):
            checks = gates(s, old, updated)
            record.update(checks=checks, passed=all(checks.values()))
        results[version] = record
    return results


def per_material(data, pred):
    result = {}
    for k in LABELS:
        rows = data["label"] == k
        if not rows.any():
            continue
        subset = {key: data[key][rows] for key in ("y", "building")}
        reference = metrics(subset, data["old"][rows])
        improved = metrics(subset, pred[rows])
        result[k] = {
            "regionCount": int(rows.sum() // 5),
            "gainVsOldPct": rnd(improvement(improved, reference)),
            "byTargetPct": [rnd(v) for v in gain(improved["mae"], reference["mae"])],
        }
    return result


def bootstrap(data, pred):
    """Conditional sensitivity to held-out scenes, not unseen buildings."""
    before = losses(data, data["old"])[:, 0, :]
    after = losses(data, pred)[:, 0, :]
    ids, inverse = np.unique(data["scene"], return_inverse=True)
    counts = np.bincount(inverse)
    totals = np.zeros((len(ids), 2, len(TARGETS)))
    np.add.at(totals, inverse, np.stack([before, after], axis=1))
    picks = np.random.default_rng(743).integers(0, len(ids), (2000, len(ids)))
    b, a = (totals[picks].sum(axis=1) / counts[picks].sum(axis=1)[:, None, None]).transpose(1, 0, 2)
    values = gain(a, b).mean(axis=1)
    return {
        "resamples": len(picks),
        "unit": "scene (one test building)",
        "meanGainVsOldPctInterval": [rnd(v) for v in np.percentile(values, [2.5, 97.5])],
    }


def count_rows(data):
    return {
        "inputs": len(data["x"]),
        "unseenLabels": int(np.sum(~np.isin(data["label"], LABELS))),
        "conditionalInputs": int(data["use"].sum()),
    }


def select(folder, output):
    # No test file is opened along this path.
    require(not (output / "loki-selection.json").exists(), "Select into a fresh output directory")
    data, audit = load(folder)
    stat = static(data["train"])
    train, val = (matrix(data[k], stat) for k in ("train", "validation"))
    check = np.vstack([train["x"], val["x"]])
    linear_model = make_model(ROBUST, linear(train))
    trees, maxerr = tree_model(train, check)
    tree = make_model(TREE, trees)
    models = {ROBUST: linear_model, TREE: tree}
    for name, model in models.items():
        save(output / ("loki-" + name + ".json"), model, True)
    save(output / "loki-1.0.1.json", {k: v.tolist() for k, v in stat.items()})
    estimates = {
        OLD: val["old"],
        STATIC: val["static"],
        **{version: predict(val, m) for version, m in models.items()},
    }
    scores = summarize(val, estimates, validation=True)
    eligible = [v for v in models if scores[v]["passed"]]
    chosen = max(eligible, key=lambda v: scores[v]["meanGainVsOldPct"], default=OLD)
    report = {
        "protocol": PROTOCOL,
        "branch": "Loki",
        "format": VERSION,
        "targets": TARGETS,
        "baseline": OLD,
        "validationPolicy": POLICY,
        "audit": audit,
        "compatibility": {"surfaceModelSha256": digest(BASE_FILE), "features": FEATURES},
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "maxTreeExportError": maxerr,
        "trainingRows": count_rows(train),
        "validationRows": count_rows(val),
        "validation": scores,
        "selected": chosen,
        "artifactDigests": {v: digest(output / ("loki-" + v + ".json")) for v in (STATIC, ROBUST, TREE)},
    }
    if chosen != OLD:
        save(output / "loki.json", models[chosen], True)
        report["validationByMaterial"] = per_material(val, estimates[chosen])
    save(output / "loki-selection.json", report)
    print("Selected", chosen)
    for k, v in scores.items():
        print(k, v["meanGainVsOldPct"], v["meanGainVsRecomputedPct"], v.get("checks", {}), flush=True)


def test(folder, output):
    lock = output / "loki-selection.json"
    report = json.loads(lock.read_text("utf8"))
    chosen = report["selected"]
    require(
        chosen in (ROBUST, TREE)
        and report["validation"][chosen]["passed"]
        and report["validationPolicy"] == POLICY,
        "No eligible candidate",
    )
    require(report["compatibility"]["surfaceModelSha256"] == digest(BASE_FILE), "Baseline changed")
    require(digest(output / "loki.json") == report["artifactDigests"][chosen], "Candidate changed")
    for version, expected in report["artifactDigests"].items():
        require(digest(output / f"loki-{version}.json") == expected, "Archived candidate changed")
    data, audit = load(folder, ("train", "validation", "test"))
    require(all(audit[x] == report["audit"][x] for x in ("train", "validation")), "Split changed")
    model = json.loads((output / "loki.json").read_text("utf8"))
    val = matrix(data["test"], static(data["train"]))
    pred = predict(val, model)
    report.update(
        audit=audit,
        testRows=count_rows(val),
        test=summarize(val, {OLD: val["old"], STATIC: val["static"], chosen: pred}),
        validationLock=digest(lock),
        testByMaterial=per_material(val, pred),
        testSensitivity=bootstrap(val, pred),
    )
    save(output / "loki-validation.json", report)
    print("Fixed selection", chosen, report["test"][chosen], report["testSensitivity"])


def fixtures(model):
    # Synthetic only. These compact vectors allow Node tests without the datasets.
    x = [
        ([6, 15, 29, 42, 62, 75], "metal", [9, 40, 81]),
        ([9, 60, 112, 151, 201, 228], "fabric", [48, 67, 108]),
        ([15, 79, 156, 218, 255, 255], "glass", [120, 235, 255]),
        ([0, 5, 15, 15, 25, 33], "wood", [0, 8, 10]),
        ([33, 74, 90, 156, 201, 222], "tile", [93, 120, 160]),
    ]
    data = {
        "x": np.asarray([vector(q, luma, k) for q, k, luma in x]),
        "use": np.ones(len(x), bool),
        "old": np.asarray([old_prior(k) for _, k, _ in x]),
        "label": np.asarray([k for _, k, _ in x]),
    }
    return [
        {
            "scene": q + [q[2], q[2], 0, 0, 0, 0, 0, 0],
            "label": k,
            "luma": luma,
            "bands": np.round(target, 9).tolist(),
        }
        for (q, k, luma), target in zip(x, predict(data, model), strict=True)
    ]


def verify(folder, output):
    """Use packaged JavaScript and weights, with every split checked."""
    report = json.loads((output / "loki-validation.json").read_text("utf8"))
    weights = MODELS / "loki.json"
    require(
        report["artifactDigests"][report["selected"]] == digest(weights) == digest(output / "loki.json"),
        "The installed candidate does not match the locked model",
    )
    data, audit = load(folder, ("train", "validation", "test"))
    require(audit == report["audit"], "Changed evaluation split")
    model = json.loads(weights.read_text("utf8"))
    stat = static(data["train"])
    source = """
const fs=require('fs');
const loki=require('./LightPaint/lib/loki');
const report=JSON.parse(fs.readFileSync(0,'utf8'));
if(!loki.summary.available)throw Error('Loki unavailable');
const rows=report.map(([q,k,l])=>{
  const scene=q.concat([q[2],q[2],0,0,0,0,0,0]);
  const p=loki.inspect(scene,k,l);
  return p?[p.basis,...Object.values(p.bands)]:null;
});
process.stdout.write(JSON.stringify(rows));
"""
    totals = Counter()
    worst = 0.0
    for split, rows in data.items():
        values = matrix(rows, stat)
        expected = predict(values, model)
        run = subprocess.run(
            ["node", "-e", source],
            cwd=HERE.parents[1],
            input=json.dumps(values["source"]).encode(),
            stdout=subprocess.PIPE,
            check=True,
            timeout=120,
        )
        observed = json.loads(run.stdout)
        for i, ((_, key, _), test) in enumerate(zip(values["source"], observed, strict=True)):
            if key not in LABELS:
                require(test is None, "Unsupported label emitted")
                totals["unavailable"] += 1
                continue
            require(test[0] == ("conditional" if values["use"][i] else "class"), "Fallback mismatch")
            totals[test[0]] += 1
            diff = float(np.max(np.abs(expected[i] - test[1:])))
            require(np.isfinite(diff) and diff < 1e-7, "Loki JS prediction mismatch")
            worst = max(worst, diff)
        print("Verified", split, len(observed), "input rows", flush=True)
    verification = {
        "mask": dict(totals),
        "maxAbsoluteError": worst,
        "featuresChecked": FEATURES[:9],
        "note": "Only the 6 global quantiles and 3 material quantiles are used. Other scene terms have valid padding.",
    }
    report["javascript"] = verification
    report["syntheticChecks"] = fixtures(model)
    save(output / "loki-validation.json", report)
    print(verification)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "test", "verify"))
    p.add_argument("sets", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.action == "select":
        select(a.sets, a.output)
    elif a.action == "test":
        test(a.sets, a.output)
    else:
        verify(a.sets, a.output)


if __name__ == "__main__":
    main()
