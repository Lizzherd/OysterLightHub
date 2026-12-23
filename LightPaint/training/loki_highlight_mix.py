"""1.10.0 nested model comparison, on eight original training buildings only.

Match candidate and reference predictions by row. There are 28 independent
fits per algorithm, not 56 independent sets of images. In each outer fold
even the base estimators for the mixer inputs exclude the outer building.
"""

import argparse
from pathlib import Path

from loki import LABELS, TARGETS, gain, losses, np, rnd
from loki_fresh_data import digest, read, require, write
from loki_fresh_fit import folds, predictions, split_data, weights
from loki_fresh_samples import dataset, names
from loki_highlight import highlight_only
from loki_highlight_pairs import LOCK, config, inner_predictions
from loki_highlight_support import adjust, check_source, pooled
from loki_hybrid import expected_bounds


def variables(x, old, net, plan):
    cols = names("context")
    base = x[:, [cols.index(c) for c in plan["inputs"]]]
    a, b = old[:, 2], net[:, 2]
    wa = a[:, 2] - a[:, 0]
    wb = b[:, 2] - b[:, 0]
    diff = b[:, 1] - a[:, 1]
    observed = x[:, cols.index("p90-p50")]
    desc = {
        "tree.median": a[:, 1],
        "net.median": b[:, 1],
        "tree.width": wa,
        "net.width": wb,
        "tree.skew": a[:, 2] + a[:, 0] - 2 * a[:, 1],
        "net.skew": b[:, 2] + b[:, 0] - 2 * b[:, 1],
        "median.diff": diff,
        "median.absDiff": np.abs(diff),
        "width.diff": wb - wa,
        "tree.median-minus-observed": a[:, 1] - observed,
        "net.median-minus-observed": b[:, 1] - observed,
    }
    require(list(desc) == plan["descriptors"], "Descriptor mismatch")
    values = np.column_stack([base, *desc.values(), x[:, -len(LABELS) :]])
    require(np.isfinite(values).all(), "Missing test inputs")
    return values


def omega(theta, z, residual, difference, weight, plan):
    """Smoothed pinball loss and its gradient. Raw mixture during fitting only."""
    e = residual - (z @ theta)[:, None] * difference
    s = np.sqrt(e * e + plan["delta"] ** 2)
    skew = np.array([-0.25, 0.0, 0.25])
    loss = 0.5 * (s - plan["delta"]) + skew * e
    gradient = np.sum((0.5 * e / s + skew) * difference * weight, axis=1)
    return float((loss * weight).sum() + plan["ridge"] * (theta @ theta)), -(z.T @ gradient) + 2 * plan[
        "ridge"
    ] * theta


def normalized(values, model):
    z = np.clip((values - model["location"]) / model["scale"], -model["clip"], model["clip"])
    return np.column_stack([np.ones(len(z)), z])


def learn(data, old, net, plan, constant=False):
    from scipy.optimize import minimize

    require(TARGETS[2] == "highlightSpan" and len(old) == len(net) == len(data["x"]), "Wrong target")
    features = variables(data["x"], old, net, plan)
    if constant:
        features = features[:, :0]
    profile = {
        "version": plan["version"],
        "protocol": LOCK,
        "interceptOnly": constant,
        "reference": plan["constantReference"],
        "clip": plan["clip"],
        "location": features.mean(axis=0).tolist(),
        "scale": np.maximum(features.std(axis=0), plan["scaleFloor"]).tolist(),
    }
    z = normalized(features, profile)
    difference = net[:, 2] - old[:, 2]
    residual = data["y"][:, 2, None] - old[:, 2] - plan["constantReference"] * difference
    weight = weights(data)[:, None] * np.array([1, 2, 1]) / (4 * len(z))
    result = minimize(
        omega,
        np.zeros(z.shape[1]),
        args=(z, residual, difference, weight, plan),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": plan["tolerance"], "maxiter": plan["maxIterations"]},
    )
    require(result.success and np.isfinite(result.x).all(), "No convergence in mixing model")
    profile["coefficients"] = result.x.tolist()
    profile["iterations"] = int(result.nit)
    return profile


def mix_weight(x, old, net, model, plan):
    require(model["protocol"] == LOCK and model["version"] == plan["version"], "Wrong mixing profile")
    values = variables(x, old, net, plan)
    if model["interceptOnly"]:
        values = values[:, :0]
    z = normalized(values, model)
    score = model["reference"] + z @ model["coefficients"]
    require(np.isfinite(score).all(), "Bad mixture")
    return np.clip(score, 0, 1)


def summarize(d, old, net, constant, weight, plan):
    fixed = highlight_only(old, old + plan["constantReference"] * (net - old))
    beta = adjust(old, net, constant)
    updated = adjust(old, net, weight)
    estimates = [old, fixed, beta, updated]
    errors = np.stack([losses(d, e)[:, :, 2] for e in estimates], axis=1)
    groups = d["building"]
    cfg = plan["gates"]

    def subset(use):
        if not use.any():
            return {"rows": 0, "buildings": 0}
        keys = groups[use]
        m = pooled(errors[use], keys)
        return {
            "rows": int(use.sum()),
            "buildings": len(set(keys)),
            "mae": np.round(m[:, 0], 6).tolist(),
            "pinball": np.round(m[:, 1], 6).tolist(),
            "coverage": np.round(m[:, 2], 6).tolist(),
            "maeGainVs12Pct": rnd(gain(m[3, 0], m[0, 0])),
            "maeGainVs18Pct": rnd(gain(m[3, 0], m[1, 0])),
            "maeGainVsControlPct": rnd(gain(m[3, 0], m[2, 0])),
            "pinballGainVs18Pct": rnd(gain(m[3, 1], m[1, 1])),
            "meanWeight": rnd(pooled(weight[use], keys)),
        }

    total = subset(np.ones(len(old), dtype=bool))
    by_building = {str(b): subset(groups == b) for b in sorted(set(groups))}
    by_material = {k: subset(d["label"] == k) for k in LABELS}
    enough = [
        v
        for v in by_material.values()
        if v["rows"] >= cfg["minMaterialRows"] and v["buildings"] >= cfg["minMaterialBuildings"]
    ]
    offset = np.abs(old[:, 2, 1] - net[:, 2, 1])
    challenge = subset(offset >= cfg["disagreementThreshold"])
    matrix = np.stack([errors[groups == b].mean(axis=0)[:, 0] for b in sorted(set(groups))])
    picks = np.random.default_rng(743).integers(0, len(matrix), size=(4000, len(matrix)))
    sample = matrix[picks].mean(axis=1)
    interval = np.percentile(gain(sample[:, 3], sample[:, 1]), [2.5, 97.5]).round(6).tolist()
    positive = sum(v["maeGainVs18Pct"] > 0 for v in by_building.values())
    other = [0, 1, 3, 4]
    gates = {
        "original": total["maeGainVs12Pct"] >= cfg["minimumMaeGainVs12Pct"],
        "fixed": total["maeGainVs18Pct"] >= cfg["minimumMaeGainVs18Pct"],
        "constantControl": total["maeGainVsControlPct"] >= cfg["minimumMaeGainVsControlPct"],
        "positiveBuildings": positive >= cfg["minPositiveBuildingsVs18"],
        "buildingFloor": min(v["maeGainVs18Pct"] for v in by_building.values())
        >= cfg["minPerBuildingGainVs18Pct"],
        "materialFloor": bool(enough)
        and min(v["maeGainVs18Pct"] for v in enough) >= cfg["minMaterialGainVs18Pct"],
        "pinball": total["pinballGainVs18Pct"] >= cfg["minPinballGainVs18Pct"],
        "bootstrap": interval[0] >= cfg["minBootstrapLower95Vs18Pct"],
        "intervalCoverage": cfg["coverage"][0] <= total["coverage"][3] <= cfg["coverage"][1],
        "disagreement": challenge["rows"] < cfg["disagreementMinRows"]
        or challenge["maeGainVs18Pct"] >= cfg["minimumDisagreementGainVs18Pct"],
        "unchangedOthers": np.array_equal(old[:, other], updated[:, other]),
        "monotone": bool(expected_bounds(updated)),
    }
    return {
        "versions": ["1.2.0", "1.8.0", "inner constant", "1.10.0"],
        "all": total,
        "byBuilding": by_building,
        "byMaterial": by_material,
        "positiveBuildingsVs18": positive,
        "commonMaterials": len(enough),
        "interval95PctVs18": interval,
        "largeDisagreement": challenge,
        "innerControlMean": rnd(constant.mean()),
        "weightP10P50P90": np.percentile(weight, [10, 50, 90]).round(6).tolist(),
        "gates": gates,
        "passed": all(gates.values()),
    }


def pair_totals(entries):
    blocks = {}
    for row in entries:
        token = (row["kind"], *row["heldOut"])
        require(token not in blocks or row == blocks[token], "Unequal pair on second use")
        blocks[token] = row
    require(len(blocks) == 56 and len(entries) == 112, "Expected 28 pairs of models reused twice")
    nets = [r["stats"] for r in blocks.values() if r["kind"] == "nets"]
    require(len(nets) == 28, "Missing CUDA folds")
    return {
        "treeFits": 28,
        "networkFits": 28,
        "totalSteps": sum(r["steps"] for r in nets),
        "peakReservedMiB": max(r["peakMiB"] for r in nets),
        "maxDrift": max(r["stats"]["maxExportDrift"] for r in blocks.values()),
        "device": sorted({r["device"] for r in nets}),
        "cuda": sorted({r["cuda"] for r in nets}),
        "torch": sorted({r["torch"] for r in nets}),
    }


def evaluate(base, return_diagnostics=False):
    plan = config(base)
    candidate = check_source(base)
    d = dataset(base)
    old, _ = predictions(base, d, "prior")
    net, _ = predictions(base, d, "net-1.7.0")
    weight = np.full(len(old), np.nan)
    constants = np.full(len(old), np.nan)
    records = []
    fits = {}
    for outer, _, val, idx in folds(d):
        rows, prior, nn, meta = inner_predictions(base, d, outer)
        records.extend(meta)
        train = split_data(d, rows)
        require(
            not np.intersect1d(rows, idx).size and len(rows) + len(idx) == len(old), "Outer fold leakage"
        )
        fit = learn(train, prior, nn, plan)
        control = learn(train, prior, nn, plan, constant=True)
        weight[idx] = mix_weight(val["x"], old[idx], net[idx], fit, plan)
        constants[idx] = mix_weight(val["x"], old[idx], net[idx], control, plan)
        fits[outer] = {
            "rows": len(rows),
            "checkRows": len(idx),
            "iterations": fit["iterations"],
            "control": rnd(constants[idx][0]),
        }
        print("Nested fold", outer, fits[outer], flush=True)
    diagnostic = summarize(d, old, net, constants, weight, plan)
    profile = learn(d, old, net, plan)
    report = {
        "protocol": LOCK,
        "version": plan["version"],
        "network": candidate,
        "scope": "Cross-fitted training buildings only. No deployment, no previous external holdouts.",
        "fits": fits,
        "refits": pair_totals(records),
        **diagnostic,
    }
    if return_diagnostics:
        return profile, report, (d, old, net, constants, weight, plan)
    return profile, report


def run(base):
    output = base / "mix-report.json"
    target = base / "mix.json"
    require(not output.exists(), "Already evaluated")
    profile, report = evaluate(base)
    if not target.exists():
        write(target, profile)
    require(profile == read(target), "Changed final mixer")
    report.update({"profile": digest(target), "profileBytes": target.stat().st_size})
    write(output, report)
    print(
        report["refits"],
        report["all"],
        report["largeDisagreement"],
        report["gates"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    run(p.parse_args().base)
