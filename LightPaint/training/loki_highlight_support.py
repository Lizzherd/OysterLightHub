"""Loki 1.9.0, an input-only similarity test of the fixed highlight correction.

The mean, covariance and taper use seven training buildings in each fold.
Never fit on errors, responses, previously held-out scenes or external data.
"""

import argparse
from pathlib import Path

from loki import HERE, LABELS, MODELS, TARGETS, gain, losses, np, rnd
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_fit import folds, predictions, weights
from loki_fresh_samples import LOCK as COMPONENT_LOCK
from loki_fresh_samples import dataset, names
from loki_highlight import highlight_only
from loki_hybrid import expected_bounds

LOCK = "b2957bb3118085af3124610e70b4eeed4a9b08abe00c06675a77d30f098c531a"
PLAN = HERE / "loki-support-plan.json"


def config(base):
    data = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(data) == LOCK, "Changed support plan")
    log = base / PLAN.name
    if not log.exists():
        log.write_bytes(data)
    require(sha(log.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Support plan mismatch")
    return read(log)


def choose(x, order):
    cols = names("context")
    require(x.ndim == 2 and x.shape[1] == len(cols) and np.isfinite(x).all(), "Bad input features")
    labels = x[:, -len(LABELS) :]
    require(np.isin(labels, [0, 1]).all() and (labels.sum(axis=1) == 1).all(), "Expected one class")
    return x[:, [cols.index(col) for col in order]], np.argmax(labels, axis=1)


def moments(x, weight):
    p = weight / weight.sum()
    return p @ x, (p[:, None] * x).T @ x


def distance(x, center, precision):
    z = x - center
    return np.maximum(np.sum((z @ precision) * z, axis=1), 0)


def support_fit(data, plan):
    x, labels = choose(data["x"], plan["features"])
    require((np.array(LABELS)[labels] == data["label"]).all(), "Wrong input material")
    weight = weights(data)
    location, raw = moments(x, weight)
    scale = np.sqrt(np.maximum(np.diag(raw) - location**2, 1e-12))
    z = (x - location) / scale
    mu, raw = moments(z, weight)
    stamps = {}
    for index, material in enumerate(LABELS):
        use = labels == index
        if not use.any():
            continue
        n = len(set(data["scene"][use]))
        blend = n / (n + plan["priorScenes"])
        center, second = moments(z[use], weight[use])
        center = blend * center + (1 - blend) * mu
        second = blend * second + (1 - blend) * raw
        cov = second - np.outer(center, center) + plan["ridge"] * np.eye(len(center))
        precision = np.linalg.inv(cov)
        cut = np.percentile(distance(z[use], center, precision), plan["taper"])
        stamps[material] = {
            "uniqueScenes": n,
            "center": center.tolist(),
            "precision": precision.tolist(),
            "cut": cut.tolist(),
        }
    return {
        "protocol": LOCK,
        "version": plan["version"],
        "features": plan["features"],
        "location": location.tolist(),
        "scale": scale.tolist(),
        "classes": stamps,
    }


def trust(x, support):
    require(support["protocol"] == LOCK and support["version"] == "1.9.0", "Unknown support mapping")
    sub, labels = choose(x, support["features"])
    z = (sub - support["location"]) / support["scale"]
    out = np.zeros(len(x))
    for index, material in enumerate(LABELS):
        use = labels == index
        if not use.any() or material not in support["classes"]:
            continue
        profile = support["classes"][material]
        lo, hi = profile["cut"]
        if hi > lo:
            score = distance(z[use], profile["center"], profile["precision"])
            out[use] = np.clip((hi - score) / (hi - lo), 0, 1)
    require(np.isfinite(out).all(), "Bad support scores")
    return out


def adjust(old, updated, strength):
    require(strength.shape == (len(old),) and np.all((strength >= 0) & (strength <= 1)), "Bad trust")
    changed = old + strength[:, None, None] * (updated - old)
    # Preserve exact full and zero endpoints, including floating point round-off.
    changed[strength == 1] = updated[strength == 1]
    changed[strength == 0] = old[strength == 0]
    return highlight_only(old, changed)


def pooled(values, groups):
    return np.mean([values[groups == b].mean(axis=0) for b in sorted(set(groups))], axis=0)


def audit(d, old, new, strength, plan):
    other = [0, 1, 3, 4]
    out = adjust(old, new, strength)
    scores = np.stack([losses(d, est)[:, :, 2] for est in (old, new, out)], axis=1)
    building = d["building"]
    cfg = plan["gates"]
    require(TARGETS[2] == cfg["target"], "Wrong task")

    def subset(use):
        n = int(use.sum())
        if not n:
            return {"rows": 0, "buildings": 0}
        cols = building[use]
        values = pooled(scores[use], cols)
        return {
            "rows": n,
            "buildings": len(set(cols)),
            "mae": values[:, 0].round(6).tolist(),
            "pinball": values[:, 1].round(6).tolist(),
            "coverage": values[:, 2].round(6).tolist(),
            "maeGainPct": rnd(gain(values[2, 0], values[0, 0])),
            "maeGainVs18Pct": rnd(gain(values[2, 0], values[1, 0])),
            "pinballGainPct": rnd(gain(values[2, 1], values[0, 1])),
            "meanStrength": rnd(pooled(strength[use], cols)),
            "zeroRows": int((strength[use] == 0).sum()),
            "fullRows": int((strength[use] == 1).sum()),
        }

    all_scores = subset(np.ones(len(old), dtype=bool))
    by_building = {str(b): subset(building == b) for b in sorted(set(building))}
    by_material = {key: subset(d["label"] == key) for key in LABELS}
    supported = [
        r
        for r in by_material.values()
        if r["buildings"] >= cfg["minMaterialBuildings"] and r["rows"] >= cfg["minMaterialRows"]
    ]
    weak = strength < cfg["lowSupportWeight"]
    rare = subset(weak)
    tests = {
        "highlight": all_scores["maeGainPct"] >= cfg["minMaeGainPct"],
        "eachBuilding": min(r["maeGainPct"] for r in by_building.values()) >= cfg["minBuildingGainPct"],
        "material": bool(supported)
        and min(r["maeGainPct"] for r in supported) >= cfg["minSupportedMaterialGainPct"],
        "pinball": all_scores["pinballGainPct"] >= cfg["minPinballGainPct"],
        "usableFraction": bool(np.mean(strength > 0) >= cfg["minUsableFraction"]),
        "lowSupportSufficient": rare["rows"] >= cfg["minLowSupportRows"]
        and rare["buildings"] >= cfg["minLowSupportBuildingCount"],
        "lowSupportNoWorseThan18": rare.get("maeGainVs18Pct", -1e9) >= cfg["minLowSupportGainVs18Pct"],
        "unchangedOthers": np.array_equal(old[:, other], out[:, other]),
        "intervalsMonotone": bool(expected_bounds(out)),
    }
    return {
        "versions": ["1.2.0", "1.8.0", "1.9.0"],
        "all": all_scores,
        "belowHalf": rare,
        "atLeastHalf": subset(~weak),
        "supportedMaterials": len(supported),
        "byMaterial": by_material,
        "byBuilding": by_building,
        "gates": tests,
        "passed": all(tests.values()),
    }


def check_source(base):
    selection = read(base / "selection.json")
    final = read(base / "final.json")
    require(
        selection["protocol"] == final["protocol"] == COMPONENT_LOCK
        and final["candidate"] == digest(base / "candidate.json")
        and final["selection"] == digest(base / "selection.json")
        and selection["baselineDigest"] == digest(MODELS / "loki.json")
        and selection["chosen"]["version"] == "1.7.0"
        and selection["chosen"]["blend"] == 0.65,
        "Changed frozen model",
    )
    return final["candidate"]


def evaluate(base):
    plan = config(base)
    candidate = check_source(base)
    d = dataset(base)
    strength = np.full(len(d["x"]), np.nan)
    for _, train, val, idx in folds(d):
        model = support_fit(train, plan)
        strength[idx] = trust(val["x"], model)
    old, _ = predictions(base, d, "prior")
    neural, _ = predictions(base, d, "net-1.7.0")
    new = highlight_only(old, old + 0.65 * (neural - old))
    report = {
        "protocol": LOCK,
        "version": plan["version"],
        "network": candidate,
        "sameAsOriginalRun": candidate == plan["networkSha256"],
        "scope": "Training buildings only. Unsupervised similarity and fixed correction. Never deploy on this evidence.",
        "baseline": digest(MODELS / "loki.json"),
        **audit(d, old, new, strength, plan),
    }
    full = support_fit(d, plan)
    return full, report


def run(base):
    output = base / "support-report.json"
    weights_file = base / "support.json"
    require(not output.exists(), "Support audit already recorded")
    support, report = evaluate(base)
    if not weights_file.exists():
        write(weights_file, support)
    require(read(weights_file) == support, "Different support profile in working directory")
    report.update({"profile": digest(weights_file), "profileBytes": weights_file.stat().st_size})
    write(output, report)
    print("All", report["all"], "Low support", report["belowHalf"], "Gates", report["gates"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
