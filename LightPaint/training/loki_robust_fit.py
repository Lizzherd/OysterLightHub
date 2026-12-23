"""Development-only comparison of support by material and apparent surface area.

Use only the eight original MIT training buildings and their paired prediction
caches. Read no external test result, image or validation measurement. The
prior mixer is reconstructed on CPU and checked against its recorded results.
Final production models, held-out results and existing receipts stay unchanged.
"""

import argparse
from pathlib import Path

from loki import HERE, LABELS, TARGETS, Q, gain, np, rnd
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_fit import folds, split_data
from loki_highlight_calibration import LOCK as PREVIOUS
from loki_highlight_calibration import adjust_fraction, camera_table, effective
from loki_highlight_calibration import config as previous_config
from loki_highlight_calibration import evaluate as calibration
from loki_highlight_mix import evaluate as paired
from loki_highlight_pairs import inner_predictions
from loki_highlight_support import adjust
from loki_hybrid import expected_bounds

LOCK = "6389728c74513a8ab5117a01e81f2d3f2ce18f924445a2af20f56d7db317b08e"
PLAN = HERE / "loki-robust-plan.json"
SUMMARY = HERE / "loki-robust.json"


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed scale study")
    if base is not None:
        local = base / PLAN.name
        if not local.exists():
            local.write_bytes(raw)
        require(
            sha(local.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different study in this workspace"
        )
    plan = read(PLAN)
    require(plan["previousLock"] == PREVIOUS and plan["target"] == TARGETS[2], "Incompatible study")
    return plan


def groups(keys):
    """Return an index per group, then the group id of each observation."""
    _, first, ids = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return first, ids.reshape(-1)


def mean_by(values, ids):
    require(len(values) == len(ids) > 0, "No grouped measurements")
    counts = np.bincount(ids)
    require((counts > 0).all(), "Sparse group indices")
    output = np.zeros((len(counts), *values.shape[1:]), float)
    np.add.at(output, ids, values)
    return output / counts.reshape((-1,) + (1,) * (values.ndim - 1))


def scale(geo, plan):
    area = geo[:, 6]
    require(np.isfinite(area).all() and ((0 < area) & (area <= 100)).all(), "Invalid material area")
    return np.searchsorted(plan["areaPercentCuts"], area, side="right")


def patches(d, plan):
    """Scenes, surfaces and source lights are nested, never independent rows."""
    first, camera = groups(d["scene"])
    require(np.array_equal(d["building"][first][camera], d["building"]), "Camera crossed buildings")
    _, label = groups(d["label"])
    keys = np.column_stack([camera, label, d["patch"]])
    idx, ids = groups(keys)
    require(
        len(np.unique(np.column_stack([keys, d["view"]]), axis=0)) == len(ids), "Duplicate source light"
    )
    require(np.all(np.isin(d["view"], range(5))) and np.bincount(ids).min() >= 2, "Wrong source grid")
    require(set(d["label"]) <= set(LABELS), "Unexpected material")
    for values in (d["y"][:, 2], d["geo"][:, 6]):
        require(
            np.isfinite(values).all() and np.array_equal(values[idx][ids], values),
            "Changed target or area",
        )
    return {
        "label": d["label"][idx],
        "building": d["building"][idx],
        "camera": camera[idx],
        "area": d["geo"][idx, 6],
        "scale": scale(d["geo"][idx], plan),
        "lights": np.bincount(ids),
    }, ids


def metrics(y, bands, ids):
    """MAE, three-quantile pinball, repeat SD, and interval coverage per patch."""
    require(bands.shape == (len(ids), 3) and np.isfinite(bands).all(), "Invalid highlight estimates")
    err = y[:, None] - bands
    mae = np.abs(err[:, 1])
    pin = np.maximum(err * Q, err * (np.array(Q) - 1)).mean(axis=1)
    center = mean_by(bands[:, 1], ids)[ids]
    repeat = (bands[:, 1] - center) ** 2
    covered = (err[:, 0] >= 0) & (err[:, 2] <= 0)
    grouped = mean_by(np.column_stack([mae, pin, repeat, covered]), ids)
    grouped[:, 2] = np.sqrt(grouped[:, 2])
    return grouped


def buildings(p, values, use):
    """Equal weight per selected patch in the camera and per camera in the building."""
    first, cameras = groups(p["camera"][use])
    homes = p["building"][use][first]
    _, where = groups(homes)
    return mean_by(mean_by(values[use], cameras), where), len(first), effective(np.bincount(where))


def enough(cameras, homes, plan):
    return cameras >= plan["minimumCameras"] and homes >= plan["minimumBuildings"]


def robust_choice(risk, cameras, plan):
    """Largest improvement minus one SE. The first grid entry keeps the baseline."""
    grid = plan["grid"]
    fixed = plan["fixedFraction"]
    require(
        grid[0] == fixed and risk.shape[1] == len(grid) and np.isfinite(risk).all(), "Invalid grid risk"
    )
    if not enough(cameras, len(risk), plan):
        return fixed
    diff = risk[:, :1] - risk
    lower = diff.mean(axis=0) - plan["uncertaintyPenalty"] * diff.std(axis=0, ddof=1) / len(risk) ** 0.5
    return grid[int(np.argmax(lower))]


def fit(d, old, net, plan):
    p, ids = patches(d, plan)
    errors = []
    for a in plan["grid"]:
        bands = old[:, 2] + a * (net[:, 2] - old[:, 2])
        loss = metrics(d["y"][:, 2], bands, ids)
        errors.append(loss[:, 0] + plan["pinballCost"] * loss[:, 1] + plan["repeatCost"] * loss[:, 2])
    risk = np.column_stack(errors)
    whole = camera_table(d["label"], d["scene"], d["building"], plan)
    result = {}
    for label in LABELS:
        for k in range(len(plan["areaPercentCuts"]) + 1):
            use = (p["label"] == label) & (p["scale"] == k)
            if not use.any():
                continue
            totals, cameras, n = buildings(p, risk, use)
            taper = min(whole[label]["support"], (n / plan["fullSupport"]) ** 0.5)
            result[label, k] = (taper, robust_choice(totals, cameras, plan))
    return result


def fractions(table, raw, labels, bins, plan):
    """Use observable inputs only. No held-out spacings, residuals or target access."""
    center = plan["fixedFraction"]
    require(raw.shape == labels.shape == bins.shape and ((raw >= 0) & (raw <= 1)).all(), "Bad source mix")
    pairs = np.array([table.get(k, (0, center)) for k in zip(labels, bins, strict=True)])
    require(((pairs >= 0) & (pairs <= 1)).all(), "Bad support table")
    support, a = pairs.T
    return tuple(np.where(support == 1, v, center + support * (v - center)) for v in (raw, a))


def summarize(p, m, use, plan, details=False):
    totals, cameras, n = buildings(p, m, use)
    avg = totals.mean(axis=0)
    result = {
        "rows": int(p["lights"][use].sum()),
        "patches": int(use.sum()),
        "cameras": cameras,
        "effectiveCameras": rnd(n),
        "buildings": len(totals),
        "sufficient": enough(cameras, len(totals), plan),
        "mae": avg[:, 0].round(6).tolist(),
        "pinball": avg[:, 1].round(6).tolist(),
        "repeatSD": avg[:, 2].round(6).tolist(),
        "coverage": avg[:, 3].round(6).tolist(),
    }
    if details:
        result["patchRepeatP90"] = np.percentile(m[use, :, 2], 90, axis=0).round(6).tolist()
        result["positiveBuildingsVs18"] = (totals[:, :, 0] < totals[:, 1:2, 0]).sum(axis=0).tolist()
        sample = np.random.default_rng(plan["seed"]).integers(
            0, len(totals), size=(plan["draws"], len(totals))
        )
        draw = totals[sample, :, 0].mean(axis=1)
        gains = gain(draw, draw[:, 1:2])
        result["maeGainVs18CI95Pct"] = np.percentile(gains, [2.5, 97.5], axis=0).T.round(6).tolist()
        result["maeGainVs18Pct"] = gain(avg[:, 0], avg[1, 0]).round(6).tolist()
        result["maeGainVs111Pct"] = gain(avg[:, 0], avg[2, 0]).round(6).tolist()
    return result


def gates(result, index, plan):
    primary = plan["gatesAgainst18"]
    previous = plan["gatesAgainst111"]
    floor = -primary["commonMaterialMaxMaeRegressionPct"]
    low, high = primary["coverage"]
    total = result["all"]
    plastic = result["ordinaryPlastic"]
    large = result["byCoverage"]["atLeast10"]
    common = [s for s in result["byMaterial"].values() if s["sufficient"]]

    def delta(v, metric="mae", ref=1):
        return float(gain(v[metric][index], v[metric][ref]))

    checks = {
        "sufficient": plastic["sufficient"] and large["sufficient"],
        "overallMAE": delta(total) >= -primary["overallMaxMaeRegressionPct"],
        "overallPinball": delta(total, "pinball") >= -primary["overallMaxPinballRegressionPct"],
        "overallRepeat": delta(total, "repeatSD") >= -primary["overallMaxRepeatSdRegressionPct"],
        "overallCoverage": low <= total["coverage"][index] <= high,
        "focusMAE": delta(plastic) >= primary["focusMinimumMaeGainPct"],
        "focusBuildings": plastic["positiveBuildingsVs18"][index] >= primary["focusMinPositiveBuildings"],
        "focusPinball": delta(plastic, "pinball") >= primary["focusMinimumPinballGainPct"],
        "focusRepeat": delta(plastic, "repeatSD") >= -primary["focusMaxRepeatSdRegressionPct"],
        "focusBootstrap": plastic["maeGainVs18CI95Pct"][index][0]
        >= primary["focusLowerPairedBootstrap95Pct"],
        "largeMAE": delta(large) >= primary["largeMinimumMaeGainPct"],
        "largePinball": delta(large, "pinball") >= primary["largeMinimumPinballGainPct"],
        "largeRepeat": delta(large, "repeatSD") >= -primary["largeMaxRepeatSdRegressionPct"],
        "materialFloor": bool(common) and min(delta(v) for v in common) >= floor,
        "overallVs111": delta(total, ref=2) >= -previous["overallMaxMaeRegressionPct"],
        "focusVs111": delta(plastic, ref=2) >= -previous["focusMaxMaeRegressionPct"],
        "largeVs111": delta(large, ref=2) >= -previous["largeMaxMaeRegressionPct"],
        "monotone": result["monotone"][index],
        "unchangedOthers": result["unchangedOthers"][index],
    }
    return {"checks": checks, "passed": all(checks.values())}


def evaluate(base):
    plan = config(base)
    cp = previous_config(base)
    matched = paired(base, return_diagnostics=True)
    previous, receipt = calibration(base, matched)
    artifact = base / "calibration.json"
    receipt.update({"profile": digest(artifact), "profileBytes": artifact.stat().st_size})
    require(
        previous == read(artifact) and receipt == read(base / "calibration-report.json"),
        "Changed 1.11.0 reference",
    )
    d, old, net, _, raw, _ = matched[2]
    p, ids = patches(d, plan)
    center = plan["fixedFraction"]
    weights = np.full((5, len(old)), np.nan)
    weights[0] = 0
    weights[1] = center
    done = np.zeros(len(old), bool)
    for outer, _, val, idx in folds(d):
        rows, prior, model, _ = inner_predictions(base, d, outer)
        train = split_data(d, rows)
        require(
            not done[idx].any() and np.array_equal(rows, np.flatnonzero(d["building"] != outer)),
            "Bad partition",
        )
        require(
            len(set(train["building"])) == 7 and not set(train["scene"]).intersection(val["scene"]),
            "Leaked camera",
        )
        table = camera_table(train["label"], train["scene"], train["building"], cp)
        weights[2, idx] = adjust_fraction(raw[idx], val["label"], table, center)
        cells = fit(train, prior, model, plan)
        a, b = fractions(cells, raw[idx], val["label"], scale(val["geo"], plan), plan)
        weights[3, idx], weights[4, idx] = a, b
        done[idx] = True
    require(done.all() and np.isfinite(weights).all(), "Unassigned data")
    require((weights[2] != raw).sum() == receipt["changedRows"], "Changed control")
    require(
        np.allclose(mean_by(weights[4], ids)[ids], weights[4], rtol=0, atol=1e-15),
        "Repeat weight mismatch",
    )
    scores, monotone, preserved = [], [], []
    for a in weights:
        pred = adjust(old, net, a)
        monotone.append(bool(expected_bounds(pred)))
        preserved.append(bool(np.array_equal(old[:, [0, 1, 3, 4]], pred[:, [0, 1, 3, 4]])))
        scores.append(metrics(d["y"][:, 2], pred[:, 2], ids))
    m = np.stack(scores, axis=1)
    focus = p["label"] == plan["focus"]
    area = p["area"]
    bands = {
        "under1": area < 1,
        "1toUnder10": (1 <= area) & (area < 10),
        "atLeast10": area >= 10,
        "atLeast25": area >= 25,
        "atLeast50": area >= 50,
    }
    result = {
        "protocol": LOCK,
        "versions": plan["versions"],
        "previous": digest(base / "calibration-report.json"),
        "scope": "Exploratory, reused training buildings only. Paired predictions recombined on CPU. No external scoring, no final fit, no release.",
        "aggregation": "Equal buildings, then cameras, then patches, then source lights. Repeat SD is the population deviation of median predictions over the same patch. Patch P90 unweighted. Positive gains are lower errors. Gates use printed metrics. Bootstrap resamples paired building means.",
        "monotone": monotone,
        "unchangedOthers": preserved,
        "all": summarize(p, m, np.ones(len(focus), bool), plan, True),
        "ordinaryPlastic": summarize(p, m, focus, plan, True),
        "byCoverage": {k: summarize(p, m, focus & mask, plan, True) for k, mask in bands.items()},
        "byMaterial": {k: summarize(p, m, p["label"] == k, plan) for k in LABELS},
        "byBuilding": [summarize(p, m, p["building"] == b, plan) for b in np.unique(p["building"])],
    }
    result["screens"] = {plan["versions"][i]: gates(result, i, plan) for i in [3, 4]}
    return result


def run(base, verify=False):
    result = evaluate(base)
    if verify:
        require(result == read(SUMMARY), "Development report differs from the packaged one")
        print("Scale study matches the packaged summary")
    else:
        output = base / "robust-report.json"
        if output.exists():
            require(result == read(output), "Refusing to overwrite a different development result")
        else:
            write(output, result)
    print("All", result["all"]["maeGainVs18Pct"])
    print("Plastic", result["ordinaryPlastic"]["maeGainVs18Pct"])
    print("Large plastic", result["byCoverage"]["atLeast10"]["maeGainVs18Pct"])
    for version, screen in result["screens"].items():
        print(version, "failed", [k for k, ok in screen["checks"].items() if not ok])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument(
        "--verify", action="store_true", help="Check equality with the published development summary"
    )
    args = parser.parse_args()
    run(args.base, args.verify)
