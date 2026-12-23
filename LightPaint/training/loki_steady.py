"""Train a single-source correction using the other source lights at training time.

The auxiliary target is a difference between cross-fitted estimates for the
same physical patch. Both the historical scorecards and held-out responses
stay separate from the auxiliary training objective.
"""

import argparse
from pathlib import Path

from loki import HERE, as_trees, gain, np, predict_tree, rnd
from loki_fresh_data import read, require, sha, write
from loki_fresh_fit import folds, split_data, weights
from loki_highlight_pairs import inner_predictions
from loki_mask_fit import SUMMARY as PREVIOUS_RESULT
from loki_mask_fit import comparison, design, fit_pairs
from loki_mask_fit import evaluate as matched_study
from loki_mask_fit import screen as previous_screen
from loki_mask_measure import LOCK as PREVIOUS_LOCK
from loki_mask_measure import config as previous_config
from loki_robust_fit import LOCK as SCALE_LOCK
from loki_robust_fit import config as scale_config
from loki_robust_fit import groups

LOCK = "1a3d090c0389ef191140732eab035c2dc4d3e3513e653ca96c424c1452353223"
PLAN = HERE / "loki-steady-plan.json"
SUMMARY = HERE / "loki-steady.json"


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed repeat study")
    if base is not None:
        path = base / PLAN.name
        if not path.exists():
            path.write_bytes(raw)
        require(sha(path.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different study")
    plan = read(PLAN)
    require(
        plan["previousLock"] == PREVIOUS_LOCK and plan["scaleLock"] == SCALE_LOCK, "Changed mask study"
    )
    return plan


def repeat_target(scene, label, patch, view, median):
    """Mean of every *other* source for that patch minus this source."""
    _, camera = groups(scene)
    _, material = groups(label)
    keys = np.column_stack([camera, material, patch])
    _, ids = groups(keys)
    obs = np.column_stack([keys, view])
    counts = np.bincount(ids)
    require(len(np.unique(obs, axis=0)) == len(obs) and np.isin(view, range(5)).all(), "Duplicate source")
    require(
        (counts >= 2).all() and np.isfinite(median).all() and median.shape == (len(ids),),
        "Missing repeats",
    )
    totals = np.bincount(ids, weights=median)
    delta = (totals[ids] - median) / (counts[ids] - 1) - median
    require(np.allclose(np.bincount(ids, weights=delta), 0, atol=1e-9, rtol=0), "Biased repeat labels")
    return delta


def learner(x, y, w, query, cp):
    from sklearn.ensemble import HistGradientBoostingRegressor

    reg = HistGradientBoostingRegressor(loss="squared_error", **cp["regressor"])
    reg.fit(x, y, sample_weight=w)
    model = as_trees(reg)
    values = predict_tree(model, query)
    drift = np.max(np.abs(reg.predict(query) - values))
    require(drift < 1e-5, "Stability export drift")
    return values, float(drift)


def correct(source, predicted, plan):
    weight = plan["lambda"] / (1 + plan["lambda"])
    limit = plan["shiftLimit"]
    raw = weight * predicted
    require(np.isfinite(raw).all() and raw.shape == (len(source),), "Missing adjustment")
    shift = np.clip(raw, -limit, limit)
    output = source.copy()
    output[:, 2] = np.clip(source[:, 2] + shift[:, None], 0, 255)
    extra_crossings = int((np.diff(output[:, 2], axis=1) < 0).any(axis=1).sum())
    return output, {
        "clipped": int((np.abs(raw) > limit).sum()),
        "crossed": extra_crossings,
        "meanAbsoluteShift": rnd(np.abs(shift).mean()),
        "shiftP10P50P90": np.percentile(shift, [10, 50, 90]).round(6).tolist(),
    }


def gains(result, reference, index):
    def scores(new, old):
        return {k: rnd(gain(new[k][index], old[k][index])) for k in ("mae", "pinball", "repeatSD")}

    return {
        "all": scores(result["all"], reference["all"]),
        "ordinaryPlastic": scores(result["ordinaryPlastic"], reference["ordinaryPlastic"]),
        "atLeast10": scores(result["byCoverage"]["atLeast10"], reference["byCoverage"]["atLeast10"]),
    }


def screen(result, i, plan, sp, cp):
    checks = previous_screen(result, i, cp, sp)["checks"]
    metrics = result["vsUnadjustedPct"][i - 3]
    for name, delta in metrics.items():
        checks[f"{name}RepeatGain"] = delta["repeatSD"] >= plan["repeatGainPct"]
        checks[f"{name}MaeCost"] = delta["mae"] >= -plan["maxMaeCostPct"]
        checks[f"{name}PinballCost"] = delta["pinball"] >= -plan["maxPinballCostPct"]
    checks["newCrossings"] = result["repeatAdjustments"][i - 3]["crossed"] == 0
    checks["export"] = max(result["maxPortableError"] + result["maxRepeatExportError"]) < 1e-5
    return {"checks": checks, "passed": all(checks.values())}


def evaluate(base):
    cp, plan, sp = previous_config(base), config(base), scale_config(base)
    matched = fit_pairs(base)
    frozen = matched_study(base, matched)
    require(frozen == read(PREVIOUS_RESULT), "Matched 1.16.0/1.17.0 study differs")
    d, net, extra, estimates, details = matched
    old = estimates[0]
    predicted = np.full((2, len(old)), np.nan)
    errors = np.zeros(2)
    fixed = sp["fixedFraction"]
    for outer, _, val, idx in folds(d):
        rows, prior, nn, _ = inner_predictions(base, d, outer)
        # Labels for this step are derived only from other input predictions.
        train = split_data({k: d[k] for k in ("x", "building", "scene", "label", "patch", "view")}, rows)
        require(
            np.array_equal(rows, np.flatnonzero(d["building"] != outer))
            and np.isnan(predicted[:, idx]).all(),
            "Overlapping outer assessments",
        )
        require(
            len(set(train["building"])) == 7 and not set(train["scene"]).intersection(val["scene"]),
            "Camera leak",
        )
        median = prior[:, 2, 1] + fixed * (nn[:, 2, 1] - prior[:, 2, 1])
        y = repeat_target(train["scene"], train["label"], train["patch"], train["view"], median)
        w = weights(train)
        for i in (0, 1):
            x = design(train["x"], prior[:, 2], nn[:, 2], extra[rows] if i else None, cp)
            query = design(val["x"], old[idx, 2], net[idx, 2], extra[idx] if i else None, cp)
            predicted[i, idx], drift = learner(x, y, w, query, cp)
            errors[i] = max(errors[i], drift)
    require(np.isfinite(predicted).all(), "Unassigned folds")
    adjusted = estimates[:3]
    extra_stats = []
    for source, change in zip(estimates[3:], predicted, strict=True):
        out, stats = correct(source, change, plan)
        adjusted.append(out)
        extra_stats.append(stats)
    result = {
        "protocol": LOCK,
        "versions": plan["versions"],
        "scope": "Eight original training buildings only. Six-building inner references, seven-building predictors and one held-out training building per fold. No external evaluation or production changes.",
        "controlVersions": cp["versions"][3:],
        "matchedReferenceExact": True,
        **details,
        "repeatRegressors": 16,
        "repeatAdjustments": extra_stats,
        "maxRepeatExportError": errors.round(12).tolist(),
        **comparison(d, adjusted, sp),
    }
    result["vsUnadjustedPct"] = [gains(result, frozen, i) for i in (3, 4)]
    result["screens"] = {plan["versions"][i]: screen(result, i, plan, sp, cp) for i in (3, 4)}
    return result


def run(base, verify=False):
    result = evaluate(base)
    if verify:
        require(result == read(SUMMARY), "Packaged repeat report differs")
        print("Repeated-source comparison matches the packaged report")
    else:
        out = base / "steady-report.json"
        if out.exists():
            require(result == read(out), "Refusing to overwrite a different result")
        else:
            write(out, result)
    print(result["gainOverMatchedPct"])
    print(result["vsUnadjustedPct"])
    for version, status in result["screens"].items():
        print(version, [k for k, v in status["checks"].items() if not v])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.base, args.verify)
