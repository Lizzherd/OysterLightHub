"""Paired CPU quantile learners with and without interior mask statistics.

These candidates reuse the existing double building holdouts and only
correct the original 1.8.0 highlight interval. The production model and all
previous test sets are kept separate.
"""

import argparse
from pathlib import Path

from loki import HERE, LABELS, Q, as_trees, gain, np, predict_tree, rnd
from loki_anchor import match_controls
from loki_fresh_data import digest, read, require, write
from loki_fresh_fit import folds, split_data, weights
from loki_fresh_samples import names
from loki_highlight_calibration import adjust_fraction, camera_table
from loki_highlight_calibration import config as previous_config
from loki_highlight_calibration import evaluate as calibration
from loki_highlight_mix import evaluate as paired
from loki_highlight_pairs import inner_predictions
from loki_highlight_support import adjust
from loki_hybrid import expected_bounds
from loki_mask_measure import LOCK, config, invariance, measurements
from loki_robust_fit import SUMMARY as SCALE_RESULT
from loki_robust_fit import config as scale_config
from loki_robust_fit import gates, metrics, patches, summarize

SUMMARY = HERE / "loki-mask.json"


def design(x, tree, net, extra, plan):
    cols = names("context")
    require(x.shape == (len(tree), len(cols)) and cols[27] == "logArea", "Changed light inputs")
    require(tree.shape == net.shape == (len(x), 3), "Incompatible quantiles")
    features = np.column_stack([x[:, :27], x[:, -len(LABELS) :], tree, net])
    if extra is not None:
        require(extra.shape == (len(x), len(plan["maskFeatures"])), "Missing mask features")
        features = np.column_stack([features, extra])
    require(np.isfinite(features).all(), "Non-finite input")
    return features


def residuals(x, target, w, query, plan):
    from sklearn.ensemble import HistGradientBoostingRegressor

    out = []
    worst = 0.0
    require(target.shape == (len(x), 3) and w.shape == (len(x),) and np.all(w > 0), "Bad observations")
    for i, q in enumerate(Q):
        reg = HistGradientBoostingRegressor(
            loss="absolute_error" if q == 0.5 else "quantile",
            quantile=None if q == 0.5 else q,
            **plan["regressor"],
        )
        reg.fit(x, target[:, i], sample_weight=w)
        portable = as_trees(reg)
        values = predict_tree(portable, query)
        drift = np.max(abs(reg.predict(query) - values))
        require(drift < 1e-5, "Tree export drift")
        worst = max(worst, float(drift))
        out.append(values)
    return np.column_stack(out), worst


def correction(ref, delta, plan):
    require(delta.shape == ref[:, 2].shape and np.isfinite(delta).all(), "Wrong residual shape")
    limit = plan["clip"]
    before = np.clip(ref[:, 2] + np.clip(delta, -limit, limit), 0, 255)
    crossings = np.any(np.diff(before, axis=1) < 0, axis=1)
    candidate = ref.copy()
    candidate[:, 2] = np.sort(before, axis=1)
    return candidate, {
        "rows": len(delta),
        "clippedRows": int(np.any(np.abs(delta) > limit, axis=1).sum()),
        "crossedRows": int(crossings.sum()),
        "crossedPct": rnd(crossings.mean() * 100),
        "changeP10P50P90": np.percentile(candidate[:, 2, 1] - ref[:, 2, 1], [10, 50, 90])
        .round(6)
        .tolist(),
    }


def compare(row):
    return {k: rnd(gain(row[k][4], row[k][3])) for k in ("mae", "pinball", "repeatSD")}


def interval(by_building, sp):
    a = np.asarray([b["mae"][3:] for b in by_building])
    picks = np.random.default_rng(sp["seed"]).integers(0, len(a), size=(sp["draws"], len(a)))
    sample = a[picks].mean(axis=1)
    return np.percentile(gain(sample[:, 1], sample[:, 0]), [2.5, 97.5]).round(6).tolist()


def screen(result, i, plan, sp):
    flags = gates(result, i, sp)["checks"]
    flags["crossings"] = result["corrections"][i - 3]["crossedPct"] < plan["crossingLimitPct"]
    flags["samePixels"] = result["maskInvariance"]
    if i == 4:
        evidence = result["gainOverMatchedPct"]
        flags.update(
            {
                "allVs116": evidence["all"]["mae"] >= plan["gainOverControlPct"],
                "focusVs116": evidence["ordinaryPlastic"]["mae"] >= plan["plasticGainOverControlPct"],
                "largeVs116": evidence["atLeast10"]["mae"] >= 0,
                "largePinballVs116": evidence["atLeast10"]["pinball"] >= 0,
                "pinballVs116": evidence["all"]["pinball"] >= 0,
                "repeatVs116": evidence["all"]["repeatSD"] >= 0,
                "pairedBootstrapVs116": evidence["maeGainCI95Pct"][0] > 0,
            }
        )
    return {"checks": flags, "passed": all(flags.values())}


def fit_pairs(base):
    plan = config(base)
    sp = scale_config(base)
    cp = previous_config(base)
    previous_result = read(SCALE_RESULT)
    require(
        previous_result["protocol"] == plan["previousLock"]
        and previous_result["versions"][:3] == plan["versions"][:3],
        "Incompatible scale study",
    )
    extra, inputs = measurements(base)
    matched = paired(base, return_diagnostics=True)
    previous, receipt = calibration(base, matched)
    artifact = base / "calibration.json"
    receipt.update({"profile": digest(artifact), "profileBytes": artifact.stat().st_size})
    require(
        previous == read(artifact) and receipt == read(base / "calibration-report.json"),
        "Changed comparison profile",
    )
    d, old, net, _, raw, _ = matched[2]
    fixed = sp["fixedFraction"]
    ref = adjust(old, net, np.full(len(old), fixed))
    calibrated = np.full(len(old), np.nan)
    delta = np.full((2, len(old), 3), np.nan)
    drift = np.zeros(2)
    count = 0
    for outer, _, val, idx in folds(d):
        rows, prior, model, _ = inner_predictions(base, d, outer)
        train = split_data(d, rows)
        require(
            np.array_equal(rows, np.flatnonzero(d["building"] != outer))
            and np.isnan(delta[:, idx]).all(),
            "Repeated outer assessment",
        )
        require(
            len(set(train["building"])) == 7 and not set(train["scene"]).intersection(val["scene"]),
            "Leaked camera",
        )
        table = camera_table(train["label"], train["scene"], train["building"], cp)
        calibrated[idx] = adjust_fraction(raw[idx], val["label"], table, fixed)
        inner = prior[:, 2] + fixed * (model[:, 2] - prior[:, 2])
        target = train["y"][:, 2, None] - inner
        w = weights(train)
        for i in range(2):
            x = design(train["x"], prior[:, 2], model[:, 2], extra[rows] if i else None, plan)
            query = design(val["x"], old[idx, 2], net[idx, 2], extra[idx] if i else None, plan)
            delta[i, idx], error = residuals(x, target, w, query, plan)
            drift[i] = max(drift[i], error)
            count += 3
            print("Fitted CPU quantile regressors", count, "of 48", flush=True)
    require(
        count == 48 and np.isfinite(calibrated).all() and np.isfinite(delta).all(),
        "Incomplete outer study",
    )
    require(int((calibrated != raw).sum()) == receipt["changedRows"], "Changed 1.11.0")
    estimates = [old, ref, adjust(old, net, calibrated)]
    stats = []
    for changes in delta:
        candidate, record = correction(ref, changes, plan)
        estimates.append(candidate)
        stats.append(record)
    details = {
        "measurements": {
            k: inputs[k] for k in ("images", "cameras", "patches", "observations", "columns")
        },
        "regressors": count,
        "maxPortableError": drift.round(12).tolist(),
        "corrections": stats,
        "maskInvariance": invariance(plan),
    }
    return d, net, extra, estimates, details


def comparison(d, estimates, sp):
    previous_result = read(SCALE_RESULT)
    old = estimates[0]
    p, ids = patches(d, sp)
    m = np.stack([metrics(d["y"][:, 2], e[:, 2], ids) for e in estimates], axis=1)
    focus = p["label"] == sp["focus"]
    area = p["area"]
    slices = {
        "under1": area < 1,
        "1toUnder10": (area >= 1) & (area < 10),
        "atLeast10": area >= 10,
        "atLeast25": area >= 25,
        "atLeast50": area >= 50,
    }
    other = [0, 1, 3, 4]
    result = {
        "aggregation": previous_result["aggregation"],
        "monotone": [bool(expected_bounds(e)) for e in estimates],
        "unchangedOthers": [np.array_equal(e[:, other], old[:, other]) for e in estimates],
        "all": summarize(p, m, np.ones(len(focus), bool), sp, True),
        "ordinaryPlastic": summarize(p, m, focus, sp, True),
        "byCoverage": {k: summarize(p, m, focus & v, sp, True) for k, v in slices.items()},
        "byMaterial": {k: summarize(p, m, p["label"] == k, sp) for k in LABELS},
        "byBuilding": [summarize(p, m, p["building"] == b, sp) for b in np.unique(p["building"])],
    }
    for key in ("all", "ordinaryPlastic", "byCoverage", "byMaterial"):
        match_controls(result[key], previous_result[key])
    for a, b in zip(result["byBuilding"], previous_result["byBuilding"], strict=True):
        match_controls(a, b)
    result["gainOverMatchedPct"] = {
        "all": compare(result["all"]),
        "ordinaryPlastic": compare(result["ordinaryPlastic"]),
        "atLeast10": compare(result["byCoverage"]["atLeast10"]),
        "maeGainCI95Pct": interval(result["byBuilding"], sp),
    }
    return result


def evaluate(base, matched=None):
    plan, sp = config(base), scale_config(base)
    d, _, _, estimates, details = fit_pairs(base) if matched is None else matched
    result = {
        "protocol": LOCK,
        "versions": plan["versions"],
        "scope": "Exploratory training-building comparison only. No former test or validation inputs, no automatic deployment. New features are calculated within the MIT masks.",
        **details,
        **comparison(d, estimates, sp),
    }
    result["screens"] = {plan["versions"][i]: screen(result, i, plan, sp) for i in (3, 4)}
    return result


def run(base, verify=False):
    result = evaluate(base)
    if verify:
        require(result == read(SUMMARY), "Packaged mask report differs")
        print("Interior mask comparison matches the packaged report")
    else:
        out = base / "mask-report.json"
        if out.exists():
            require(result == read(out), "Refusing to overwrite a different result")
        else:
            write(out, result)
    print(result["gainOverMatchedPct"])
    for section in (result["all"], result["ordinaryPlastic"], result["byCoverage"]["atLeast10"]):
        print(section["cameras"], section["maeGainVs18Pct"], section["repeatSD"])
    for version, status in result["screens"].items():
        print(version, [k for k, v in status["checks"].items() if not v])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.base, args.verify)
