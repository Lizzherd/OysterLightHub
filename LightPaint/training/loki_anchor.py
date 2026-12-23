"""Small overview-only corrections for the 1.8.0 highlight estimate.

Eight training-building folds. Reuse out-of-building base estimates, preserving
the previous industrial, real-room and validation results. The stability term
is a training loss only. No repeats or target values are needed at prediction.
"""

import argparse
from pathlib import Path

from loki import HERE, LABELS, Q, gain, np
from loki_framing import LOCK as FRAMING_LOCK
from loki_framing import config as framing_config
from loki_framing import observations, source_index
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_fit import folds, split_data, weights
from loki_fresh_samples import names
from loki_highlight_calibration import adjust_fraction, camera_table
from loki_highlight_calibration import config as previous_config
from loki_highlight_calibration import evaluate as calibration
from loki_highlight_mix import evaluate as paired
from loki_highlight_pairs import inner_predictions
from loki_highlight_support import adjust
from loki_hybrid import expected_bounds
from loki_robust_fit import LOCK as SCALE_LOCK
from loki_robust_fit import SUMMARY as SCALE_RESULT
from loki_robust_fit import (
    buildings,
    gates,
    groups,
    mean_by,
    metrics,
    patches,
    summarize,
)
from loki_robust_fit import config as scale_config

LOCK = "7d6f6d57fd3138dd17322e5178eb7685fddf6a48e40b46dc7cb27ab99910b2af"
PLAN = HERE / "loki-anchor-plan.json"
SUMMARY = HERE / "loki-anchor.json"


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed overview study")
    if base is not None:
        dest = base / PLAN.name
        if not dest.exists():
            dest.write_bytes(raw)
        require(sha(dest.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different overview study")
    plan = read(PLAN)
    require(
        plan["previousLock"] == SCALE_LOCK and plan["framingLock"] == FRAMING_LOCK, "Changed reference"
    )
    return plan


def inputs(x, plan):
    cols = names("context")
    require(x.ndim == 2 and x.shape[1] == len(cols) and cols[27] == "logArea", "Bad scene feature layout")
    base = x[:, :27]
    onehot = x[:, -len(LABELS) :]
    require(np.isin(onehot, [0, 1]).all() and (onehot.sum(axis=1) == 1).all(), "Expected one material")
    q05, q50, q95, p10, p50, p90 = base[:, [0, 2, 4, 6, 7, 8]].T
    b, d, m = p90 - p50, p50 - p10, p50 - q50
    s = q95 - q05
    require(
        ((s >= 25) & (q50 >= 15) & (q50 <= 250) & (b >= 0) & (d >= 0) & (p10 >= 0) & (p90 <= 255)).all(),
        "Invalid exposure",
    )
    derived = np.column_stack(
        [
            np.log1p(b),
            np.log1p(d),
            np.log1p(s),
            b / s,
            d / s,
            m / s,
            (b - d) / (b + d + 10),
            (q95 + q05 - 2 * q50) / s,
            b / (260 - p50),
            d / (p50 + 5),
            np.maximum(p90 - 240, 0),
            np.maximum(15 - p10, 0),
            b * m / 255,
            d * m / 255,
            b * s / 255,
            d * s / 255,
            np.abs(m) * s / 255,
            m * m / 255,
        ]
    )
    result = np.column_stack([base, derived, onehot])
    require(
        np.isfinite(result).all() and derived.shape[1] == len(plan["derived"]), "Invalid overview vector"
    )
    return result


def normalize(values, model):
    clip = model["clip"]
    z = np.clip((values - model["center"]) / model["scale"], -clip, clip)
    return np.column_stack([z, np.ones(len(values))])


def centered(values, ids, counts):
    return values - (np.bincount(ids, weights=values) / counts)[ids]


def objective(beta, z, residual, median, w, ids, counts, stability, plan):
    offset = z @ beta
    e = residual - offset[:, None]
    delta = plan["delta"]
    scale = np.sqrt(e * e + delta**2)
    q = np.asarray(Q) - 0.5
    costs = w[:, None] * np.array([0.25, 0.5, 0.25])
    loss = ((0.5 * (scale - delta) + q * e) * costs).sum() + plan["ridge"] * (beta @ beta)
    gradient = -np.sum((0.5 * e / scale + q) * costs, axis=1)
    if stability:
        u = centered(median + offset, ids, counts)
        spread = np.sqrt(u * u + delta**2)
        loss += 0.5 * stability * np.sum(w * (spread - delta))
        gradient += centered(0.5 * stability * w * u / spread, ids, counts)
    return float(loss), z.T @ gradient + 2 * plan["ridge"] * beta


def fit(train, base, plan, scale_plan):
    from scipy.optimize import minimize

    x = inputs(train["x"], plan)
    mu, sd = x.mean(axis=0), np.maximum(x.std(axis=0), plan["scaleFloor"])
    mu[-len(LABELS) :] = 0
    sd[-len(LABELS) :] = 0.5
    spec = {"clip": plan["clip"], "center": mu.tolist(), "scale": sd.tolist()}
    z = normalize(x, spec)
    p, ids = patches(train, scale_plan)
    residual = train["y"][:, 2, None] - base
    w = weights(train) / len(z)
    models = []
    for stability in plan["stability"]:
        opt = minimize(
            objective,
            np.zeros(z.shape[1]),
            method="L-BFGS-B",
            jac=True,
            args=(z, residual, base[:, 1], w, ids, p["lights"], stability, plan),
            options={"ftol": plan["tolerance"], "maxiter": plan["iterations"]},
        )
        require(opt.success and np.isfinite(opt.x).all(), "Failed overview fit")
        models.append({**spec, "coef": opt.x.tolist(), "iterations": int(opt.nit)})
    return models


def shift(x, model, plan):
    raw = normalize(inputs(x, plan), model) @ model["coef"]
    require(np.isfinite(raw).all(), "Invalid overview shift")
    limit = plan["shiftLimit"]
    return np.clip(raw, -limit, limit), int((np.abs(raw) > limit).sum())


def crop_test(base, d, models, plan):
    pre = framing_config(base)
    subset, token = source_index(base, pre)
    cached = observations(base, None, subset, token, pre)
    shared = np.all(cached["state"] == 3, axis=1)
    require(np.array_equal(d["x"][d["label"] == pre["material"]], subset["x"]), "Wrong crop sources")
    home = subset["building"][shared]
    _, camera = groups(subset["scene"][shared])
    first, ids = groups(np.column_stack([camera, subset["patch"][shared]]))
    p = {"camera": camera[first], "building": home[first]}
    result = []
    for k, crop in enumerate(pre["crops"]):
        records = cached["records"][shared, k]
        require(np.array_equal(records[:, 0], subset["x"][shared]), "Invalid crop observations")
        values = np.full((len(records), 2, 2), np.nan)
        for b, pair in models.items():
            mask = home == b
            for i, model in enumerate(pair):
                original, _ = shift(records[mask, 0], model, plan)
                keep, _ = shift(records[mask, 2], model, plan)
                lost, _ = shift(records[mask, 3], model, plan)
                values[mask, i] = np.column_stack([np.abs(keep - original), np.abs(lost - original)])
        require(np.isfinite(values).all(), "Bad crop comparison")
        cells = mean_by(values, ids)
        totals, n, _ = buildings(p, cells, np.ones(len(first), bool))
        result.append(
            {
                "window": crop,
                "observations": int(shared.sum()),
                "patches": len(first),
                "cameras": n,
                "meanPreserved": totals.mean(axis=0)[:, 0].round(6).tolist(),
                "meanDiscarded": totals.mean(axis=0)[:, 1].round(6).tolist(),
                "exactPreservation": (values[:, :, 0] == 0).all(axis=0).tolist(),
            }
        )
    return result


def match_controls(current, reference):
    for k, v in reference.items():
        if isinstance(v, dict):
            match_controls(current[k], v)
        elif isinstance(v, list):
            require(current[k][:3] == v[:3], "Changed control column")
        else:
            require(current[k] == v, "Changed control count")


def screen(result, index, plan, scale_plan):
    checks = gates(result, index, scale_plan)["checks"]
    checks["preservedScene"] = all(row["exactPreservation"][index - 3] for row in result["framing"])
    if index == 4:
        total = result["all"]
        focus = result["ordinaryPlastic"]

        def delta(v):
            return float(gain(v[4], v[3]))

        limit = -plan["stabilityMaxMaeRegressionPct"]
        checks["repeatVs114"] = delta(total["repeatSD"]) >= plan["stabilityMinGainPct"]
        checks["maeVs114"] = delta(total["mae"]) >= limit
        checks["focusVs114"] = delta(focus["mae"]) >= limit
    return {"checks": checks, "passed": all(checks.values())}


def evaluate(base):
    plan = config(base)
    sp = scale_config(base)
    cp = previous_config(base)
    previous_result = read(SCALE_RESULT)
    require(
        previous_result["protocol"] == SCALE_LOCK
        and previous_result["versions"][:3] == plan["versions"][:3],
        "Changed scale comparison",
    )
    matched = paired(base, return_diagnostics=True)
    previous, receipt = calibration(base, matched)
    artifact = base / "calibration.json"
    receipt.update({"profile": digest(artifact), "profileBytes": artifact.stat().st_size})
    require(
        previous == read(artifact) and receipt == read(base / "calibration-report.json"),
        "Changed reference coefficients",
    )
    d, old, net, _, raw, _ = matched[2]
    p, ids = patches(d, sp)
    fixed = sp["fixedFraction"]
    ref = adjust(old, net, np.full(len(old), fixed))
    calibrated = np.full(len(old), np.nan)
    correction = np.full((2, len(old)), np.nan)
    clipped = np.zeros(2, int)
    models = {}
    for outer, _, val, idx in folds(d):
        rows, prior, model, _ = inner_predictions(base, d, outer)
        train = split_data(d, rows)
        require(
            np.array_equal(rows, np.flatnonzero(d["building"] != outer)) and outer not in models,
            "Changed fold",
        )
        require(
            len(set(train["building"])) == 7 and not set(train["scene"]).intersection(val["scene"]),
            "Leaked camera",
        )
        table = camera_table(train["label"], train["scene"], train["building"], cp)
        calibrated[idx] = adjust_fraction(raw[idx], val["label"], table, fixed)
        inner = prior[:, 2] + fixed * (model[:, 2] - prior[:, 2])
        models[outer] = fit(train, inner, plan, sp)
        for i, learner in enumerate(models[outer]):
            delta, n = shift(val["x"], learner, plan)
            correction[i, idx] = delta
            clipped[i] += n
        print("CPU estimates", len(models), [m["iterations"] for m in models[outer]], flush=True)
    require(np.isfinite(correction).all() and np.isfinite(calibrated).all(), "Missing outer observations")
    require(np.sum(calibrated != raw) == receipt["changedRows"], "Different 1.11.0")
    estimates = [old, ref, adjust(old, net, calibrated)]
    for delta in correction:
        candidate = ref.copy()
        candidate[:, 2] = np.clip(candidate[:, 2] + delta[:, None], 0, 255)
        estimates.append(candidate)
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
        "protocol": LOCK,
        "versions": plan["versions"],
        "scope": "Exploratory repeated training folds only. No external or validation scores. No profile selected.",
        "aggregation": previous_result["aggregation"],
        "coefficients": len(models[next(iter(models))][0]["coef"]),
        "iterations": [[v["iterations"] for v in pair] for pair in models.values()],
        "clippedRows": clipped.tolist(),
        "shiftP10P50P90": np.percentile(correction, [10, 50, 90], axis=1).T.round(6).tolist(),
        "framingScope": "Last two columns only. Shift learned on seven other training buildings. Compares the new offset, not the 1.8.0 model underneath.",
        "framing": crop_test(base, d, models, plan),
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
    result["screens"] = {plan["versions"][i]: screen(result, i, plan, sp) for i in (3, 4)}
    return result


def run(base, verify=False):
    result = evaluate(base)
    if verify:
        require(result == read(SUMMARY), "Packaged scene correction report differs")
        print("Scene correction matches the packaged report")
    else:
        out = base / "anchor-report.json"
        if out.exists():
            require(result == read(out), "Refusing to overwrite a different result")
        else:
            write(out, result)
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
