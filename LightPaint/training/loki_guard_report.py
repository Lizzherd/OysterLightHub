"""Compare cross-fitted full-region switches once on two development panels.

The table reports absolute shifts, changed-only behavior, clean outliers,
and matched gains and harms. No independent-scene claim or deployment.
"""

import argparse
from pathlib import Path

import numpy as np
from loki import HERE, LABELS, MODELS, rnd
from loki_fresh_data import read, require, write
from loki_guard_collect import EXPECTED, ready, shifted_rows
from loki_guard_fit import LOCK, config, decide, folds, locked, signals, subset
from loki_sampling_collect import FIT, allowed
from loki_sampling_collect import config as layout
from loki_sampling_fit import balanced, rows, sample
from loki_sampling_report import bands, metrics, summary

SUMMARY = HERE / "loki-guard.json"
LEVELS = [4, 8, 16, 32]


def reference(base, d):
    plan = layout(base)
    y = np.full(len(d["level"]), np.nan)
    require(set(d["building"]) == set(FIT), "Foreign evaluation group")
    for b in FIT:
        t = allowed(base, b, plan, ["label", "p", "y"])
        hit = d["building"] == b
        i = d["record"][hit]
        require(
            np.array_equal(t["label"][i], d["label"][hit]) and np.array_equal(t["p"][i], d["clean"][hit]),
            "Wrong reference",
        )
        y[hit] = t["y"][i, 2]
    require(np.isfinite(y).all() and y.min() >= 0 and y.max() <= 255, "Reference out of range")
    return y


def measures(data, tree, bank, plan, target):
    pure = bands(data, data["clean"], tree)
    full = bands(data, data["whole"], tree)
    selected = bands(data, data["selected"], tree)
    x = signals(data, full, selected)
    switches = plan["versions"][-2:]
    estimates = {version: np.full_like(data["whole"], np.nan) for version in plan["versions"][2:]}
    for leave, held in folds(data):
        d = subset(data, held)
        estimators = bank["folds"][leave]["models"]
        for version, values in estimates.items():
            fitted = estimators[version]
            if version in switches:
                result = decide(d, x[held], fitted)
                same = np.all(result == d["whole"], axis=1) | np.all(result == d["selected"], axis=1)
                require(np.all(same), "Partial update in a binary policy")
            else:
                result = sample(d, fitted)
            values[held] = result
    inputs = {"whole": data["whole"], "intersection": data["selected"], **estimates}
    result = {}
    for name, q in inputs.items():
        require(np.isfinite(q).all(), "Missing held-out prediction")
        changed = np.any(q != data["whole"], axis=1)
        require(not np.any(changed & ~data["eligible"]), "Missing support changed")
        value = full if name == "whole" else selected if name == "intersection" else bands(data, q, tree)
        result[name] = changed, metrics(q, data["clean"], value, pure, target)
    return result


def counts(series):
    return {str(limit): int(np.sum(series >= limit)) for limit in LEVELS}


def weighted_percentile(values, w, p):
    order = np.argsort(values, kind="stable")
    j = np.searchsorted(w[order].cumsum(), p)
    return rnd(values[order[min(j, len(order) - 1)]])


def tails(values, w, moved):
    result = {
        "mean": rnd(w @ values),
        "meanWhenChanged": rnd((w[moved] @ values[moved]) / np.sum(w[moved])) if moved.any() else None,
        "p95": weighted_percentile(values, w, 0.95),
        "p99": weighted_percentile(values, w, 0.99),
        "max": rnd(np.max(values)),
        "atLeast": counts(values),
    }
    return result


def clean_risk(d, values, idx):
    out = {}
    w = balanced(d, idx)
    for v, (change, m) in values.items():
        cases = change[idx]
        shifts = m[idx, :2]
        worst = shifts.max(axis=1)
        top = np.argsort(-worst, kind="stable")[:3]
        out[v] = {
            "source": tails(shifts[:, 0], w, cases),
            "drift": tails(shifts[:, 1], w, cases),
            "either": tails(worst, w, cases),
            "severeExamples": [
                {
                    "material": str(d["label"][idx[i]]),
                    "sourceError": rnd(shifts[i, 0]),
                    "predictionDrift": rnd(shifts[i, 1]),
                    "lightingErrorChange": rnd(m[idx[i], 2] - values["whole"][1][idx[i], 2]),
                }
                for i in top
                if worst[i] >= 8
            ],
        }
    return out


def impact(d, values, idx):
    out = {}
    w = balanced(d, idx)
    base = values["whole"][1][idx]
    for v, (changed, m) in values.items():
        on = changed[idx]
        difference = base - m[idx]
        payoff = difference[:, :2].mean(axis=1)
        out[v] = {
            "better": int(np.sum(payoff > 0)),
            "worse": int(np.sum(payoff < 0)),
            "equal": int(np.sum(payoff == 0)),
            "betterBy1_5": int(np.sum(payoff >= 1.5)),
            "worseBy1_5": int(np.sum(payoff <= -1.5)),
            "benefitAtLeast": counts(payoff),
            "harmAtLeast": counts(-payoff),
            "meanBenefitWhenChanged": rnd((w[on] @ payoff[on]) / w[on].sum()) if on.any() else None,
            "largestHarm": rnd(max(0, -payoff.min())),
            "largestBenefit": rnd(max(0, payoff.max())),
            "lightingBetter": int(np.sum(difference[:, 2] > 0)),
            "lightingWorse": int(np.sum(difference[:, 2] < 0)),
        }
    return out


def segment(d, values, mask, models):
    idx = np.flatnonzero(mask)
    row = summary(d, values, idx)
    report = {k: row[k] for k in ("cases", "cameras", "activeCases", "sparse")}
    report["methods"] = {
        k: [s["sourceMAE"], s["predictionDrift"], s["lightingMAE"], s["changedCases"]]
        for k, s in row["byVersion"].items()
        if k in models
    }
    return report


def run_panel(base, tag, d, population, bank, plan):
    tree = read(MODELS / "loki.json")
    table = measures(d, tree, bank, plan, reference(base, d))
    level = d["level"]
    pure = level == 0
    clean = np.flatnonzero(pure)
    mixed = np.flatnonzero(~pure)
    require(clean.size and mixed.size, "Incomplete panel")
    methods = ["whole", *plan["versions"][-2:]]
    blocks = {}
    for i, b in enumerate(FIT, 1):
        area = d["building"] == b
        blocks[str(i)] = {
            "clean": segment(d, table, area & pure, methods),
            "mixed": segment(d, table, area & ~pure, methods),
        }
    if tag == "original":
        ranges = {"10": level == 10, "25": level == 25}
    else:
        ranges = {
            "5to10": (level > 0) & (level < 10),
            "10to20": (level >= 10) & (level < 20),
            "20to30": level >= 20,
        }
    require(
        np.array_equal(np.sum(list(ranges.values()), axis=0), (~pure).astype(int)),
        "Overlapping proportions",
    )
    return {
        "population": population,
        "clean": summary(d, table, clean),
        "mixed": summary(d, table, mixed),
        "cleanRisk": clean_risk(d, table, clean),
        "mixedImpact": impact(d, table, mixed),
        "byFold": blocks,
        "byMixture": {label: segment(d, table, mask, plan["versions"]) for label, mask in ranges.items()},
        "byMaterial": {label: segment(d, table, d["label"] == label, methods) for label in LABELS},
    }


def gates(record, plan):
    out = {}
    for model in plan["versions"][-2:]:
        out[model] = {}
        for tag in plan["panels"]:
            panel = record[tag]
            pure = panel["clean"]["byVersion"]
            mixed = panel["mixed"]["byVersion"]
            worst = panel["cleanRisk"][model]["either"]
            effect = panel["mixedImpact"][model]
            problems = []
            if pure[model]["sourceMAE"] > 0.5 or pure[model]["predictionDrift"] > 0.5:
                problems.append("clean average exceeds 0.5")
            for group, slot in panel["byFold"].items():
                if max(slot["clean"]["methods"][model][:2]) > 1:
                    problems.append(f"clean average exceeds 1 in fold {group}")
            if worst["max"] > 24:
                problems.append("clean maximum exceeds 24")
            if worst["atLeast"]["8"] > 0.01 * panel["clean"]["cases"]:
                problems.append("over 1% clean cases reach 8")
            if pure[model]["lightingMAE"] > pure["whole"]["lightingMAE"] + 0.5:
                problems.append("clean lighting regression")
            eligible = panel["mixed"]["activeCases"]
            if not eligible or mixed[model]["changedCases"] < 0.10 * eligible:
                problems.append("low intervention")
            for key, limit in [
                ("sourceMAE", 0.95),
                ("predictionDrift", 0.97),
                ("lightingMAE", 1),
                ("quantileLoss", 1),
            ]:
                if mixed[model][key] > mixed["whole"][key] * limit:
                    problems.append(f"insufficient mixed {key}")
            if mixed[model]["coverage"] < mixed["whole"]["coverage"] - 0.01:
                problems.append("mixed coverage fell >1 pp")
            if effect["betterBy1_5"] <= effect["worseBy1_5"]:
                problems.append("insufficient meaningful gains")
            for label, s in panel["byMaterial"].items():
                if (
                    not s["sparse"]
                    and s["activeCases"]
                    and s["methods"][model][2] > s["methods"]["whole"][2] + 1
                ):
                    problems.append("material regression: " + label)
            out[model][tag] = problems
    return out


def review(base):
    destination = base / "guard" / "review.json"
    require(not destination.exists(), "Both panels already reviewed")
    plan = config(base)
    ready(base)
    bank = locked(base)
    result = {
        "protocol": LOCK,
        "weightFile": EXPECTED,
        "backend": bank["backend"],
        "versions": plan["versions"],
        "scikitLearn": bank["scikitLearn"],
        "trainingRowsByFold": [bank["folds"][b]["rows"] for b in FIT],
        "scope": "Five training buildings, leave-building-out sampling fits. Not an independent scene test. Both panels share cameras and responses. No deployment.",
        "compactColumns": ["sourceMAE", "predictionDrift", "lightingMAE", "changedCases"],
        "groups": "Fold numbers follow the registered building order. A material shown here is source subject class across all levels. Sparse below 20 cameras. Levels specify intended fractions. Counts are unweighted.",
        "averaging": "Equal building, then eligible camera, component, level. Mean among changed rows renormalizes the same weights. Tails count literal cases. Higher favorable impact means less combined source error and prediction drift, equally weighted. Severe clean examples show only effects, not identifiers.",
    }
    result["original"] = run_panel(base, "original", *rows(base, "fit"), bank, plan)
    result["shifted"] = run_panel(base, "shifted", *shifted_rows(base), bank, plan)
    result["screen"] = gates(result, plan)
    write(destination, result)
    print("Registered development screen", result["screen"])


def audit(base):
    plan = config(base)
    record = read(base / "guard" / "review.json")
    require(
        read(SUMMARY) == record and record["protocol"] == LOCK and record["weightFile"] == EXPECTED,
        "Different report",
    )
    require(record["screen"] == gates(record, plan), "Gate mismatch")
    print("Sealed protection panels match")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["review", "audit"])
    p.add_argument("base", type=Path)
    args = p.parse_args()
    (review if args.operation == "review" else audit)(args.base)
