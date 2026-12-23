"""Paired third-source diagnostic of complete rejection of high-risk switches."""

import argparse
from pathlib import Path

import numpy as np
from loki import HERE, LABELS, MODELS
from loki_bound_collect import LOCK, config, read_rows
from loki_fresh_data import read, require, write
from loki_guard_collect import EXPECTED, ready
from loki_guard_fit import decide, folds, locked, signals, subset
from loki_guard_report import clean_risk, gates, impact, reference, segment
from loki_sampling_collect import FIT
from loki_sampling_report import bands, metrics, summary

SUMMARY = HERE / "loki-bound.json"
LIMIT = 24.0


def approval(whole, part, q0, q1):
    """Only two observable inputs, neither depends on the true condition."""
    movement = np.abs(whole - part).mean(axis=1)
    drift = np.abs(q0[:, 1] - q1[:, 1])
    require(np.isfinite(movement).all() and np.isfinite(drift).all(), "Nonfinite rejection criterion")
    return (movement <= LIMIT) & (drift <= LIMIT)


def switches(d, bank, plan):
    tree = read(MODELS / "loki.json")
    a = d["whole"]
    b = d["selected"]
    first = bands(d, a, tree)
    second = bands(d, b, tree)
    x = signals(d, first, second)
    safe = approval(a, b, first, second)
    options = {"whole": a, "intersection": b}
    for old, new in zip(plan["versions"][2:4], plan["versions"][4:], strict=True):
        candidate = np.full_like(a, np.nan)
        for left, which in folds(d):
            model = bank["folds"][left]["models"][old]
            candidate[which] = decide(subset(d, which), x[which], model)
        require(
            np.isfinite(candidate).all()
            and np.all(np.all(candidate == a, axis=1) | np.all(candidate == b, axis=1)),
            "Different fit or partial decision",
        )
        options[old] = candidate
        options[new] = np.where(safe[:, None], candidate, a)
    return options, first, second


def evaluate(base, d, bank, plan):
    actions, first, second = switches(d, bank, plan)
    y = reference(base, d)
    pure = bands(d, d["clean"], read(MODELS / "loki.json"))
    out = {}
    for name, q in actions.items():
        changed = np.any(q != d["whole"], axis=1)
        require(not np.any(changed & ~d["eligible"]), "Unsupported action")
        prediction = np.where(changed[:, None], second, first)
        out[name] = changed, metrics(q, d["clean"], prediction, pure, y)
    return out


def avoided(old, new, whole, idx):
    """Quantify what rejecting a decision cost among fixed proposal pairs."""
    require((~new[0] | old[0]).all(), "Added an unregistered intervention")
    hit = idx[old[0][idx] & ~new[0][idx]]
    shift = whole[1][hit] - old[1][hit]
    reward = shift[:, :2].mean(axis=1)
    return {
        "rejected": len(hit),
        "costBeneficial": int((reward >= 1.5).sum()),
        "preventedHarm": int((reward <= -1.5).sum()),
        "costLightingBenefit": int((shift[:, 2] > 0).sum()),
        "preventedLightingHarm": int((shift[:, 2] < 0).sum()),
    }


def summarize(d, meta, values, plan):
    clean = d["level"] == 0
    left = np.flatnonzero(clean)
    right = np.flatnonzero(~clean)
    require(
        len(left) == len(right) == meta["targets"]
        and np.array_equal(d["record"][left], d["record"][right]),
        "Wrong pairing",
    )
    methods = ["whole", *plan["versions"][-2:]]
    by_fold = {}
    for i, b in enumerate(FIT, 1):
        hit = d["building"] == b
        by_fold[str(i)] = {
            "clean": segment(d, values, hit & clean, methods),
            "mixed": segment(d, values, hit & ~clean, methods),
        }
    avoided_actions = {}
    for a, b in zip(plan["versions"][2:4], plan["versions"][4:], strict=True):
        require(values[b][1][left, :2].max() <= LIMIT + 1e-6, "Clean bound violated")
        avoided_actions[b] = {
            group: avoided(values[a], values[b], values["whole"], cases)
            for group, cases in (("clean", left), ("mixed", right))
        }
    return {
        "population": meta,
        "clean": summary(d, values, left),
        "mixed": summary(d, values, right),
        "cleanRisk": clean_risk(d, values, left),
        "mixedImpact": impact(d, values, right),
        "rejections": avoided_actions,
        "byFold": by_fold,
        "byMaterial": {label: segment(d, values, d["label"] == label, methods) for label in LABELS},
    }


def checks(body, plan):
    result = gates(body, {**plan, "panels": ["compact"]})
    for version in plan["versions"][-2:]:
        require(body["compact"]["cleanRisk"][version]["either"]["max"] <= LIMIT, "Unbounded change")
    return {k: s["compact"] for k, s in result.items()}


def review(base):
    path = base / "bound" / "review.json"
    require(not path.exists(), "Third input reviewed")
    plan = config(base)
    ready(base)
    bank = locked(base)
    d, meta = read_rows(base)
    values = evaluate(base, d, bank, plan)
    result = {
        "protocol": LOCK,
        "weightFile": EXPECTED,
        "backend": bank["backend"],
        "versions": plan["versions"],
        "scope": "Third source lamp in 267 repeated development cameras. Same material and 20-light answer references. Prior five-fold models unchanged. No deployment or independent test assertion.",
        "compactColumns": ["sourceMAE", "predictionDrift", "lightingMAE", "changedCases"],
        "approval": "Both observable action movements at most 24 grayscale units. Full matching support or fallback only. This is not a guarantee on real image quality.",
        "aggregation": "Equal eligible building, camera and connected region weights. Harm and intervention counts are unweighted. The registered complete guard screen applies to the two bounded proposals only. Benefit cost and avoided harm describe actions actually refused vs their unbounded counterpart.",
        "compact": summarize(d, meta, values, plan),
    }
    result["screen"] = checks(result, plan)
    write(path, result)
    print(result["screen"])


def audit(base):
    plan = config(base)
    record = read(base / "bound" / "review.json")
    require(
        read(SUMMARY) == record and record["protocol"] == LOCK and record["weightFile"] == EXPECTED,
        "Sealed report mismatch",
    )
    require(record["screen"] == checks(record, plan), "Different gate results")
    print("Sealed third source matches")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["review", "audit"])
    p.add_argument("base", type=Path)
    args = p.parse_args()
    (review if args.operation == "review" else audit)(args.base)
