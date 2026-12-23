"""Frozen sampling-method development review. A separate audit reads only aggregates."""

import argparse
import json
from pathlib import Path

import numpy as np
from loki import HERE, LABELS, MODELS, predict, rnd, vector
from loki_fresh_data import read, require, sha, write
from loki_sampling_collect import LOCK, allowed, backend, config, mode
from loki_sampling_fit import balanced, rows, sample

SUMMARY = HERE / "loki-sampling.json"
FIT_SHA = "a0b22e2d293f21c7336226ab42b9b54723f97ab7d072fcedb8d38d8eb6f14394"
METRICS = ["sourceMAE", "predictionDrift", "lightingMAE", "quantileLoss", "coverage"]


def fingerprint(models):
    return sha(json.dumps(models, sort_keys=True, separators=(",", ":")).encode())


def targets(base, d, phase, plan):
    # Acquired only after both interpolation rules are committed.
    mode(base, "review")
    out = np.full(len(d["record"]), np.nan)
    for b in mode(base, phase):
        t = allowed(base, b, plan, ["label", "y", "p"])
        hit = d["building"] == b
        ids = d["record"][hit]
        require(
            np.array_equal(t["label"][ids], d["label"][hit])
            and np.array_equal(t["p"][ids], d["clean"][hit]),
            "Material drift",
        )
        out[hit] = t["y"][ids, 2]
    require(np.isfinite(out).all() and np.min(out) >= 0 and np.max(out) <= 255, "Wrong clean response")
    return out


def bands(d, qs, tree):
    n = len(qs)
    x = np.asarray(
        [vector(s.tolist(), p.tolist(), k) for s, p, k in zip(d["scene"], qs, d["label"], strict=True)]
    )
    pred = predict({"x": x, "old": np.zeros((n, 5, 3)), "use": np.ones(n, bool)}, tree)[:, 2, :]
    require(np.isfinite(pred).all() and np.all(np.diff(pred, axis=1) >= 0), "Invalid high-light spans")
    return pred


def metrics(qs, clean, pred, baseline, truth):
    err = truth[:, None] - pred
    tau = np.asarray([0.25, 0.50, 0.75])
    return np.column_stack(
        [
            np.abs(qs - clean).mean(axis=1),
            np.abs(pred[:, 1] - baseline[:, 1]),
            np.abs(err[:, 1]),
            np.maximum(tau * err, (tau - 1) * err).mean(axis=1),
            (err[:, 0] >= 0) & (err[:, 2] <= 0),
        ]
    )


def summary(d, measures, idx):
    active = d["eligible"][idx]
    n = len(idx)
    cameras = len(set(d["camera"][idx]))
    by_version = {}
    info = {
        "cases": n,
        "cameras": cameras,
        "activeCases": int(active.sum()),
        "unchangedFallbackCases": int(n - active.sum()),
        "sparse": cameras < 20,
        "byVersion": by_version,
    }
    if not n:
        return info
    w = balanced(d, idx)
    info["activeFraction"] = rnd(w @ active.astype(float))
    for name, (moved, matrix) in measures.items():
        vals = w @ matrix[idx]
        by_version[name] = {key: rnd(value) for key, value in zip(METRICS, vals, strict=True)}
        by_version[name]["changedCases"] = int(moved[idx].sum())
    return info


def results(base, phase, model, plan):
    d, meta = rows(base, phase)
    lighting = read(MODELS / "loki.json")
    y = targets(base, d, phase, plan)
    pure = bands(d, d["clean"], lighting)
    values = {}
    inputs = {
        "whole": d["whole"],
        "intersection": d["selected"],
        **{k: sample(d, v) for k, v in model.items()},
    }
    for key, q in inputs.items():
        current = bands(d, q, lighting)
        changed = np.any(q != d["whole"], axis=1)
        require(not np.any(changed & ~d["eligible"]), "Unsupported region changed")
        values[key] = changed, metrics(q, d["clean"], current, pure, y)
    full = np.arange(len(y))
    return {
        "population": meta,
        "all": summary(d, values, full),
        "levels": {str(v): summary(d, values, full[d["level"] == v]) for v in plan["percent"]},
        "byMaterial": {label: summary(d, values, full[d["label"] == label]) for label in LABELS},
    }


def screen(result, plan):
    order = plan["versions"]
    out = {}
    all_rows = result["all"]
    for version in order[2:]:
        problems = []
        sparse = []
        if all_rows["sparse"]:
            problems.append("low camera support")
        a = all_rows["byVersion"][version]
        reference = all_rows["byVersion"]["whole"]
        for metric, scale in [
            ("sourceMAE", 0.95),
            ("predictionDrift", 0.97),
            ("lightingMAE", 1.0),
            ("quantileLoss", 1.0),
        ]:
            if a[metric] > scale * reference[metric]:
                problems.append("insufficient " + metric)
        if a["coverage"] < reference["coverage"] - 0.01:
            problems.append("coverage dropped over 1 pp")
        for level, group in result["levels"].items():
            if group["sparse"]:
                problems.append("insufficient support at " + level)
                continue
            est = group["byVersion"]
            for metric in METRICS[:3]:
                if est[version][metric] > est["whole"][metric] + 0.5:
                    problems.append(metric + " worse by over 0.5 at " + level)
        for label in ("plastic", "metal"):
            group = result["byMaterial"][label]
            if group["sparse"]:
                sparse.append(label)
                continue
            est = group["byVersion"]
            if est[version]["lightingMAE"] > est["whole"]["lightingMAE"] + 1:
                problems.append(label + " lighting MAE increase over 1")
        out[version] = {"concerns": problems, "unresolved": sparse, "clearedForDeployment": False}
    return out


def review(base):
    plan = config(base)
    folder = base / "sampling"
    guard = folder / "review.json"
    require(not guard.exists(), "Review already completed")
    mode(base, "review")
    frozen = read(folder / "fit.json")
    require(
        frozen["protocol"] == LOCK
        and frozen["backend"] == backend()
        and fingerprint(frozen["models"]) == FIT_SHA,
        "Use registered estimators",
    )
    body = {
        "protocol": LOCK,
        "backend": backend(),
        "lighting": plan["lightingSha256"],
        "sampling": FIT_SHA,
        "versions": plan["versions"],
        "scope": "Controlled contamination of adjacent semantic materials. Not full-object evaluation. Kingston is for development of new sampling only. Prior lighting had seen that building. No model has been authorized for production.",
        "aggregation": "Equal buildings, cameras, intended regions and mixture cases. Source MAE is average error in the three original luminance percentiles. Drift is absolute change of predicted highlight median vs clean. Lighting compares with the registered 20 original response lights. Fractions range 0..1.",
        "signals": plan["signals"],
        "parameters": frozen["models"],
    }
    for phase in ["fit", "review"]:
        body[phase] = results(base, phase, frozen["models"], plan)
    body["screen"] = screen(body["review"], plan)
    write(guard, body)
    print(body["review"]["all"], body["screen"])


def audit(base):
    plan = config(base)
    record = read(base / "sampling" / "review.json")
    require(
        record == read(SUMMARY)
        and record["protocol"] == LOCK
        and record["sampling"] == fingerprint(record["parameters"]) == FIT_SHA
        and record["lighting"] == plan["lightingSha256"],
        "Different sampling review",
    )
    require(record["screen"] == screen(record["review"], plan), "Gate result changed")
    print("Sealed sampling review matches the published summary")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["review", "audit"])
    p.add_argument("base", type=Path)
    a = p.parse_args()
    (review if a.step == "review" else audit)(a.base)
