"""Single-use diagnostic of frozen Loki estimates across nine silicone conditions.

The input software is identical to the preceding physical-objects study.
No data from that study are opened. An audit reads only sealed totals.
"""

import argparse
from pathlib import Path

import numpy as np
from loki import HERE, rnd
from loki_fresh_data import digest, read, require, write
from loki_fresh_samples import cv
from loki_pi_score import capture, errors, lut
from loki_rt_acquire import LOCK, config, objects, root, verify
from loki_steady import LOCK as MODEL_LOCK
from loki_steady_profile import context, estimate

SUMMARY = HERE / "loki-rt.json"
METRICS = ("mae", "quantileLoss", "coverage", "repeatSD", "meanPrediction")


def detail(t, r, target, values, plan):
    """Aggregate within the cell before averaging the grid."""
    out = {"T": t, "R": r, "target": rnd(target), "inputs": len(values), "byVersion": {}}
    if not len(values):
        return out
    require(0 < len(values) <= 5 and np.isfinite(values).all(), "Invalid model output")
    scores = errors(target, values)
    for i, v in enumerate(plan["versions"]):
        stats = {label: rnd(x) for label, x in zip(METRICS[:4], scores[i], strict=True)}
        if len(values) < 2:
            stats["repeatSD"] = None
        stats["meanPrediction"] = rnd(np.mean(values[:, i, 1]))
        out["byVersion"][v] = stats
    return out


def mean(rows, plan):
    usable = [r for r in rows if r["inputs"]]
    res = {
        "cells": len(rows),
        "usable": len(usable),
        "repeatable": sum(r["inputs"] >= 2 for r in rows),
        "validInputs": sum(r["inputs"] for r in rows),
        "byVersion": {},
    }
    for v in plan["versions"]:
        stats = {}
        for item in METRICS:
            observed = [r["byVersion"][v][item] for r in usable if r["byVersion"][v][item] is not None]
            stats[item] = rnd(np.mean(observed)) if observed else None
        res["byVersion"][v] = stats
    return res


def contrast(left, right, plan):
    diff = rnd(right["target"] - left["target"])
    item = {"targetDifference": diff, "resolved": abs(diff) >= 2, "versions": {}}
    if not left["inputs"] or not right["inputs"]:
        return item
    for v in plan["versions"]:
        delta = rnd(right["byVersion"][v]["meanPrediction"] - left["byVersion"][v]["meanPrediction"])
        item["versions"][v] = {
            "difference": delta,
            "absoluteError": rnd(abs(delta - diff)),
            "directionAgrees": bool(delta * diff > 0) if item["resolved"] else None,
        }
    return item


def report(cells, plan):
    summaries = {}
    contrasts = {}
    require(list(cells) == [c[2] for c in objects(plan)], "Changed or incomplete grid")
    rows = list(cells.values())
    for key, codes in (("T", plan["translucencyCodes"]), ("R", plan["gritCodes"])):
        for number in codes:
            tag = f"{key}{number}"
            group = [r for r in rows if r[key] == number]
            require(len(group) == 3, "Invalid physical axis")
            summaries[tag] = mean(group, plan)
            contrasts[tag] = contrast(group[0], group[-1], plan)
    return {
        "overall": mean(rows, plan),
        "margins": summaries,
        "endpointContrasts": contrasts,
        "cells": cells,
    }


def gate(stats, plan):
    overall = stats["overall"]
    complete = overall["validInputs"] == 45
    planned = plan["versions"]
    ans = {}
    for v in planned[2:]:
        flags = []
        if not complete:
            flags.append("missing inputs")
        for key, p in stats["endpointContrasts"].items():
            if p["versions"].get(v, {}).get("directionAgrees") is False:
                flags.append(f"wrong or tied contrast at {key}")
        for ref in planned[:2]:
            candidate = overall["byVersion"][v]
            old = overall["byVersion"][ref]
            if candidate["mae"] is None:
                continue
            if old["mae"] <= 0 or candidate["mae"] > 0.97 * old["mae"]:
                flags.append(f"MAE gain below 3% vs {ref}")
            for k in ["quantileLoss", "repeatSD", "coverage"]:
                if candidate[k] is None:
                    continue
                if (candidate[k] - old[k]) * (-1 if k == "coverage" else 1) > 0:
                    flags.append(f"worse {k} vs {ref}")
            for section, gap in [("margins", 0), ("cells", 5)]:
                failed = []
                for name, record in stats[section].items():
                    before = record["byVersion"].get(ref, {}).get("mae")
                    if before is not None and record["byVersion"][v]["mae"] > before + gap:
                        failed.append(name)
                if failed:
                    flags.append(f"{section} vs {ref}: " + ", ".join(failed))
        ans[v] = {"transferConcern": bool(flags), "failures": flags}
    return ans


def score(base):
    destination = base / "rt-result.json"
    require(not destination.exists(), "Study already sealed")
    plan = config(base)
    ctx = context(base)
    require(
        plan["modelPlan"] == MODEL_LOCK and plan["fixedModelSha256"] == ctx["digest"],
        "Different estimator",
    )
    verify(base)
    cv.setNumThreads(1)
    cells = {}
    lookup = lut()
    for t, r, name in objects(plan):
        row = capture(root(base) / name, "silicone", name, plan, lookup)
        values = np.empty((0, 4, 3))
        if row["x"]:
            values = estimate(np.asarray(row["x"], float), np.asarray(row["extra"], float), ctx)[
                :, :, 2, :
            ]
        cells[name] = detail(t, r, row["answer"], values, plan)
    stats = report(cells, plan)
    result = {
        "protocol": LOCK,
        "model": ctx["digest"],
        "versions": plan["versions"],
        "data": digest(root(base) / "receipt.json"),
        "scope": "All 9 cells are one geometry. Frozen diagnostics alone, not an indoor deployment test. Three polishing grits by three concentrations, silicone under rubber. Never use for fitting or parameter selection.",
        "photos": 225,
        "sourcePhotos": 45,
        "targetPhotos": 180,
        "geometryCount": 1,
        "aggregation": "Average input lights within a cell then equal valid cells. Code T holds concentration fixed and varies grit. Code R holds grit fixed and varies concentration. Contrasts subtract the low code from the high code on the varying axis. Metrics are rounded at six decimals before gate tests. Null means insufficient evidence. Coverage is a fraction.",
        **stats,
        "screen": gate(stats, plan),
    }
    write(destination, result)
    print(result["overall"], result["screen"])


def audit(base):
    record = read(base / "rt-result.json")
    plan = config(base)
    require(
        record == read(SUMMARY)
        and record["protocol"] == LOCK
        and record["model"] == plan["fixedModelSha256"],
        "Sealed report mismatch",
    )
    computed = report(record["cells"], plan)
    require(
        all(value == record[key] for key, value in computed.items())
        and record["screen"] == gate(computed, plan),
        "Study conclusion mismatch",
    )
    print("Verified sealed study and all summaries")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["score", "audit"])
    p.add_argument("base", type=Path)
    args = p.parse_args()
    (score if args.operation == "score" else audit)(args.base)
