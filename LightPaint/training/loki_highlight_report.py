"""Reproduce training diagnostics from cached cross-fit predictions.

Publication contains summary numbers and hashes only. The external stress test
is checked against its frozen archive and model receipts, never rerun here.
"""

import argparse
from collections import Counter
from pathlib import Path

from loki import MODELS, TREE
from loki_fresh_data import digest, read, require, write
from loki_highlight_industrial import config, locked_profiles, records
from loki_highlight_mix import evaluate as nested_fit
from loki_highlight_support import check_source
from loki_highlight_support import evaluate as support_fit


def reproduce(base, key, fit):
    original = read(base / (key + "-report.json"))
    target = base / (key + ".json")
    weights, summary = fit(base)
    require(weights == read(target), "Refitted profile differs")
    summary.update({"profile": digest(target), "profileBytes": target.stat().st_size})
    require(
        summary == original and summary["passed"] == all(summary["gates"].values()),
        "Changed development diagnostic",
    )
    return summary


def external(base, studies):
    plan = config(base)
    scores = read(base / "industrial-report.json")
    available = scores["versions"]
    require(
        available == plan["variants"][: len(available)] and len(available) in (3, 4),
        "Unexpected variant order",
    )
    header, _ = records(base, plan)
    require(all(scores[k] == v for k, v in header.items()), "Changed industrial acquisition")
    require(
        scores["networkSHA256"] == check_source(base) and not scores["deployment"],
        "Invalid study references",
    )
    require(scores["baselineSHA256"] == digest(MODELS / "loki.json"), "Changed release")
    _, proof = locked_profiles(base, len(available) == 4)
    require(scores["training"] == proof and set(proof) == set(studies), "Changed training evidence")
    for key, value in scores["decisions"].items():
        require(
            key in available[1:] and value["diagnosticPassed"] == all(value["gates"].values()),
            "Inconsistent diagnostic gates",
        )
    if scores["validInputs"]:
        require(scores["all"]["inputs"] == scores["validInputs"], "Source count mismatch")
        require(
            sum(r["inputs"] for r in scores["byClass"].values()) == scores["validInputs"],
            "Loki category count mismatch",
        )
        require(
            sum(r["inputs"] for r in scores["byMaterial"].values()) == scores["validInputs"],
            "Material count mismatch",
        )
        require(
            sum(r["inputs"] for r in scores["bySourceAngle"].values()) == scores["validInputs"],
            "Direction count mismatch",
        )
        require(
            sum(r["inputs"] for r in scores["byShape"].values()) == scores["validInputs"],
            "Shape count mismatch",
        )
    return scores


def publish(base, target):
    require(not target.exists(), "New summary name required")
    studies = {"1.9.0": reproduce(base, "support", support_fit)}
    if (base / "mix-report.json").is_file():
        studies["1.10.0"] = reproduce(base, "mix", nested_fit)
    coverage = None
    if (base / "industrial-manifest.json").is_file():
        header, d = records(base, config(base))
        coverage = {
            **header,
            "byClass": dict(Counter(map(str, d["class"]))),
            "byMaterial": dict(Counter(map(str, d["material"]))),
            "byShape": dict(Counter(map(str, d["shape"]))),
            "bySourceAngle": dict(Counter(map(str, d["source"]))),
            "meaning": "Number of eligible source photographs only. This is not a model score.",
        }
    timing = None
    if (base / "numeric-bench.json").is_file():
        timing = read(base / "numeric-bench.json")
        script = Path(__file__).with_name("loki_highlight_bench.py")
        require(
            timing["network"] == check_source(base)
            and timing["benchmark"] == digest(script.with_suffix(".js"))
            and timing["probes"] == digest(script)
            and timing["processed"] == 380
            and timing["sceneDrift"] == 0
            and timing["inputDrift"] < 1e-8
            and timing["outputDrift"] < 1e-5,
            "Changed synthetic runtime check",
        )
    data = {
        "schema": "OysterLightLab/Loki/MaterialReliability/1",
        "release": TREE,
        "networkSHA256": check_source(base),
        "releaseSHA256": digest(MODELS / "loki.json"),
        "automaticDeployment": False,
        "scope": "Research diagnostics only. No model parameters, camera images, material masks, personal files or paths.",
        "interpretation": {
            "task": "highlightSpan",
            "target": "Median over 20 other lights of the difference P95 minus P50 inside the same surface.",
            "maeUnits": "8-bit display luma levels. Lower absolute error is better.",
            "gainPct": "Positive means less error than the named reference. Percent, not percentage points.",
            "coverage": "Fraction of measured responses between predicted P25 and P75. Nominal 0.50.",
            "order": "Use the versions array in the same experiment to align MAE, pinball and coverage arrays.",
            "development": "Eight training buildings, one held out at a time. The 1.10.0 mixing rule also excludes it from every inner fit.",
            "industrial": "Separate isolated-object diagnostic when present. A null value means unavailable, never a pass.",
            "limitations": "No conclusions about glass from clear plastic, outdoor scenes from indoor measurements, or persons from these objects. Physical illuminance and aesthetic quality are not measured.",
        },
        "development": studies,
        "syntheticRuntime": timing,
        "industrialCoverage": coverage,
        "industrial": external(base, studies) if (base / "industrial-report.json").is_file() else None,
    }
    write(target, data)
    print(
        "Verified",
        target.name,
        "bytes",
        target.stat().st_size,
        "refit",
        list(studies),
        "industrial",
        data["industrial"] is not None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    publish(args.base, args.output)
