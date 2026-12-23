"""Reproduce training diagnostics from cached cross-fit predictions.

Publication contains summary numbers and hashes only. The external stress test
is checked against its frozen archive and model receipts, never rerun here.
"""

import argparse
from collections import Counter
from pathlib import Path

from loki import MODELS, TREE, np
from loki_fresh_data import digest, read, require, write
from loki_highlight_calibration import LOCK as CALIBRATION
from loki_highlight_calibration import evaluate as calibration_fit
from loki_highlight_industrial import (
    config,
    locked_profiles,
    records,
    registered_versions,
)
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


def validate_external(plan, scores):
    """Check the sealed aggregates without making any new predictions."""
    variants = scores["versions"]
    require(variants == plan["variants"] and scores["addendum"] == CALIBRATION, "Variant mismatch")
    require(set(scores["decisions"]) == set(variants[1:]), "Missing stress comparison")
    if not scores["validInputs"]:
        require(not any(d["diagnosticPassed"] for d in scores["decisions"].values()), "No usable source")
        return
    cfg = plan["gates"]
    shapes = scores["byShape"]
    groups = scores["byClass"]
    materials = scores["byMaterial"]
    require(
        set(shapes) == set(plan["expectedShapes"]) and set(materials) == set(plan["materials"]),
        "Unexpected industrial coverage",
    )
    require(
        sum(scores["validInputsBySpecimen"].values()) == scores["validInputs"], "Source total changed"
    )
    for table in (shapes, groups, materials, scores["bySourceAngle"]):
        require(
            sum(row["inputs"] for row in table.values()) == scores["validInputs"],
            "Unexpected input count",
        )
    for field in ("mae", "pinball", "coverage", "meanNetworkWeight", "correctedShare"):
        expected = np.mean([row[field] for row in shapes.values() if row["inputs"]], axis=0)
        require(
            np.allclose(expected, scores["all"][field], atol=1.1e-6, rtol=0),
            "Equal-shape macro mean mismatch",
        )
        for category, values in groups.items():
            subset = [materials[m] for m, c in plan["materials"].items() if c == category]
            if all(r["shapes"] == len(shapes) for r in subset):
                # A complete rectangular design also admits averaging first by named material.
                mean = np.mean([r[field] for r in subset], axis=0)
                require(np.allclose(mean, values[field], atol=1.1e-6, rtol=0), "Material mean mismatch")
    metal = [materials[k] for k, label in plan["materials"].items() if label == "metal"]
    main = [groups[k] for k in cfg["primaryGroups"]]
    for i, name in enumerate(variants[1:], start=1):
        expected = {
            "groups": all(v["shapes"] >= cfg["minShapesPerGroup"] for v in main),
            "metal": all(v["shapes"] >= cfg["minShapesPerMetal"] for v in metal),
            "mae": all(v["inputs"] > 0 and v["maeGainPct"][i] >= cfg["minGainPct"] for v in main),
            "pinball": all(
                v["inputs"] > 0 and v["pinballGainPct"][i] >= cfg["minPinballGainPct"] for v in main
            ),
            "metalFloor": all(
                v["inputs"] > 0 and v["maeGainPct"][i] >= cfg["minMetalGainPct"] for v in metal
            ),
            "corrected": all(
                v["inputs"] > 0 and v["correctedShare"][i] >= cfg["minCorrectionShare"] for v in main
            ),
        }
        require(
            scores["decisions"][name] == {"gates": expected, "diagnosticPassed": all(expected.values())},
            "Industrial gates inconsistent with their registered limits",
        )


def external(base, studies):
    plan = registered_versions(base)
    scores = read(base / "industrial-report.json")
    validate_external(plan, scores)
    available = scores["versions"]
    require(
        available == plan["variants"] and scores["addendum"] == CALIBRATION,
        "Unexpected variant order",
    )
    header, _ = records(base, plan)
    require(all(scores[k] == v for k, v in header.items()), "Changed industrial acquisition")
    require(
        scores["networkSHA256"] == check_source(base) and not scores["deployment"],
        "Invalid study references",
    )
    require(scores["baselineSHA256"] == digest(MODELS / "loki.json"), "Changed release")
    _, proof = locked_profiles(base)
    require(scores["training"] == proof and set(proof) == set(studies), "Changed training evidence")
    return scores


def scale_evidence(base):
    """Training input coverage only. No response values or measured test images."""
    from loki import LABELS, np
    from loki_fresh_samples import dataset

    d = dataset(base)
    summary = {}
    for material in LABELS:
        use = d["label"] == material
        grouped = Counter(zip(d["scene"][use], d["patch"][use], strict=True))
        origins = Counter(scene for scene, patch in grouped)
        areas = d["geo"][use, 6]
        require(np.all((areas > 0) & (areas <= 80.001)), "Invalid occupancy")
        summary[material] = {
            "cameras": len(origins),
            "regions": len(grouped),
            "observations": int(use.sum()),
            "medianAreaPct": round(float(np.median(areas)), 4),
            "p90AreaPct": round(float(np.percentile(areas, 90)), 4),
            "aboveHalfObservations": int((areas > 50).sum()),
            "aboveHalfSharePct": round(float(np.mean(areas > 50) * 100), 4),
        }
    return summary


def publish(base, target):
    require(not target.exists(), "New summary name required")
    studies = {"1.9.0": reproduce(base, "support", support_fit)}
    if (base / "mix-report.json").is_file():
        refit = nested_fit(base, return_diagnostics=True)
        studies["1.10.0"] = reproduce(base, "mix", lambda _: (refit[0], dict(refit[1])))
        if (base / "calibration-report.json").is_file():
            studies["1.11.0"] = reproduce(base, "calibration", lambda b: calibration_fit(b, refit))
        del refit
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
        "trainingArea": scale_evidence(base),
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
