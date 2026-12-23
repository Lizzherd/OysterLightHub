"""Summarize projected Apollo masks. No archived responses or accuracy test.

This is a development sensitivity check with eight training buildings. The
private model is only used to compare different masks of the same source.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from loki import HERE, LABELS, np, rnd
from loki_fresh_data import read, require, write
from loki_projected_capture import LOCK, code, config, select
from loki_steady import LOCK as MODEL_LOCK
from loki_steady_profile import context, estimate

SUMMARY = HERE / "loki-projected.json"


def grouped(rows, fields, plan):
    """Rows have a building and a private camera ID. Never export the IDs."""
    columns = list(fields)
    by_camera = defaultdict(list)
    for row in rows:
        z = [float(row[k]) for k in columns]
        require(np.isfinite(z).all(), "Missing observation")
        by_camera[row["building"], row["camera"]].append(z)
    by_building = defaultdict(list)
    for (building, _), items in by_camera.items():
        by_building[building].append(np.mean(items, axis=0))
    values = {}
    if by_building:
        means = np.mean([np.mean(group, axis=0) for group in by_building.values()], axis=0)
        values = {key: rnd(value) for key, value in zip(columns, means, strict=True)}
    return {
        "regions": len(rows),
        "cameras": len(by_camera),
        "buildings": len(by_building),
        "sparse": len(by_camera) < plan["minimumCameras"] or len(by_building) < plan["minimumBuildings"],
        **values,
    }


def checks(rows, plan):
    by_kind = {}
    for key in ["all", "scene", "surface"]:
        group = [r for r in rows if key == "all" or r["kind"] == key]
        eligible = []
        paired = []
        small = 0
        limited = 0
        for r in group:
            truth = r["full"]["purity"]
            second = r["matching"]["purity"]
            if not truth["eligible"]:
                if truth["pixels"] < plan["minimumRegion"]:
                    small += 1
                else:
                    limited += 1
                continue
            share = truth["share"]
            eligible.append(
                {
                    **r,
                    "meanShare": share,
                    "atLeast50Pct": 100 * (share >= 0.5),
                    "atLeast80Pct": 100 * (share >= 0.8),
                }
            )
            if second["eligible"]:
                paired.append(
                    {
                        **r,
                        "wholeShare": share,
                        "matchingShare": second["share"],
                        "matchedPixelFraction": second["pixels"] / truth["pixels"],
                        "changePoints": 100 * (second["share"] - share),
                        "worsePct": 100 * (second["share"] < share),
                    }
                )
        value = grouped(eligible, ["meanShare", "atLeast50Pct", "atLeast80Pct"], plan)
        by_kind[key] = {
            "observed": len(group),
            "tooSmall": small,
            "limitedLabels": limited,
            "evaluable": value,
            "concern": bool(eligible) and value["atLeast50Pct"] < 80,
            "pairedMatching": grouped(
                paired,
                ["wholeShare", "matchingShare", "matchedPixelFraction", "changePoints", "worsePct"],
                plan,
            ),
        }
    return by_kind


def differences(a, b):
    before, after = np.asarray(a["prediction"]), np.asarray(b["prediction"])
    diff = np.abs(after - before)
    require(diff.shape == (4,), "Missing comparison model")
    return {
        "priorShift": diff[0],
        "fixedShift": diff[1],
        "controlShift": diff[2],
        "maskShift": diff[3],
        "maskAbove8Pct": 100 * (diff[3] >= 8),
        "lumaShift": abs(a["x"][7] - b["x"][7]),
    }


SHIFTS = ["lumaShift", "priorShift", "fixedShift", "controlShift", "maskShift", "maskAbove8Pct"]


def sensitivity(rows, plan):
    result = {}
    for key in ["eroded", "dilated", "matching"]:
        paired = [
            {**r, **differences(r["full"], r[key])}
            for r in rows
            if "prediction" in r["full"] and "prediction" in r[key]
        ]
        result[key] = {**grouped(paired, SHIFTS, plan), "omitted": len(rows) - len(paired)}
    return result


def mode_report(data, mode, plan):
    rows = []
    fallback = 0
    for v in data:
        m = v["result"][mode]
        fallback += m["fallback"]
        for r in m["regions"]:
            rows.append({"building": v["header"]["building"], "camera": v["header"]["camera"], **r})
    kinds = checks(rows, plan)
    by_material = {}
    for label in LABELS:
        selected = [r for r in rows if r["key"] == label]
        if selected:
            by_material[label] = checks(selected, plan)["all"]
    return {
        "frames": len(data),
        "framesConditional": len({r["camera"] for r in rows}),
        "conditional": len(rows),
        "classOnly": fallback,
        "consistency": kinds,
        "byMaterial": by_material,
        "sensitivity": sensitivity(rows, plan),
    }


def paired_modes(data, plan):
    overlap = []
    both = []
    counts = []
    for v in data:
        a = v["result"]
        left = {n["key"]: n for n in a["quick"]["regions"]}
        right = {n["key"]: n for n in a["detailed"]["regions"]}
        head = {"building": v["header"]["building"], "camera": v["header"]["camera"]}
        counts.append(
            {
                **head,
                "changeInCount": len(right) - len(left),
                "lostMaterials": len(left.keys() - right.keys()),
                "newMaterials": len(right.keys() - left.keys()),
                "sharedLabels": len(set(left) & set(right)),
            }
        )
        for key, iou in a["overlap"].items():
            l, r = left[key], right[key]
            ok = {**head, "iou": iou, "medianShift": abs(l["median"] - r["median"])}
            overlap.append(ok)
            if "prediction" in l["full"] and "prediction" in r["full"]:
                both.append({**ok, **differences(l["full"], r["full"])})
    totals = grouped(counts, ["changeInCount", "lostMaterials", "newMaterials", "sharedLabels"], plan)
    totals["frames"] = totals.pop("regions")
    return {
        "perFrame": totals,
        "commonLabelPairs": int(sum(t["sharedLabels"] for t in counts)),
        "overlap": grouped(overlap, ["iou", "medianShift"], plan),
        "enoughPixels": grouped(both, ["iou", *SHIFTS], plan),
    }


def evaluate(base, archives):
    plan = config(base)
    ctx = context(base)
    require(
        plan["modelPlan"] == MODEL_LOCK and plan["model"] == ctx["digest"], "Wrong private correction"
    )
    camera_list = select(base, archives, plan)
    backend = code()
    rows = []
    for i, (key, building, _, light, _) in enumerate(camera_list, 1):
        record = read(base / "projected" / f"{i:02d}.json")
        require(
            record["header"]
            == {"camera": key, "building": building, "code": backend, "light": light, "plan": LOCK},
            "Changed camera or projection pipeline",
        )
        rows.append(record)
    require(len(rows) == 64, "Missing source")
    devices = defaultdict(set)
    for r in rows:
        for name, provider in r["result"]["devices"].items():
            devices[name].add(provider)
    require(
        devices["material"] == {"CUDA"}
        and all(ids == {"CPU"} for k, ids in devices.items() if k != "material"),
        "Wrong provider",
    )
    batch = [
        m[k]
        for row in rows
        for mode in ("quick", "detailed")
        for m in row["result"][mode]["regions"]
        for k in ("full", "eroded", "dilated", "matching")
        if "x" in m[k]
    ]
    if batch:
        x = np.asarray([r["x"] for r in batch], float)
        extra = np.asarray([r["extra"] for r in batch], float)
        pred = estimate(x, extra, ctx)[:, :, 2, 1]
        for value, sample in zip(pred, batch, strict=True):
            sample["prediction"] = value
    summary = {
        "protocol": LOCK,
        "model": ctx["digest"],
        "backend": backend,
        "scope": "Operational checks on original training cameras only. No reference lighting outcomes. Movement is sensitivity to different masks, not prediction error or material-model accuracy.",
        "versions": ["1.2.0", "1.8.0", "1.18.0", "1.19.0"],
        "frames": len(rows),
        "tiles": sum(row["result"]["tiles"] for row in rows),
        "peakTorchReservedMiB": max(row["peakMiB"] for row in rows),
        "providers": {name: sorted(groups) for name, groups in devices.items()},
        "checked": "All chosen frames use the original whole-image reference and default material scores. All native masks reproject exactly. The running Loki bands match the Node pathway and each used region passes luminance parity.",
        "aggregation": "Equal building, camera and region weights. Pure count totals are unweighted. Surface means child region. Consistency is the matching fraction among known MIT pixels. Percent fields use 0..100. Marked sparse under four buildings or 20 cameras.",
        "quick": mode_report(rows, "quick", plan),
        "detailed": mode_report(rows, "detailed", plan),
        "paired": paired_modes(rows, plan),
    }
    return summary


def main(base, archives, verify=False):
    data = evaluate(base, archives)
    if verify:
        frozen = read(SUMMARY)
        # Memory reservations can vary with the same models and image content.
        require(
            data["peakTorchReservedMiB"] <= 1000 and frozen["peakTorchReservedMiB"] <= 1000,
            "Memory contract",
        )
        frozen["peakTorchReservedMiB"] = data["peakTorchReservedMiB"]
        require(data == frozen, "Changed Apollo summary")
        print("Projection study matches the published summary")
    else:
        path = base / "projection-report.json"
        if path.exists():
            require(read(path) == data, "Different projection run")
        else:
            write(path, data)
    for key in ("quick", "detailed"):
        row = data[key]
        print(key, row["framesConditional"], row["conditional"], row["consistency"]["all"])
    print(data["paired"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("archives", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    main(args.base, args.archives, args.verify)
