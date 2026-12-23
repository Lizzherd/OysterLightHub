"""Recompute Pyrois mixed-domain checks from locked score tables without GPU access."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pyrois as py
import pyrois_audit as audit
import pyrois_data as data
import pyrois_evaluate as metrics
import pyrois_v11_data as inputs


def passes(segment, candidate, kind, min_faces):
    d = segment["delta"][candidate]
    return bool(
        segment["detected"] >= min_faces
        and d["meanIoU"] >= (0.005 if kind == "real" else 0.0)
        and d["meanBoundaryF1"] >= 0.0
        and d["skinIoU"] >= -0.005
        and min(d["parts"].values()) >= -0.01
    )


def choose(report):
    dev = report["dev"]
    other = report["renderdev"]
    keys = [r["name"] for r in report["fit"]["candidates"]]
    audit.require(
        len(keys) == 3 and set(keys) == set(dev["delta"]) == set(other["delta"]),
        "Expected three alternatives",
    )
    passing = [k for k in keys if passes(dev, k, "real", 300) and passes(other, k, "render", 300)]

    def gains(k):
        real = dev["delta"][k]["meanIoU"]
        return min(real, other["delta"][k]["meanIoU"]), real

    return max(passing or keys, key=gains), bool(passing)


def topical(values, indices, chosen):
    matrix = {k: metrics.aggregate(v[indices].sum(0)) for k, v in values.items()}
    for row in matrix.values():
        del row["glassesIoU"], row["facewearSpill"]
    return {
        "detected": len(indices),
        "scores": matrix,
        "meanIoUGain": matrix[chosen]["meanIoU"] - matrix["base"]["meanIoU"],
    }


def visual(root, report, groups, values):
    folder = root / "v11"
    field = report.get("optionalVisualReviewSha256")
    if not field:
        return {}
    audit.require(field == data.sha(folder / "review.json"), "Missing or changed visual review")
    cues = data.read(folder / "review.json")
    audit.require(
        cues["manifest"] == data.sha(folder / "located-review.json"), "Different review ordering"
    )
    records = inputs.records(root, "review")
    result = {}
    for label in ["cosmetic", "directional"]:
        keys = {
            data.source_key(records[i]["key"]) for i in cues[label] if records[i]["det"] is not None
        }
        indices = np.flatnonzero(np.isin(groups, list(keys)))
        audit.require(len(indices) == len(keys), "Unpaired reviewed images")
        result[label] = topical(values, indices, report["choice"])
    return result


def score_tables(root, report, part):
    folder = root / "v11"
    info = report[part]
    chosen = report["choice"]
    with np.load(folder / (part + "-scores.npz"), allow_pickle=False) as f:
        values = {k: f[k] for k in f.files if k != "group"}
        groups = f["group"]
    raw = inputs.records(root, part)
    seen = [r for r in raw if r["det"] is not None]
    expected = [r["key"] if inputs.is_rendered(part) else data.source_key(r["key"]) for r in seen]
    audit.require(
        groups.tolist() == expected
        and len(groups) == len(set(groups)) == info["photoGroups"] == info["detected"],
        "Group mismatch",
    )
    audit.require(set(values) == set(info["scores"]), "Unexpected output")
    for key, v in values.items():
        audit.require(
            v.shape == (len(seen), 107) and int(v[:, :81].sum()) == info["validPixels"],
            "Wrong record size",
        )
        computed = metrics.aggregate(v.sum(0))
        audit.require(
            all(computed[k] == x for k, x in info["scores"][key].items()), "Metric mismatch"
        )
        if key != "base" and part in ("test", "rendertest"):
            info["delta"][key]["pairedIoUGain95"] = metrics.interval(values["base"], v, groups)
    if part == "test":
        report["appearance"] = visual(root, report, groups, values)
        report["photoDiagnostics"] = audit.per_photo(values["base"], values[chosen], groups)
    if part in ("light", "cover"):
        descriptions = (
            ["coolFromLeft", "coolFromRight", "warmFromLeft", "warmFromRight"]
            if part == "light"
            else ["mask", "ribbon", "fan"]
        )
        variants = np.array([inputs.intervention(r) % len(descriptions) for r in seen])
        checks = {}
        for i, name in enumerate(descriptions):
            where = variants == i
            if part == "cover":
                stats = {
                    k: metrics.aggregate(v[where].sum(0))["facewearSpill"]
                    for k, v in values.items()
                }
                checks[name] = {"count": int(where.sum()), "spill": stats}
            else:
                stats = {
                    k: metrics.aggregate(v[where].sum(0))["meanIoU"] for k, v in values.items()
                }
                checks[name] = {"count": int(where.sum()), "meanIoU": stats}
        report[part]["conditions"] = checks


def checks(report):
    name, validation = choose(report)
    audit.require(
        name == report["choice"] and validation == report["devPassed"],
        "Validation decision changed",
    )
    test = report["test"]
    syn = report["rendertest"]
    cover = report["cover"]
    light = report["light"]
    result = {
        "development": validation,
        "real": passes(test, name, "real", 1200),
        "realPaired": test["delta"][name]["pairedIoUGain95"][0] > 0,
        "render": passes(syn, name, "render", 1000),
        "renderPaired": syn["delta"][name]["pairedIoUGain95"][0] >= 0,
        "glasses": syn["counts"]["glassesFrames"] >= 30
        and syn["delta"][name]["glassesIoU"] >= -0.003,
        "simulatedCover": cover["counts"]["facewearFrames"] >= 250
        and cover["delta"][name]["facewearSpill"] <= 0.0025,
        "shiftedLight": light["detected"] >= 250
        and light["delta"][name]["meanIoU"] >= 0
        and light["delta"][name]["meanBoundaryF1"] >= 0,
    }
    for group in ["cosmetic", "directional"]:
        visual = report["appearance"].get(group)
        result[group] = bool(visual and visual["detected"] >= 30 and visual["meanIoUGain"] >= 0)
    return result


def inspect_public(report, *, package=True):
    inputs.check()
    audit.require(
        report["protocol"] == inputs.LOCK and report["version"] == inputs.VERSION,
        "Protocol mismatch",
    )
    audit.require(
        not report["runtimeDefault"] and report["realFacewearEvidence"] is False,
        "Unsupported deployment",
    )
    audit.require(report["gates"] == checks(report), "Decision changed")
    audit.require(
        report["experimentalPass"] == all(report["gates"].values()), "Wrong experimental status"
    )
    name = report["choice"]
    audit.require(
        any(
            q["name"] == name and q["sha256"] == report["frozenSha256"]
            for q in report["fit"]["candidates"]
        ),
        "Fit changed",
    )
    for part in ["dev", "renderdev", "test", "rendertest", *inputs.VIEWS]:
        table = report[part]
        if table["provider"] == "CPU" and part in ("rendertest", *inputs.VIEWS):
            parity = table["device"]["matchedCuda"]
            audit.require(
                parity["frames"] == 24 and max(parity["maxAbsoluteError"].values()) <= 0.0005,
                "Unverified CPU agreement",
            )
        else:
            audit.require(table["provider"] == "CUDA", "Provider fallback")
        audit.require(
            table["images"] == table["detected"] + table["counts"].get("noDetection", 0),
            "Missing detection count",
        )
        if part not in ("dev", "renderdev"):
            audit.require(
                table["confirmedSha256"] == report["frozenSha256"], "Holdout checkpoint mismatch"
            )
            audit.require(set(table["scores"]) == {"base", "prior", name}, "Extra holdout model")
        for k, v in table["scores"].items():
            iou = np.mean([point["iou"] for point in v["parts"].values()])
            audit.require(abs(iou - v["meanIoU"]) < 1e-10, "Wrong macro average")
            if k == "base":
                continue
            for metric in ("meanIoU", "meanBoundaryF1", "skinIoU"):
                audit.require(
                    v[metric] - table["scores"]["base"][metric] == table["delta"][k][metric],
                    "Delta drift",
                )
    if package:
        audit.require(
            py.EXPERIMENTS.get(inputs.VERSION) == report["frozenSha256"], "Wrong experiment"
        )
        audit.require(
            py.load() is None and py.load(experiment=inputs.VERSION) is not None,
            "Unexpected activation",
        )
    return {"choice": name, "checks": report["gates"], "default": False}


def gather(root):
    folder = root / "v11"
    report = data.read(folder / "selection.json")
    h = report["frozenSha256"]
    audit.require(h == data.sha(folder / "frozen.json"), "Different experiment")
    source = data.read(folder / "splits.json")
    report["source"] = {k: v for k, v in source.items() if k != "groups"}
    report["priorSha256"] = py.EXPERIMENTS["1.0.0-rc.1"]
    for part in ["dev", "renderdev", "test", "rendertest", *inputs.VIEWS]:
        if part not in report:
            report[part] = data.read(folder / (part + "-confirmation.json"))
        score_tables(root, report, part)
    report["gates"] = checks(report)
    report["experimentalPass"] = all(report["gates"].values())
    report["runtimeDefault"] = False
    report["realFacewearEvidence"] = False
    print(inspect_public(report, package=False))
    data.write(folder / "pyrois_v11_validation.json", report)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--private", type=Path)
    params = args.parse_args()
    if params.private:
        gather(params.private)
    else:
        print(inspect_public(data.read(data.HERE / "pyrois_v11_validation.json")))
