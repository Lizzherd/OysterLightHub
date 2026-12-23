"""Validate private split information or check repository reports without raw photos."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import pyrois as py
import pyrois_data as data
import pyrois_evaluate as metrics


def normalized(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def require(flag, reason):
    if not flag:
        raise ValueError(reason)


def audit_private(root):
    plan = normalized(HERE / "pyrois_plan.json")
    images = set()
    photos = set()
    masks = set()
    groups = {}
    for part in ["train", "val", "test", "synthetic"]:
        rows = data.rows(root, part)
        actual = data.read(root / f"located-{part}.json")
        require(
            actual["source"] == part and actual["detector"] == data.LOCATOR, "Untrusted detector"
        )
        require(
            rows == [{k: v for k, v in r.items() if k != "det"} for r in actual["rows"]],
            "Locations not aligned",
        )
        image = {r["image"] for r in rows}
        mask = {r["mask"] for r in rows}
        source = {
            data.source_key(r["key"]) if part != "synthetic" else "render/" + r["key"] for r in rows
        }
        require(len(rows) == len(image) and not images & image, "Shared photo digest")
        require(not photos & source, "Shared photograph origin")
        require(not masks & mask, "Shared annotation bytes")
        if part != "test":
            require(len(rows) == len(source), "Repeated training or development photograph")
        groups[part] = {
            "rows": len(rows),
            "sourcePhotos": len(source),
            "localized": actual["detected"],
            "manifestSha256": normalized(root / f"located-{part}.json"),
        }
        images.update(image)
        photos.update(source)
        masks.update(mask)
    result = {
        "protocol": plan,
        "splitChecks": groups,
        "allFrames": len(images),
        "uniqueSources": len(photos),
        "sourceIsolation": True,
        "identityIsolation": False,
    }
    data.write(root / "isolation.json", result)
    return result


def per_photo(base, adjusted, keys):
    """Diagnostic only. Equal weight for each distinct photo with visible parts."""
    index = np.unique(keys, return_inverse=True)[1]
    groups = int(index.max()) + 1

    def by_group(rows):
        confusion = np.zeros((groups, 9, 9), dtype=np.int64)
        np.add.at(confusion, index, rows[:, :81].reshape(-1, 9, 9))
        hit = np.diagonal(confusion, axis1=1, axis2=2)
        correct = hit[:, metrics.PARTS]
        union = (confusion.sum(1) + confusion.sum(2) - hit)[:, metrics.PARTS]
        support = confusion.sum(2)[:, metrics.PARTS]
        return support, correct / np.maximum(1, union)

    support, first = by_group(base)
    paired, second = by_group(adjusted)
    require(np.array_equal(support, paired), "Reference mask changed")
    visible = support > 0
    eligible = visible.any(1)
    change = np.sum((second - first) * visible, axis=1)
    change = change[eligible] / visible.sum(1)[eligible]
    return {
        "photos": groups,
        "scorable": len(change),
        "improved": int((change > 1e-10).sum()),
        "worse": int((change < -1e-10).sum()),
        "dropOverTwoPoints": int((change < -0.02).sum()),
        "quantiles5_50_95": np.quantile(change, [0.05, 0.5, 0.95]).tolist() if len(change) else [],
    }


def audit_staged(root):
    result = data.read(root / "pyrois_validation.json")
    private = audit_private(root)
    require(private["protocol"] == result["protocol"], "Changed protocol")
    require(data.sha(root / "frozen.json") == result["frozenSha256"], "Wrong checkpoint")
    require(data.read(root / "fit.json") == result["fit"], "Wrong fit")
    require(data.sha(root / "samples.json") == result["fit"]["features"], "Wrong samples")
    require(
        result["training"]["manifest"] == private["splitChecks"]["train"]["manifestSha256"],
        "Unmatched training split",
    )
    for entry in result["fit"]["candidates"]:
        require(
            data.sha(root / "candidates" / (entry["name"] + ".json")) == entry["sha256"],
            "Incorrect candidate",
        )
    if result["qualified"]:
        source = data.read(root / "frozen.json")
        source.update(version="1.0.0", accepted=True)
        deployed = root / "pyrois-adapter.json"
        require(data.read(deployed) == source, "Release changed after evaluation")
        require(data.sha(deployed) == result["candidateReleaseSha256"], "Release digest mismatch")
        require(py.compile_model(source) is not None, "Invalid release package")
    for part in ["validation", "test", "synthetic"]:
        key = "val" if part == "validation" else part
        segment = result[part]
        record = private["splitChecks"][key]
        require(
            record["rows"] == segment["images"] and record["localized"] == segment["detected"],
            "Wrong support",
        )
        with np.load(root / f"{key}-scores.npz", allow_pickle=False) as a:
            require(set(a.files) == set(segment["scores"]) | {"group"}, "Unexpected score table")
            require(len(set(a["group"])) == segment["photoGroups"], "Mismatched source count")
            if key == "test":
                private["photoDiagnostics"] = per_photo(a["base"], a[result["choice"]], a["group"])
            for name, given in segment["scores"].items():
                raw = a[name]
                require(raw.shape == (segment["detected"], 107), "Broken confusion table")
                computed = metrics.aggregate(raw.sum(0))
                require(int(raw[:, :81].sum()) == segment["validPixels"], "Invalid pixel count")
                for metric, value in given.items():
                    require(value == computed[metric], "Aggregate does not match raw score table")
                if name != "base" and key != "synthetic":
                    ci = metrics.interval(a["base"], raw, a["group"])
                    require(
                        np.allclose(ci, segment["delta"][name]["pairedIoUGain95"], atol=1e-12),
                        "CI drift",
                    )
    return private


def audit_public(report, *, runtime=True):
    require(report["version"] == data.VERSION, "Unexpected report version")
    require(report["protocol"] == normalized(HERE / "pyrois_plan.json"), "Wrong plan digest")
    require(
        report["training"]["protocol"] == report["fit"]["protocol"] == report["protocol"],
        "Protocol drift",
    )
    require(report["training"]["provider"] == "CUDA", "Unexpected sampling provider")
    require(
        sum(report["training"]["classes"]) == report["training"]["pixels"], "Wrong class support"
    )
    rules = metrics.GATES
    valid = report["validation"]
    weights = {row["name"]: row["sha256"] for row in report["fit"]["candidates"]}
    require(
        set(weights) == set(valid["delta"]) == {"h0-50", "h0-100", "h32-50", "h32-100"},
        "Unplanned candidates",
    )
    candidates = [
        k for k, d in valid["delta"].items() if metrics.real_gate(d, valid["detected"], test=False)
    ]
    choice = max(candidates or list(valid["delta"]), key=lambda k: valid["scores"][k]["meanIoU"])
    require(choice == report["choice"], "Validation selection drifted")
    require(weights[choice] == report["frozenSha256"], "Selected weight changed")
    require(report["runtimeDefault"] is False, "Premature enablement")
    require(
        report["test"]["confirmedSha256"]
        == report["synthetic"]["confirmedSha256"]
        == report["frozenSha256"],
        "Wrong holdout candidate",
    )
    test = report["test"]["delta"][choice]
    rendered = report["synthetic"]
    synthetic = rendered["delta"][choice]
    checks = {
        "validation": bool(candidates),
        "test": metrics.real_gate(test, report["test"]["detected"], test=True),
        "testPairedLowerBound": test["pairedIoUGain95"][0] > rules["minimumBootstrapLow"],
        "glassesSupport": rendered["counts"]["glassesFrames"] >= rules["minimumSyntheticGlasses"],
        "facewearSupport": rendered["counts"]["facewearFrames"]
        >= rules["minimumSyntheticFacewear"],
        "glasses": synthetic["glassesIoU"] >= -rules["maximumGlassesDrop"],
        "facewear": synthetic["facewearSpill"] <= rules["maximumSpillIncrease"]
        if synthetic["facewearSpill"] is not None
        else None,
    }
    require(
        checks == report["gates"] and all(checks.values()) == report["qualified"],
        "Acceptance mismatch",
    )
    require(
        (synthetic["facewearSpill"] is None) == (rendered["counts"]["facewearPixels"] == 0),
        "Missing denominator",
    )
    for part in ["validation", "test", "synthetic"]:
        table = report[part]
        require(table["provider"] == "CUDA", "CPU fallback")
        require(
            table["images"] == table["detected"] + table["counts"].get("noDetection", 0),
            "Coverage mismatch",
        )
        require(set(table["scores"]) == set(table["delta"]) | {"base"}, "Missing paired result")
        if part != "validation":
            require(set(table["delta"]) == {choice}, "Holdout leakage")
        for name, values in table["scores"].items():
            ious = [p["iou"] for p in values["parts"].values()]
            average = np.mean(ious)
            require(len(ious) == 6 and abs(average - values["meanIoU"]) < 1e-10, "mIoU aggregation")
            if name != "base":
                change = metrics.compare(
                    {"glassesIoU": 0.0, "facewearSpill": 0.0, **table["scores"]["base"]},
                    {"glassesIoU": 0.0, "facewearSpill": 0.0, **values},
                )
                if part != "synthetic":
                    del change["glassesIoU"], change["facewearSpill"]
                require(
                    all(table["delta"][name][k] == v for k, v in change.items()),
                    "Inconsistent reported changes",
                )
                require(
                    abs(
                        average
                        - table["scores"]["base"]["meanIoU"]
                        - table["delta"][name]["meanIoU"]
                    )
                    < 1e-10,
                    "Delta mismatch",
                )
    if runtime:
        if report["qualified"]:
            require(py.WEIGHT_SHA == report["candidateReleaseSha256"], "Wrong reviewed release")
            require(py.load() is not None, "Missing or incompatible reviewed adapter")
        else:
            require(not py.WEIGHT_SHA and py.load() is None, "Unqualified candidate in use")
            require(
                py.EXPERIMENTS.get(report["version"]) == report["frozenSha256"],
                "Wrong opt-in digest",
            )
            require(py.load(experiment=report["version"]) is not None, "Opt-in candidate missing")
    return {"candidate": choice, "qualified": report["qualified"], "runtimeDefault": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path)
    p.add_argument("--only-splits", action="store_true")
    args = p.parse_args()
    if args.only_splits:
        print(audit_private(args.private))
        return
    if args.private:
        print(audit_staged(args.private))
        print(audit_public(data.read(args.private / "pyrois_validation.json"), runtime=False))
    else:
        print(audit_public(data.read(HERE / "pyrois_validation.json")))


if __name__ == "__main__":
    main()
