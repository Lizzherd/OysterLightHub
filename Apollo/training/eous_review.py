"""Verify the pre-registered Eous decision using aggregate scores only.

Optionally check local weights and training provenance. No inference, images,
network access or new selections are needed. The verifier accepts neither an
unlocked candidate nor an audit performed after failed development gates.
"""

import argparse
from pathlib import Path
from statistics import mean

from eous_data import HERE, PLAN_FILE, SPLIT_DIGESTS, read, require, stamp


def expected_checks(plan, row, audit):
    limits = plan["gates"]
    g = row["gain"]
    for key, diff in g.items():
        require(abs(row["candidate"][key] - row["raw"][key] - diff) <= 1e-12, "Delta mismatch")
    precision = row["fixed"] / max(1, row["fixed"] + row["broken"])
    require(
        row["fixed"] + row["broken"] <= row["changed"] and precision == row["netPrecision"],
        "Change accounting",
    )
    result = dict(
        accuracy=g["accuracy"] >= limits["minimumMeanAccuracyGain"],
        boundary=g["f1"] >= limits["minimumContourF1Gain"],
        mIoU=g["mIoU"] >= limits["minimumMIoUGain"],
        brier=g["brier"] <= limits["maximumBrierIncrease"],
        precision=precision >= limits["minimumChangePrecision"],
        person=row["personChanges"] <= limits["maximumPersonChanges"],
        supportedClass=row["worstGuardedDelta"] >= -limits["maximumClassDrop"],
    )
    if audit:
        result["auditCI"] = all(row["interval"][k][0] > 0 for k in ("accuracy", "f1"))
    require(result == row["checks"] and all(result.values()) == row["passed"], "Inconsistent checks")
    require(
        row["images"] == 300 and all(sum(v.values()) == row["images"] for v in row["counts"].values()),
        "Incorrect image count",
    )
    return all(result.values())


def classes(plan, row, items):
    """Derive the nonperson mIoU separately, without reading any saved images."""
    require([c["id"] for c in items] == list(range(150)), "Incorrect label order")
    trusted = [c for c in items if c["images"] >= plan["gates"]["minimumSupportImages"]]
    minimum = min(c["change"] for c in trusted)
    require(
        minimum == row["worstGuardedDelta"] and len(trusted) == row["guardedClasses"],
        "Wrong class guard",
    )
    require(items[12]["change"] in (0.0, None), "Unexpected change in person IoU")
    report = {}
    for field, key in [("rawIoU", "raw"), ("newIoU", "candidate")]:
        valid = [c for c in items if c[field] is not None]
        require(
            abs(mean(c[field] for c in valid) - row[key]["mIoU"]) < 1e-10,
            "mIoU disagrees with class report",
        )
        report[key] = mean(c[field] for c in valid if c["id"] != 12)
        supported = [c for c in items if c["id"] != 12 and c["images"] > 0]
        report[key + "Annotated"] = mean(c[field] for c in supported)
        report["annotatedClasses"] = len(supported)
    return report


def verify(report, plan, job=None, pending=False):
    source = report["source"]
    lock = report["decision"]
    require(
        lock["planDigest"] == stamp(plan) and lock["splitDigest"] == stamp(source),
        "Changed plan or split",
    )
    require(
        source["content"] == SPLIT_DIGESTS and source["groups"] == dict(plan["order"]),
        "Unexpected groups",
    )
    require(report["enabled"] is False, "Candidate deployment outside this study")
    dev = report["development"]
    expected = {
        f"{kind}-{t:.2f}": (kind, t) for kind in ["linear", "neural"] for t in plan["thresholds"]
    }
    require(set(expected) | {"fixed"} == set(dev), "Unexpected candidate list")
    require(
        expected_checks(plan, dev["fixed"], False) == dev["fixed"]["passed"], "Control score mismatch"
    )
    passed = []
    for label, (kind, threshold) in expected.items():
        row = dev[label]
        require(
            row["kind"] == kind and row["threshold"] == threshold and row["raw"] == dev["fixed"]["raw"],
            "Invalid development comparison",
        )
        if expected_checks(plan, row, False):
            passed.append(label)

    def rank(label):
        g = dev[label]["gain"]
        return (g["accuracy"] + g["f1"], g["mIoU"], dev[label]["threshold"])

    selected = max(passed or expected, key=rank)
    require(selected == lock["name"] and bool(passed) == lock["pass"], "Wrong development decision")
    require(lock["stage"] == ("locked" if passed else "rejected"), "Wrong stage")
    result = dict(
        decision=selected,
        passing=passed,
        developmentNonPerson=classes(plan, dev[selected], report["developmentClasses"]),
    )
    if pending:
        require(
            passed and not report["audited"] and job is not None,
            "Expected a sealed local candidate awaiting audit",
        )
    else:
        require(report["audited"] == bool(passed), "Audit status does not match development decision")
    if report["audited"]:
        require(
            expected_checks(plan, report["audit"], True) == report["eligibleForReview"],
            "Audit result mismatch",
        )
        result["auditNonPerson"] = classes(plan, report["audit"], report["auditClasses"])
    else:
        require("audit" not in report and "auditClasses" not in report, "Audit should remain unopened")
    if job:
        require(
            lock == read(job / "lock.json") and source == read(job / "manifest.json")["audit"],
            "Wrong local directory",
        )
        require(
            (job / "audit-cache.json").exists() == report["audited"], "Inconsistent local audit cache"
        )
        kind, threshold = expected[selected]
        for variant in ["linear", "neural"]:
            weights = read(job / f"eous-{variant}.json")
            require(
                stamp(weights) == report["trainingModels"][variant]["digest"]
                and weights["planDigest"] == stamp(plan),
                "Weights changed",
            )
        data = read(job / "selected.json")
        require(
            stamp(data) == lock["candidateDigest"]
            and data == {**read(job / f"eous-{kind}.json"), "threshold": threshold},
            "Unexpected selected weights",
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?", type=Path)
    parser.add_argument(
        "--pending", action="store_true", help="Check the local decision before audit starts"
    )
    args = parser.parse_args()
    print(
        verify(
            read((args.job or HERE) / "eous_validation.json"), read(PLAN_FILE), args.job, args.pending
        )
    )
