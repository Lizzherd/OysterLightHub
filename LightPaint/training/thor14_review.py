"""Check the Thor 1.4 decision from aggregation only.

Use no original files, masks, private identifiers or GPU memory. With an
optional job folder, also verify the fitted and selected model digests.
"""

import argparse
import json
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
INDEX = "f5eff1eb8de2369f07022e35d77742b1386f1c9a42d7e6763ecf313c6adbc054"
PLAN = "eb2cfbacdd343bc93125187fdf513252fda12f4115c2d78bcabb95b6cbdd4e72"


def content(path):
    return json.loads(path.read_text("utf8"))


def stamp(x):
    return sha256(
        json.dumps(
            x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def gains(x, y):
    return [(1 - b / max(1e-8, a)) * 100 for a, b in zip(x, y, strict=True)]


def verify_score(report, spec, audit=False):
    g = spec["gates"]
    people = report["portrait"]
    public = report["public"]
    for row, d in (
        (people, 5),
        (public, 4),
        *((r["watch"], n) for r, n in ((people, 5), (public, 4)) if "watch" in r),
    ):
        a = gains(row["baseMAE"], row["mae"])
        p = gains(row["basePinball"], row["pinball"])
        check(len(a) == d == len(p) == len(row["coverage"]), "Wrong output count")
        check(
            all(isclose(x, y, abs_tol=1e-9) for x, y in zip(a, row["targetGain"], strict=True)),
            "Target MAE error",
        )
        check(
            isclose(mean(a), row["maeGain"], abs_tol=1e-9)
            and isclose(mean(p), row["quantileGain"], abs_tol=1e-9),
            "Invalid gain",
        )
        check(
            0 <= row["enabled"] <= row["supported"] <= row["regions"]
            and row["improvedGroups"] + row["regressedGroups"] <= row["groups"],
            "Incorrect population",
        )
    gate = dict(
        portraitMAE=people["maeGain"] >= g["minimumPortraitMAEGainPct"],
        portraitLuma=people["targetGain"][0] >= g["minimumPortraitLumaGainPct"],
        portraitPinball=people["quantileGain"] >= g["minimumPortraitPinballGainPct"],
        portraitTargets=min(people["targetGain"]) >= g["minimumPerTargetGainPct"],
        portraitCoverage=all(
            g["minimumCoverage"] <= v <= g["maximumCoverage"] for v in people["coverage"]
        ),
        portraitWatch=(audit and people.get("watch", {}).get("regions", 0) < 30)
        or people.get("watch", {}).get("maeGain", -999) >= g["minimumWatchGroupGainPct"],
        portraitCI=people["interval"][0] > g["minimumPairedLowerPortrait"],
        publicMAE=public["maeGain"] >= g["minimumPublicMAEGainPct"],
        publicLuma=public["targetGain"][0] >= g["minimumPublicLumaGainPct"],
    )
    rank = (2 * people["maeGain"] + people["targetGain"][0] + public["maeGain"]) / 4
    check(gate == report["checks"] and report["passed"] == all(gate.values()), "Incorrect gate outcome")
    check(isclose(rank, report["score"], abs_tol=1e-10), "Incorrect ranking")
    return all(gate.values())


def verify(report, job=None, pending=False):
    path = HERE / "thor14_plan.json"
    check(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PLAN, "Unexpected protocol")
    spec = content(path)
    fit = report["experiment"]
    lock = report["decision"]
    check(stamp(report["sources"]) == fit["index"] == lock["index"] == INDEX, "Unexpected corpus")
    check(fit["plan"] == stamp(spec), "Changed experiment")
    check(not report["enabled"], "Automatic deployment is not part of the study")
    data = report["development"]
    names = []
    for variant in spec["training"]["variants"]:
        history = fit["history"][variant]
        check([v["seed"] for v in history] == spec["training"]["seeds"], "Unexpected ensemble")
        check(
            all(len(v["lossAndAttention"]) == spec["training"]["epochs"] for v in history),
            "Wrong epoch count",
        )
        check(all(v["maximumExportGap"] < 1e-4 for v in history), "Deployment parity failed")
        names.extend(f"{variant}-{b:.2f}" for b in spec["training"]["blend"])
        if job:
            weights = content(job / (variant + ".json"))
            check(
                [stamp(w) for w in weights] == [v["weightsDigest"] for v in history],
                "Local weights differ",
            )
    check(set(names) == set(data), "Candidate list changed")
    for domain in ("portrait", "ade"):
        support = fit["training"][domain]
        check(
            sum(support["support"].values())
            == support["active"]
            <= report["counts"][domain + "-train"]["supported"],
            "Incorrect support totals",
        )
    for row in data.values():
        for field, source in [("portrait", "portrait"), ("public", "ade")]:
            check(
                row[field]["baseMAE"] == data[names[0]][field]["baseMAE"]
                and row[field]["regions"] == report["counts"][source + "-development"]["regions"],
                "Different populations",
            )
    passed = [k for k in names if verify_score(data[k], spec)]
    winner = max(passed or names, key=lambda n: data[n]["score"])
    check(winner == lock["name"] and lock["pass"] == bool(passed), "Selection mismatch")
    check(lock["stage"] == ("sealed" if passed else "rejected"), "Invalid lock")
    if pending:
        check(passed and not report["audited"] and job is not None, "Not pending")
    elif passed:
        check(report["audited"] and "audit" in report, "Missing audit")
        check(
            verify_score(report["audit"], spec, audit=True) == report["eligibleForReview"],
            "Inconsistent audit",
        )
    else:
        check(not report["audited"] and "audit" not in report, "Audit must stay closed")
    if job:
        weights = content(job / "selected.json")
        check(
            lock == content(job / "decision.json") and lock["digest"] == stamp(weights),
            "Selected model mismatch",
        )
        check(
            weights["variant"] == data[winner]["variant"] and weights["blend"] == data[winner]["blend"],
            "Invalid selected settings",
        )
        check(
            weights["heads"] == content(job / (weights["variant"] + ".json")),
            "Selected parameters differ",
        )
        if not passed:
            check(
                not any(
                    (job / k).exists()
                    for k in ["cos-audit.ndjson", "audit-masks", "portrait-audit.npz", "ade-audit.npz"]
                ),
                "Holdout opened",
            )
    if job is None and report.get("eligibleForReview"):
        artifact = content(HERE.parent / "assets" / "thor14-spatial.json")
        check(stamp(artifact) == lock["digest"], "Different installed spatial weights")
        check(
            artifact["planDigest"] == stamp(spec) and artifact["baseDigest"] == spec["sha256"],
            "Wrong runtime contract",
        )
        check(artifact["support"] == fit["training"], "Wrong support records")
        check(
            artifact["variant"] == data[winner]["variant"]
            and artifact["blend"] == data[winner]["blend"],
            "Wrong release option",
        )
        check(
            [stamp(h) for h in artifact["heads"]]
            == [h["weightsDigest"] for h in fit["history"][artifact["variant"]]],
            "Exported ensemble changed",
        )
        check(
            report["cosMasks"]["first"] == "CUDAExecutionProvider"
            and report["cosMasks"]["images"] == 244,
            "Unexpected mask provider",
        )
        parity = content(HERE / "thor14_parity.json")
        check(
            parity["digest"] == lock["digest"] and parity["split"] == "development",
            "Wrong parity model or population",
        )
        for key, field in (("portrait", "portrait"), ("ade", "public")):
            row = parity[key]
            counts = report["counts"][key + "-development"]
            check(
                row["maximumAbsoluteDifference"] < 0.001 and row["pictures"] == counts["usedImages"],
                "Feature parity incorrect",
            )
            check(
                row["enabled"] == data[winner][field]["enabled"]
                and row["supported"] == counts["supported"],
                "Inconsistent model activation",
            )
    return dict(
        candidate=winner,
        passing=passed,
        audited=report["audited"],
        eligibleForReview=report.get("eligibleForReview", False),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path, nargs="?")
    cli.add_argument("--pending", action="store_true")
    args = cli.parse_args()
    source = args.job / "result.json" if args.job else HERE / "thor14_validation.json"
    print(verify(content(source), args.job, args.pending))
