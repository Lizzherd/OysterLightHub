"""Check the aggregate Phlegon diagnostics against the frozen release.

No model packages, photographs or other training artifacts required.
"""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify(folder):
    def read(file):
        raw = (folder / file).read_text("utf8")
        if re.search(r"(?i)https?://|\.jpg|\.png|\.npz|\\\\Users\\\\", raw):
            raise ValueError("Unexpected local data in audit")
        return json.loads(raw)

    ref = json.loads((HERE / "phlegon-validation.json").read_text("utf8"))
    digest = sha256((HERE.parent / "assets" / "phlegon-adapter.json").read_bytes()).hexdigest()
    primary = read("phlegon_audit.json")
    views = read("phlegon_audit_views.json")
    sweep = read("phlegon_audit_lights.json")

    def check(ok, reason):
        if not ok:
            raise ValueError(reason)

    check(
        all(a["adapterSha256"] == digest for a in (primary, views, sweep))
        and digest == ref["candidateSha256"],
        "Adapter changed",
    )
    fit = primary["refit"]
    check(
        fit["eligibleClasses"] == ref["training"]["fittedClasses"]
        and fit["maxAbsScoreGap"] < 1e-4
        and fit["maxAbsCoefficientGap"] < 1e-4,
        "Refit mismatch",
    )
    check(set(fit["buildings"]) == set(ref["audit"]["buildingScenes"]["train"]), "Building overlap")
    check(
        sum(b["pixels"] for b in fit["buildings"].values()) == ref["training"]["acceptedPixels"],
        "Missing held-out predictions",
    )
    for key in ("validation", "test"):
        a = primary[key]
        b = ref[key]["accepted"]
        check(a["scenes"] == sum(ref["audit"]["buildingScenes"][key].values()), "Scene count changed")
        check(
            a["pixels"] == b["pixels"] and abs(a["relativeGain"] - b["relativeBrierGain"]) < 1.0e-10,
            "Cache scores differ",
        )
        check(
            a["thresholds"]["0.80"]["newPixels"] == b["candidate"]["trustedPixels"],
            "Changed trust threshold",
        )
        check(
            abs(
                a["thresholds"]["0.80"]["rawTopNAccuracy"]
                - ref[key]["postHocMatchedCoverage"]["baselineTopNAccuracy"]
            )
            < 1.0e-10,
            "Matched coverage differs",
        )
        check(a["improvedScenes"] + a["regressedScenes"] <= a["scenes"], "Scene counting error")
    check(views.get("experiment") == "OYSTER_PHLEGON_ADAPTER", "Expected direct experiment switch")
    deployment = views["deployment"]
    n = primary["test"]["scenes"]
    check(
        deployment["identicalMasks"] == deployment["viewsScanned"] == views["views"] == n * 2,
        "Missing live comparison",
    )
    check(
        views["cachedGridComparison"]["sampledPixels"] == ref["test"]["allMappedPixels"]["pixels"],
        "Incorrect sample size",
    )
    check(
        deployment["viewsWithChangedScores"] <= deployment["viewsWithZone"] <= n * 2,
        "Unexpected update count",
    )
    check(
        deployment["newCertain"] + deployment["newUncertain"] <= deployment["suggestions"],
        "Unexpected suggestion count",
    )
    live = views["liveSample"]
    check(
        live["adjusted"]["pixels"] <= live["activeZone"]["pixels"] <= live["accepted"]["pixels"],
        "Changed pixels outside eligible zone",
    )
    independent = sweep["unselected"]
    check(
        independent["views"] == 23 * n and sweep["referencePairSameLocations"]["views"] == 2 * n,
        "Missing light directions",
    )
    check(
        sum(v["scenes"] for v in independent["byDirection"].values()) == 23 * n
        and sum(v["pixels"] for v in independent["byDirection"].values()) == independent["pixels"],
        "Incorrect sample weighting",
    )
    check(
        independent["stableAcceptedLabel"]
        <= independent["alwaysAccepted"]
        <= independent["fixedLocations"]
        and independent["fixedLocations"] * 23 == independent["sampledPixels"],
        "Incorrect paired locations",
    )
    print("Phlegon post-hoc checks passed for", n, "scenes and", n * 25, "views")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=HERE)
    verify(cli.parse_args().folder)
