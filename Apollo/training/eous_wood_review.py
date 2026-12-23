"""Verify the aggregate grass and tree experiment independent of local photos.

Full retraining requires an existing study with Eous demo, prior identity lists,
HD urban manifest and installed weights. From Apollo/training use a private ROOT.

node eous_hd_woodland.js ROOT
python eous_wood_data.py ROOT
python eous_wood_views.py ROOT prepare --device cpu
python eous_wood_fit.py ROOT inputs
python eous_wood_fit.py ROOT cpu-check
python eous_wood_fit.py ROOT fit --device cuda
python eous_wood_fit.py ROOT cpu-compare
python eous_wood_fit.py ROOT select

The CPU run and device comparison are diagnostic only. If and only if selection
passes both development resolutions, open the independent sequences once.

python eous_wood_views.py ROOT audit --device cpu
python eous_wood_fit.py ROOT audit
python eous_wood_review.py ROOT/eous-hd/wood/result.json

The optional eous_hd_transfer.py ROOT command uses development only and does
not influence selection. Its two populations have different annotation rules.
"""

import argparse
from pathlib import Path

from eous_wood_data import HERE, PLAN, np, read, require, spec, stamp
from eous_wood_fit import decide


def check(record, control, *, audit):
    require(set(record["resolutions"]) == set(control) == {"1800", "1920"}, "Unexpected input sizes")
    passes = []
    scores = []
    for name, row in record["resolutions"].items():
        for test in (row, control[name]):
            a, b, d = test["baseline"], test["candidate"], test["delta"]
            require(
                set(a) == set(b) == set(d)
                and all(np.allclose(np.asarray(b[k]) - a[k], d[k]) for k in d),
                "Changed score",
            )
            require(
                test["groups"] == len(test["sequences"]) and test["images"] >= test["groups"] >= 1,
                "Wrong sequence counts",
            )
            for point in (a, b):
                require(
                    len(point["iou"]) == 3 and np.isclose(np.mean(point["iou"]), point["meanIoU"]),
                    "Wrong mean IoU",
                )
        result = decide(row.copy(), control[name], audit=audit)
        require(all(result[k] == row[k] for k in ("checks", "score", "passed")), "Inconsistent gate")
        passes.append(row["passed"])
        scores.append(row["score"])
    require(record["passed"] == all(passes) and record["score"] == min(scores), "Resolution mismatch")


def sensitivity(report, comparison):
    """Check device sensitivity summaries without reinterpreting training results as audit."""
    fit = report["training"]
    cpu = comparison["cpu"]
    cfg = spec()["training"]
    require(
        cpu["provider"] == "cpu" and fit["provider"] == "cuda" and comparison["planned"] == PLAN,
        "Incorrect provider pair",
    )
    require(
        fit["frames"] == cpu["frames"] and fit["samples"] == cpu["samples"] == comparison["samples"],
        "Unpaired inputs",
    )
    require(set(comparison["metrics"]) == set(cfg["variants"]), "Missing device comparison")
    for kind, row in comparison["metrics"].items():
        trace = cpu["history"][kind]
        require(len(trace["bce"]) == cfg["epochs"] and trace["maximumGap"] < 3e-6, "Invalid control fit")
        require(
            trace["bce"][-1] == row["cpuLoss"] and fit["history"][kind]["bce"][-1] == row["cudaLoss"],
            "Changed device loss",
        )
        require(
            0 <= row["meanAbsoluteGap"] <= 1 and 0 <= row["p95AbsoluteGap"] <= 1,
            "Unexpected probability differences",
        )
        require(
            set(row["decisions"]) == {str(x) for x in cfg["thresholds"]}
            and all(0 <= v <= 1 for v in row["decisions"].values()),
            "Wrong thresholds",
        )
    return max(max(row["decisions"].values()) for row in comparison["metrics"].values())


def verify(report):
    design = spec()
    require(
        report["version"] == design["id"] and report["design"] == design and report["enabled"] is False,
        "Unexpected model",
    )
    fit = report["training"]
    lock = report["lock"]
    counts = report["index"]["counts"]
    cfg = design["training"]
    require(
        fit["frames"] == counts["train"]
        and 0 < fit["usable"] <= fit["frames"]
        and 0 < fit["samples"] <= fit["usable"] * cfg["perImage"],
        "Incorrect sample summary",
    )
    for kind in cfg["variants"]:
        row = fit["history"][kind]
        require(
            row["maximumGap"] < 3e-6
            and len(row["bce"]) == cfg["epochs"]
            and np.isfinite(row["bce"]).all(),
            "Head trace inconsistent",
        )
    dev = report["development"]
    expected = {f"{k}-{t:.2f}" for k in cfg["variants"] for t in cfg["thresholds"]}
    require(
        set(dev) == expected and lock["protocol"] == PLAN and lock["decision"] == stamp(dev),
        "Changed study",
    )
    for key, scores in dev.items():
        check(scores, report["researchLinear"], audit=False)
        require(
            key == f"{scores['kind']}-{scores['threshold']:.2f}"
            and all(row["images"] == counts["development"] for row in scores["resolutions"].values()),
            "Incorrect development cohort",
        )
    eligible = [k for k in dev if dev[k]["passed"]]
    best = max(eligible or list(dev), key=lambda k: dev[k]["score"])
    require(best == lock["name"] and lock["passed"] == bool(eligible), "Incorrect decision")
    tested = False
    if report["audited"]:
        selected = report["confirmation"]
        require(
            lock["passed"]
            and all(dev[best][key] == selected[key] for key in ("kind", "threshold"))
            and all(row["images"] == counts["audit"] for row in selected["resolutions"].values()),
            "Wrong challenge head",
        )
        check(selected, report["researchLinearConfirmation"], audit=True)
        tested = selected["passed"]
    else:
        require("confirmation" not in report, "Unexpected audit")
    return dict(
        version=design["id"],
        development=bool(eligible),
        audited=report["audited"],
        confirmed=tested,
        enabled=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path, nargs="?", default=HERE / "eous_wood_validation.json")
    print(verify(read(cli.parse_args().report)))
