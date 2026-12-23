"""Verify summary-only HD decisions without local source photos, GPU or model files.

An independent fit needs the private Eous 1.0 source lists, older benchmark
identities and local backbone in addition to the public A2D2 files. From
Apollo/training, replace ROOT with a private study directory and run in order.

node eous_hd_fetch.js ROOT
python eous_hd_data.py ROOT
python eous_hd_views.py ROOT prepare --device cpu
python eous_hd_fit.py ROOT fit --device cuda
python eous_hd_fit.py ROOT select

Only after passing on development, fetch the sealed masks and confirm once.

node eous_hd_fetch.js ROOT audit
python eous_hd_views.py ROOT audit --device cpu
python eous_hd_fit.py ROOT audit
python eous_hd_review.py ROOT/eous-hd/result.json
python eous_hd_replay.py ROOT

The last step validates the local decision on frozen development views.
Optional --device cpu or --device cuda repeats actual scene inference.
"""

import argparse
from pathlib import Path

from eous_hd_data import HERE, PLAN_SHA, np, plan, read, require, stamp
from eous_hd_metrics import decide


def check(resolutions, control, *, audit=False):
    require(set(resolutions) == set(control) == {"1920", "1800"}, "Need both full-frame sizes")
    passes = []
    scores = []
    for size, row in resolutions.items():
        for item in (row, control[size]):
            base, estimate, change = item["reference"], item["proposed"], item["delta"]
            require(set(base) == set(estimate) == set(change), "Missing metric")
            require(
                all(np.allclose(np.asarray(estimate[k]) - base[k], change[k]) for k in base),
                "Incorrect deltas",
            )
            for sample in (base, estimate):
                require(
                    len(sample["iou"]) == 3 and np.isclose(np.mean(sample["iou"]), sample["meanIoU"]),
                    "Incorrect class scores",
                )
            require(item["images"] >= item["groups"] >= item["dates"] > 0, "Sequence mismatch")
            for bounds in item["interval"].values():
                require(
                    len(bounds) == 2 and np.all(np.asarray(bounds[0]) <= bounds[1]), "Unordered interval"
                )
        rebuilt = decide(row.copy(), control[size], audit=audit)
        require(all(rebuilt[k] == row[k] for k in ["passed", "checks", "score"]), "Incorrect HD gate")
        passes.append(rebuilt["passed"])
        scores.append(rebuilt["score"])
    return all(passes), min(scores)


def verify(report):
    design = plan()
    require(
        report["version"] == design["id"] and report["design"] == design and report["enabled"] is False,
        "Unexpected deployment or protocol",
    )
    cfg = design["training"]
    training = report["training"]
    options = report["development"]
    lock = report["lock"]
    require(
        training["frames"] == report["index"]["counts"]["train"]
        and 0 < training["usable"] <= training["frames"]
        and 0 < training["samples"] <= training["usable"] * cfg["perImage"],
        "Wrong sample counts",
    )
    for key in cfg["variants"]:
        row = training["history"][key]
        require(
            row["maximumGap"] < 3e-6
            and len(row["bce"]) == cfg["epochs"]
            and np.isfinite(row["bce"]).all(),
            "Incorrect training record",
        )
    expected = {f"{k}-{t:.2f}" for k in cfg["variants"] for t in cfg["thresholds"]}
    require(
        set(options) == expected
        and lock["protocol"] == PLAN_SHA
        and lock["development"] == stamp(options),
        "Missing candidates",
    )
    for key, row in options.items():
        passed, score = check(row["resolutions"], report["researchLinear"])
        require(
            row["passed"] == passed
            and row["score"] == score
            and key == f"{row['kind']}-{row['threshold']:.2f}",
            "Wrong decision",
        )
        require(
            all(
                r["images"] == report["index"]["counts"]["development"]
                for r in row["resolutions"].values()
            ),
            "Unequal development populations",
        )
    accepted = [k for k, r in options.items() if r["passed"]]
    pick = max(accepted or list(options), key=lambda k: options[k]["score"])
    require(lock["name"] == pick and lock["passed"] == bool(accepted), "Selected head changed")
    confirmed = False
    if report["audited"]:
        row = report["confirmation"]
        require(
            lock["passed"]
            and row["kind"] == options[pick]["kind"]
            and row["threshold"] == options[pick]["threshold"],
            "Audit mismatch",
        )
        confirmed, score = check(row["resolutions"], report["researchLinearConfirmation"], audit=True)
        require(
            row["passed"] == confirmed
            and row["score"] == score
            and all(
                r["images"] == report["index"]["counts"]["audit"] for r in row["resolutions"].values()
            ),
            "Wrong audit decision",
        )
    else:
        require("confirmation" not in report, "Unexpected audit output")
    return dict(
        version=design["id"],
        development=bool(accepted),
        audited=report["audited"],
        confirmed=confirmed,
        enabled=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path, nargs="?", default=HERE / "eous_hd_validation.json")
    print(verify(read(cli.parse_args().report)))
