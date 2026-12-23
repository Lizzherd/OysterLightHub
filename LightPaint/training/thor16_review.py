"""Recalculate the frozen Thor 1.6 gates without images, model sessions or training caches.

Reported paired intervals come from the frozen per-group bootstrap. Their
bounds are checked, not regenerated from these aggregate-only statistics.

The standalone report check needs Python, NumPy, OpenCV and Pillow. Relearning
requires the private historical manifests, public images and weights. Run the
following from LightPaint/training, substituting the private study path for ROOT.

python thor16_data.py ROOT
python thor16_cache.py ROOT future --groups future-a future-b future-c future-d
python thor16_check.py ROOT
python thor16_cache.py ROOT public
python thor16_cache.py ROOT scene --device cpu
python thor16_cache.py ROOT measure
python thor16_train.py ROOT fit --device cuda
python thor16_train.py ROOT select
python thor16_compare.py ROOT

Only when selection was successful, use the following once in the original
frozen order. Resume interrupted CPU precomputation with the same command.

python thor16_cache.py ROOT scene --audit --device cpu --limit 118
python thor16_cache.py ROOT scene --audit --device cpu --limit 78
python thor16_cache.py ROOT scene --audit --device cuda
python thor16_cache.py ROOT measure --audit
python thor16_panel.py ROOT --device cpu
python thor16_train.py ROOT audit
python thor16_review.py ROOT/thor15/apollo/result.json

The prospective portraits, original claims and the holdout manifest are not
shipped. Reproduction from this repository alone covers aggregate gates and
synthetic behaviour, not a fresh fit. Neither command opts the application in.
"""

import argparse
from pathlib import Path

import numpy as np
from thor16_check import PROOF
from thor16_data import CLASSES, FUTURE, HERE, INDEX, PLAN, old, plan, require
from thor16_model import CONTROLS, DOMAINS


def check(row, domain, *, audit=False, panel=False):
    limits = plan()["gates"]
    n = row["groups"]
    count = row["regions"]
    require(
        domain in DOMAINS and 0 <= n <= count and 0 <= row["covered"] <= row["use"] <= count,
        "Invalid denominators",
    )
    if not n:
        require(
            not row["passed"]
            and count == 0
            and row["score"] == -1e6
            and row["checks"] == {"support": False},
            "Empty group",
        )
        return
    dim = 5 if domain == "portrait" else 4

    def vec(values, *, bounded=False):
        x = np.asarray(values)
        require(
            x.shape == (dim,)
            and np.isfinite(x).all()
            and (x >= 0).all()
            and (not bounded or (x <= 1).all()),
            "Bad metric vector",
        )
        return x

    require(set(row["controls"]) == set(CONTROLS), "Missing control")
    flags = dict(
        support=row["covered"] >= limits["panelMinCovered"] if panel else n >= limits["minimumGroups"]
    )
    scores = []
    vec(row["coverage"], bounded=True)
    for name, r in row["controls"].items():
        vec(r["referenceCoverage"], bounded=True)
        change = old.change(vec(row["MAE"]), vec(r["referenceMAE"]))
        pin = float(old.change(vec(row["pinball"]), vec(r["referencePinball"])).mean())
        score = float(change.mean())
        require(
            np.allclose(change, r["targetGain"], atol=1e-9, rtol=1e-9)
            and np.isclose(pin, r["pinballGain"])
            and np.isclose(score, r["meanGain"]),
            "Inconsistent relative error",
        )
        scores.append(score)
        if name == "1.4.0":
            for interval in (r["paired95"], r["luma95"]):
                require(
                    len(interval) == 2 and np.isfinite(interval).all() and interval[0] <= interval[1],
                    "Invalid confidence interval",
                )
            if panel:
                flags.update(mean=score > 0, luma=float(change[0]) > 0)
            elif audit:
                flags["paired"] = r["paired95"][0] > limits["minLower95"]
        if not panel:
            flags[name + "Mean"] = score >= limits["minMAE"]
            flags[name + "Luma"] = float(change[0]) >= limits["minLuma"]
            flags[name + "Pinball"] = pin >= limits["minPinball"]
            flags[name + "Targets"] = float(change.min()) >= limits["minTarget"]
    require(
        flags == row["checks"]
        and all(flags.values()) == row["passed"]
        and np.isclose(min(scores), row["score"]),
        "Inconsistent gate",
    )


def both(record, *, audit=False):
    rows = record["sets"]
    require(set(rows) == set(DOMAINS), "Provenance incomplete")
    for domain, row in rows.items():
        check(row, domain, audit=audit)
    require(
        all(r["passed"] for r in rows.values()) == record["passed"]
        and np.isclose(min(r["score"] for r in rows.values()), record["score"]),
        "Inconsistent domain aggregation",
    )


def verify(report):
    spec = plan()
    cfg = spec["training"]
    lock = report["lock"]
    fit = report["fitting"]
    require(
        report["enabled"] is False and report["version"] == spec["id"] and report["protocol"] == spec,
        "Research only",
    )
    require(
        fit["plan"] == lock["protocol"] == PLAN
        and fit["index"] == INDEX
        and old.sha(fit["identities"]) == PROOF
        and report["independent"]["photos"] == fit["identities"]["photos"]
        and report["independent"]["groups"] == fit["identities"]["publishers"]
        and lock["stage"] == "sealed"
        and lock["future"] == FUTURE
        and lock["trained"] == old.sha(fit)
        and lock["development"] == old.sha(report["development"]),
        "Unexpected lock",
    )
    require(
        set(fit["history"]) == set(cfg["variants"]) and set(fit["support"]) == set(DOMAINS),
        "Incomplete trace",
    )
    for mode, rows in fit["history"].items():
        require(
            [x["seed"] for x in rows] == cfg["seeds"]
            and all(
                x["parameters"] == (30 if mode == "affine" else 110)
                and x["numpyGap"] < 1e-5
                and len(x["loss"]) == cfg["epochs"]
                and np.isfinite(x["loss"]).all()
                for x in rows
            ),
            "Invalid fit",
        )
    require(
        fit["support"]["portrait"]["assigned"] == {k: cfg["maxRowsPerClass"] for k in CLASSES},
        "Inconsistent class budgets",
    )
    for domain, info in fit["support"].items():
        require(
            0 < info["groups"] <= info["active"] <= info["regions"]
            and sum(info["classActive"].values()) == info["active"]
            and info["images"] <= report["counts"][domain]["train"],
            "Invalid fit population",
        )
    expected = {f"{mode}-{strength:.2f}" for mode in cfg["variants"] for strength in cfg["blend"]}
    selected = {}
    require(
        set(report["development"]) == set(report["controls"]) == set(CLASSES), "Unexpected categories"
    )
    for key, options in report["development"].items():
        require(set(options) == expected, "Missing candidate")
        for name, row in options.items():
            require(name == f"{row['mode']}-{row['strength']:.2f}", "Head mismatch")
            both(row)
        ok = [k for k, r in options.items() if r["passed"]]
        best = max(ok or list(options), key=lambda k: options[k]["score"])
        if ok:
            selected[key] = best
        extra = report["controls"][key]
        require(extra["key"] == best, "Wrong ablation")
        both(extra["fixedQuarterProxy"])
        both(extra["scrambled"])
    require(selected == lock["selected"], "Selection differs")
    if not report["audited"]:
        require("confirmation" not in report and "panelSummary" not in report, "Unexpected audit output")
    else:
        require(
            selected
            and set(selected) == set(report["confirmation"])
            and set(report["panelSummary"]) == set(DOMAINS),
            "Unexpected audit populations",
        )
        meta = report["auditInputs"]
        require(
            set(meta) == set(DOMAINS)
            and meta["portrait"]["processed"] == report["independent"]["photos"]
            and meta["ade"]["processed"] == report["counts"]["ade"]["audit"],
            "Wrong audit sizes",
        )
        for d, stats in meta.items():
            require(
                stats["processed"] == sum(stats["providerCounts"].values())
                and 0 < stats["groups"] <= stats["eligible"] <= stats["processed"]
                and len(stats["supportDigest"]) == 64,
                "Incomplete feature extraction",
            )
            by_key = report["confirmation"]
            if set(selected) == set(CLASSES):
                require(
                    sum(q["proxy"]["sets"][d]["regions"] for q in by_key.values()) == stats["regions"],
                    "Mismatched region count",
                )
        parity = report["runtimeParity"]
        require(
            parity["lock"] == old.sha(lock) and set(parity["development"]) == set(DOMAINS),
            "Missing parity evidence",
        )
        for records in parity["development"].values():
            require(
                set(records) == set(CLASSES)
                and all(
                    r["frames"] == 4
                    and 0 <= r["cellMax"] < 2e-5
                    and 0 <= r["referenceMax"] < 0.001
                    and 0 <= r["projectionMax"] < 0.001
                    for r in records.values()
                ),
                "Runtime parity failed",
            )
        for domain, stats in report["panelSummary"].items():
            require(
                set(stats["classes"]) == set(selected)
                and stats["images"] + stats["repeatedRows"] == sum(stats["classes"].values()),
                "Panel overlap not accounted for",
            )
            require(
                sum(stats["aethon"].values()) == stats["images"] == stats["checkedOwnerFrames"]
                and len(stats["worker"]) == 64,
                "Missing worker revision",
            )
            for model in ("ade2", "objects", "material"):
                require(
                    stats["instances"][model] == stats["images"] and stats["providers"][model],
                    "Incomplete real panel",
                )
        for key, item in report["confirmation"].items():
            both(item["proxy"], audit=True)
            require(set(item["panel"]) == set(DOMAINS), "Incomplete panel")
            for domain, actual in item["panel"].items():
                full = item["proxy"]["sets"][domain]
                extra = item["descriptive"][domain]
                parts = extra["byArea"]
                require(
                    extra["all"]["rows"] == full["regions"] == sum(r["rows"] for r in parts.values())
                    and extra["all"]["groups"] == full["groups"]
                    and parts["referenceUnavailable"]["rows"] == full["regions"] - full["use"]
                    and parts["smallOrMissing"]["rows"] == full["use"] - full["covered"],
                    "Invalid descriptive strata",
                )
                for details in (*parts.values(), extra["all"]):
                    if details["groups"] < 6:
                        require(len(details) == 2, "Tiny strata must have counts only")
                    else:
                        require(
                            0 <= details["medianAbsoluteError"] <= details["p90AbsoluteError"]
                            and details["benefited"] + details["worsened"] <= details["rows"],
                            "Invalid error description",
                        )
                count = report["panelSummary"][domain]["classes"][key]
                require(
                    count == min(spec["gates"]["panelPerClass"], full["regions"])
                    and all(0 <= actual[name] <= 1 for name in ("meanChangedArea", "histogramOverlap")),
                    "Bad panel diagnostics",
                )
                for method in ("approximation", "owner"):
                    row = actual[method]
                    require(row["regions"] == count, "Panel row count mismatch")
                    check(row, domain, audit=True, panel=True)
                before, after = actual["approximation"], actual["owner"]
                require(
                    before["groups"] == after["groups"]
                    and before["use"] == after["use"]
                    and all(
                        before["controls"][k]["referenceMAE"] == after["controls"][k]["referenceMAE"]
                        for k in CONTROLS
                    ),
                    "Changed comparison",
                )
                require(
                    0 <= actual["meanAbsoluteLumaDrift"] <= actual["maximumLumaDrift"]
                    and before["covered"] + actual["gainedSupport"] - actual["lostSupport"]
                    == after["covered"],
                    "Invalid panel drift",
                )
                require(actual["passed"] == after["passed"], "Panel decision mismatch")
            require(
                item["passed"]
                == (item["proxy"]["passed"] and all(x["passed"] for x in item["panel"].values())),
                "Confirmation discrepancy",
            )
    return dict(
        selected=selected,
        audited=report["audited"],
        accepted=[k for k, x in report.get("confirmation", {}).items() if x["passed"]],
        enabled=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path, nargs="?", default=HERE / "thor16_validation.json")
    print(verify(old.load(cli.parse_args().report)))
