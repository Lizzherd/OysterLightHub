"""Recompute gates from the aggregate report. No local images or GPU needed."""

import argparse
from pathlib import Path

import numpy as np
from thor15_data import CLASSES, HERE, INDEX, PLAN, old, plan, require
from thor15_metrics import CONTROLS, DOMAINS


def check(record, *, audit=False):
    cut = plan()["decision"]
    require(set(record["sets"]) == set(DOMAINS), "Expected two domains")
    for domain, row in record["sets"].items():
        prefix = "Portrait" if domain == "portrait" else "Public"
        flags = dict(enoughGroups=row["groups"] >= cut["minimum" + prefix + "Groups"])
        if not row["groups"]:
            require(not row["passed"] and row["minimum"] == -1e6, "Empty domain cannot qualify")
            continue
        require(set(row["controls"]) == set(CONTROLS), "Missing control")
        gains = []
        for name, control in row["controls"].items():
            gain = old.change(np.array(row["MAE"]), np.array(control["referenceMAE"]))
            score = float(np.mean(gain))
            quantile = float(
                old.change(np.array(row["pinball"]), np.array(control["referencePinball"])).mean()
            )
            require(
                len(gain) == (5 if domain == "portrait" else 4)
                and np.allclose(gain, control["targetGain"])
                and np.isclose(score, control["meanGain"])
                and np.isclose(quantile, control["meanPinballGain"]),
                "Inconsistent change",
            )
            gains.append(score)
            flags[name + "Mean"] = score >= cut["min" + prefix + "MAEGainPct"]
            flags[name + "Luma"] = float(gain[0]) >= cut["min" + prefix + "LumaGainPct"]
            flags[name + "Pinball"] = quantile >= cut["minMeanPinballGainPct"]
            flags[name + "Targets"] = float(gain.min()) >= cut["minIndividualGainPct"]
            if audit and name == "1.4.0":
                flags["paired95"] = control["paired95"][0] > 0
        require(
            flags == row["checks"]
            and all(flags.values()) == row["passed"]
            and np.isclose(min(gains), row["minimum"]),
            "Inconsistent gate",
        )
    require(
        all(v["passed"] for v in record["sets"].values()) == record["passed"]
        and np.isclose(record["score"], min(v["minimum"] for v in record["sets"].values())),
        "Invalid selection score",
    )


def verify(report):
    spec = plan()
    cfg = spec["training"]
    lock = report["lock"]
    fit = report["fitting"]
    require(
        not report["enabled"] and report["protocol"] == spec and report["version"] == spec["id"],
        "Research only",
    )
    require(
        fit["plan"] == PLAN
        and fit["index"] == INDEX
        and lock["manifest"] == report["manifest"]
        and lock["trained"] == old.sha(fit)
        and lock["development"] == old.sha(report["development"]),
        "Incorrect lock",
    )
    for mode in cfg["models"]:
        history = fit["trace"][mode]
        require(
            [t["seed"] for t in history] == cfg["seeds"]
            and all(
                t["maximumExportGap"] < 1e-4 and len(t["lossAndAttention"]) == cfg["epochs"]
                for t in history
            ),
            "Fit history changed",
        )
    expected = {f"{key}-{s:.2f}" for key in cfg["models"] for s in cfg["blend"]}
    selected = {}
    for name in CLASSES:
        options = report["development"][name]
        require(set(options) == expected, "Missing candidate")
        for row in options.values():
            check(row)
        ok = [k for k, r in options.items() if r["passed"]]
        if ok:
            selected[name] = max(ok, key=lambda k: options[k]["score"])
    require(lock["selected"] == selected, "Selected candidate changed")
    if report["audited"]:
        require(selected and set(report["audit"]) == set(selected), "Wrong audit candidates")
        for row in report["audit"].values():
            check(row, audit=True)
    else:
        require("audit" not in report, "Unsealed results")
    return dict(
        selected=selected,
        audited=report["audited"],
        accepted=[name for name, row in report.get("audit", {}).items() if row["passed"]],
        enabled=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path, nargs="?", default=HERE / "thor15_validation.json")
    print(verify(old.load(cli.parse_args().report)))
