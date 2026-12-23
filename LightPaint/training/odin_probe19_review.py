"""Validate Odin's aggregate development results without photographs or weights.

Default: recompute hard gates and selection from the public counts. For the
original experiment, pass --study DIR to also verify dev predictions. No
function reads audit or official examples. --export FILE creates a new file
after verification and never overwrites a prior result.
"""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import odin_probe19_color as color
import odin_probe19_distribution as distribution
import odin_probe19_fit as fit
import odin_probe_fit as base

PUBLIC = Path(__file__).with_name("odin-probe-validation.json")
PLANS = {"1.8.0": base.POLICY, "1.9.0": fit.PLAN, "1.9.1": color.PLAN, "1.9.2": distribution.PLAN}
FOLDERS = {"1.8.0": "fit1", "1.9.0": "fit19", "1.9.1": "color19", "1.9.2": "distribution19"}
FIELDS = [
    "threshold",
    "used",
    "reliable",
    "minPerSign",
    "conflicts",
    "left",
    "right",
    "opposed",
    "opposedCorrect",
]
FORMAT = "OysterLightLab/Odin/DirectionDevelopment/1"
require = fit.require


def pack(m):
    sign, opposed = m["sign"], m["opposed"]
    return [
        m["threshold"],
        sign["used"],
        sign["reliable"],
        m["minPerSign"],
        sign["conflicts"],
        sign["left"],
        sign["right"],
        opposed["n"],
        round((opposed["correct"] or 0) * opposed["n"]),
    ]


def metrics(row, controls, loss, size, strong):
    """Recover each gate, counting rejected views in coverage and recall."""
    require(len(row) == len(FIELDS), "Different threshold columns")
    threshold, used, valid, minority, errors, left, right, opposed, wins = row
    require(
        all(type(a) is int for a in (used, valid, minority, errors, opposed, wins, size, strong))
        and 0 < valid <= used <= size
        and valid <= strong <= size
        and 0 < minority <= valid / 2
        and 0 <= wins <= opposed <= valid
        and 0 <= errors <= valid
        and errors >= opposed - wins
        and 0 <= left <= 1
        and 0 <= right <= 1
        and math.isfinite(loss)
        and loss > 0,
        "Invalid support or side counts",
    )

    # The same two side denominators must explain the balanced and pooled rates.
    def valid_hits(k):
        l, r = k * left, (valid - k) * right
        return (
            abs(round(l) - l) < 1e-8
            and abs(round(r) - r) < 1e-8
            and round(l) + round(r) == valid - errors
        )

    require(valid_hits(minority) or valid_hits(valid - minority), "Incompatible counts and hit rates")
    return dict(
        threshold=threshold,
        minPerSign=minority,
        mae={**controls, "candidate": loss},
        gain=1 - loss / min(controls.values()),
        sign=dict(
            share=used / size,
            evidence=valid / used,
            recall=valid / strong,
            balanced=(left + right) * 0.5,
            accuracy=1 - errors / valid,
            strong=strong,
            used=used,
            reliable=valid,
            conflicts=errors,
        ),
        matchedSignGain=(2 * wins - opposed) / valid,
        opposed=dict(n=opposed, share=opposed / size, correct=wins / opposed if opposed else None),
    )


def failures(metric):
    policy, sign = base.POLICY, metric["sign"]
    checks = {
        "averageGain": metric["gain"] >= policy["minGain"],
        "eachSide": metric["minPerSign"] >= policy["minSupport"],
        "coverage": sign["share"] >= policy["minCoverage"],
        "strongRecall": sign["recall"] >= policy["minRecall"],
        "strongEvidence": sign["evidence"] >= policy["minFidelity"],
        "balancedAccuracy": sign["balanced"] >= policy["minBalanced"],
        "sameRowsGain": metric["matchedSignGain"] >= policy["minComplement"],
        "opposedCoverage": metric["opposed"]["share"] >= policy["minOpposingCoverage"],
        "opposedCorrect": (metric["opposed"]["correct"] or 0.0) > 0.5,
    }
    require(all(checks.values()) == base.qualifies(metric), "Gate code changed")
    return [name for name, passed in checks.items() if not passed]


def short(record, row):
    return dict(branch=record["branch"], epoch=record["epoch"], ordinalMix=record["ordinalMix"], **row)


def summarize(study, controls, size, strong):
    version = study["version"]
    plan = PLANS[version]
    require(study["plan"] == base.checks(plan), "Changed study plan")
    expect = [
        (name, e, mix)
        for name in plan.get("candidate", [0, 1])
        for e in plan["epochs"]
        for mix in plan.get("ordinalMix", [0.0])
    ]
    records = study["experiments"]
    require(
        [(r["branch"], r["epoch"], r["ordinalMix"]) for r in records] == expect,
        "Missing candidate or duplicated epoch",
    )
    ranked, adequate, miss = [], [], {}
    for record in records:
        require([r[0] for r in record["rows"]] == base.POLICY["confidence"], "Threshold set changed")
        last = None
        for row in record["rows"]:
            score = metrics(row, controls, record["mae"], size, strong)
            if last is not None:
                require(
                    all(row[i] <= last[i] for i in [1, 2, 3, 4, 7, 8]), "Non-nested confidence sweep"
                )
            last = row
            record_with_score = short(record, score)
            for name in failures(score):
                miss[name] = miss.get(name, 0) + 1
            if base.qualifies(score):
                ranked.append(record_with_score)
            if (
                score["sign"]["share"] >= base.POLICY["minCoverage"]
                and score["sign"]["recall"] >= base.POLICY["minRecall"]
            ):
                adequate.append(record_with_score)
    require(adequate, "No covered candidate")
    return dict(
        candidates=len(records) * len(base.POLICY["confidence"]),
        qualified=len(ranked),
        selected=max(ranked, key=lambda r: (r["gain"], r["sign"]["share"]), default=None),
        lowestMAE=min(r["mae"] for r in records),
        bestEvidenceWithCoverage=max(adequate, key=lambda r: r["sign"]["evidence"]),
        failures=miss,
    )


def verify(data):
    require(
        data["format"] == FORMAT
        and data["gate"] == base.POLICY
        and base.checks(data["gate"]) == fit.PARENT
        and data["fields"] == FIELDS
        and data["controlDigest"] == base.checks(data["controlValues"]) == fit.CONTROL
        and data["enabled"] is False
        and data["heldoutOpened"] is False,
        "Different parent policy or delivery state",
    )
    train, dev = data["training"], data["development"]
    for group, split, count in [(train, "train", 626), (dev, "dev", 166)]:
        require(
            group["scenes"] == count
            and group["frames"] == 25 * count
            and set(group["buildings"]) == set(base.POLICY["splits"][split])
            and sum(group["buildings"].values()) == count,
            "Changed split",
        )
    require(
        dev["buildings"] == {"memorial": 23, "kingston": 143} and data["strong"] == 1864,
        "Different development examples",
    )
    controls = data["controls"]
    require(
        set(controls) == set(base.CONTROL) and all(0 < v < 1 for v in controls.values()),
        "Invalid controls",
    )
    require([r["version"] for r in data["studies"]] == list(PLANS), "Incomplete version history")
    verdicts = {}
    for study in data["studies"]:
        version = study["version"]
        result = summarize(study, controls, dev["frames"], data["strong"])
        require(study["summary"] == result, "Inconsistent approval summary")
        chosen = result["selected"]
        require(
            study["selected"]
            == (
                {k: chosen[k] for k in ("branch", "epoch", "ordinalMix", "threshold")}
                if chosen
                else None
            ),
            "Different lock",
        )
        if version != "1.8.0":
            simulation = study["diagnostic"]
            require(
                simulation["mae"] == result["lowestMAE"]
                and len(simulation["buildingMAE"]) == 2
                and [r["group"] for r in simulation["buildingMAE"]] == sorted(dev["buildings"]),
                "Wrong diagnostic",
            )
            weighted = (
                sum(dev["buildings"][r["group"]] * r["candidate"] for r in simulation["buildingMAE"])
                / dev["scenes"]
            )
            require(abs(weighted - simulation["mae"]) < 1e-10, "Mismatched building weights")
            for value in simulation["buildingMAE"]:
                require(
                    abs(value["gain"] - (1 - value["candidate"] / min(value[k] for k in base.CONTROL)))
                    < 1e-10,
                    "Inconsistent per-building change",
                )
            ci = simulation["gainCI95"]
            require(
                len(ci) == 2 and all(math.isfinite(a) for a in ci) and ci[0] <= ci[1] <= 1,
                "Bad paired interval",
            )
            require(
                abs(simulation["gain"] - (1 - simulation["mae"] / min(controls.values()))) < 1e-10,
                "Inconsistent average change",
            )
            if version == "1.9.2":
                require(0 < study["weightedTrainingFrames"] < train["frames"], "Invalid weighting count")
            n = len(PLANS[version]["candidate"]) * len(PLANS[version]["seeds"])
            require(
                len(study["runs"]) == n
                and {(r["branch"], r["seed"]) for r in study["runs"]}
                == {
                    (name, seed)
                    for name in PLANS[version]["candidate"]
                    for seed in PLANS[version]["seeds"]
                }
                and all(r["epochs"] == 20 for r in study["runs"]),
                "Missing training runs",
            )
        verdicts[version] = dict(
            thresholdPairs=result["candidates"],
            passed=result["qualified"],
            bestMAE=round(result["lowestMAE"], 7),
            bestEvidence=round(result["bestEvidenceWithCoverage"]["sign"]["evidence"], 6),
        )
    return verdicts


def confidence_diagnostics(raw, predictions, y, ctrl, groups):
    best = min(raw["experiments"], key=lambda r: r["grid"][0]["mae"]["candidate"])
    b, e, m = best["branch"], best["epoch"], best["ordinalMix"]
    pred = predictions[b, e]
    scalar = (1 - m) * pred[:, 0] + m * pred[:, 1]
    stats = base.score(y[:, 0], scalar, ctrl, groups, base.POLICY["confidence"][0], True)
    return dict(
        branch=b,
        epoch=e,
        ordinalMix=m,
        mae=stats["mae"]["candidate"],
        gain=stats["gain"],
        gainCI95=stats["gainCI95"],
        buildingMAE=[
            dict(group=row["group"], **row["mae"], gain=row["gain"]) for row in stats["perBuilding"]
        ],
        allStrong=stats["allStrong"],
    )


def aggregate(folder):
    tx, ty, tg, _, y, groups, ctrl = fit.training_data(folder / "cache", folder / "fit1")
    reweighted = int((distribution.train_weights(tx, ty) > 1).sum())
    del tx
    ref = base.score(y[:, 0], np.zeros(len(y)), ctrl, groups, 0.045)
    size, strong = ref["frames"], ref["sign"]["strong"]
    controls = {k: ref["mae"][k] for k in base.CONTROL}
    out = dict(
        format=FORMAT,
        gate=base.POLICY,
        enabled=False,
        heldoutOpened=False,
        training=fit.fold_stats(tg),
        development=fit.fold_stats(groups),
        fields=FIELDS,
        controls=controls,
        controlDigest=fit.CONTROL,
        controlValues=fit.load(folder / "fit1" / "baselines.json"),
        strong=strong,
        studies=[],
        source="Murmann, Gharbi, Aittala, Durand. A Multi-Illumination Dataset of Indoor Object Appearance. ICCV 2019.",
        url="https://projects.csail.mit.edu/illumination/",
        note="Development only. Scene bootstrap intervals are descriptive after model search. No held-out measurements.",
    )
    for version, plan in PLANS.items():
        path = folder / FOLDERS[version]
        raw = fit.load(path / "development.json")
        record = dict(
            version=version,
            plan=base.checks(plan),
            device=raw["device"],
            torch=raw["torch"],
            peakAllocatedMiB=raw["peakAllocatedMiB"],
            peakReservedMiB=raw["peakReservedMiB"],
            selected=raw["selected"],
            experiments=[],
        )
        if version == "1.8.0":
            record.update(
                epochSeconds=None,
                lastProcessSeconds=raw["seconds"],
                runs=[
                    dict(branch=r["branch"], seed=r["seed"], parameters=r["parameters"], epochs=20)
                    for r in raw["experiments"]
                    if r["epoch"] == 4
                ],
            )
        else:
            require(
                raw["plan"] == plan
                and raw["parent"] == base.POLICY
                and raw["format"] == fit.FORMAT
                and raw["training"] == out["training"]
                and raw["development"] == out["development"]
                and not raw["enabled"]
                and not raw["heldoutOpened"],
                "Unexpected training configuration",
            )
            if version == "1.9.2":
                require(reweighted == raw["weightedTrainingFrames"], "Weighting count mismatch")
                record["weightedTrainingFrames"] = reweighted
            predictions = {}
            record["runs"] = []
            for run in raw["runs"]:
                name, seed = run["branch"], run["seed"]
                require(
                    name in plan["candidate"] and seed in plan["seeds"], "Unknown training seed or run"
                )
                record["runs"].append(
                    dict(
                        branch=name,
                        seed=seed,
                        parameters=run["parameters"],
                        epochs=len(run["epochs"]),
                        loss=[run["epochs"][i - 1]["loss"] for i in plan["epochs"]],
                    )
                )
                for epoch in plan["epochs"]:
                    r = run["epochs"][epoch - 1]
                    key = name, epoch
                    file = path / f"{name}-{seed}-{epoch}.npy"
                    pred = np.load(file, allow_pickle=False)
                    require(
                        sha256(pred.tobytes()).hexdigest() == r["predictions"]
                        and sha256(file.with_suffix(".npz").read_bytes()).hexdigest() == r["weights"],
                        "Modified checkpoint or validation array",
                    )
                    predictions[key] = predictions.get(key, 0) + pred / len(plan["seeds"])
            sweep, choice, dev = fit.rank_grid(y, predictions, ctrl, groups)
            require(
                sweep == raw["experiments"] and choice == raw["selected"] and dev == raw["dev"],
                "Development scores changed",
            )
            record.update(
                epochSeconds=raw["epochSeconds"],
                lastProcessSeconds=raw["lastProcessSeconds"],
                diagnostic=confidence_diagnostics(raw, predictions, y, ctrl, groups),
            )
        for r in raw["experiments"]:
            loss = r["grid"][0]["mae"]["candidate"]
            packed = []
            for m in r["grid"]:
                row = pack(m)
                require(
                    m["mae"] == dict(controls, candidate=loss)
                    and m["sign"]["strong"] == strong
                    and m["frames"] == size,
                    "Different loss or control population",
                )
                calc = metrics(row, controls, loss, size, strong)
                require(
                    base.qualifies(calc) == base.qualifies(m)
                    and abs(calc["matchedSignGain"] - m["matchedSignGain"]) < 1e-10,
                    "Cannot reconstruct gate from aggregate counts",
                )
                packed.append(row)
            record["experiments"].append(
                dict(
                    branch=r["branch"],
                    epoch=r["epoch"],
                    ordinalMix=r.get("ordinalMix", 0.0),
                    mae=loss,
                    rows=packed,
                )
            )
        record["summary"] = summarize(record, controls, size, strong)
        out["studies"].append(record)
    verify(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--report", type=Path, default=PUBLIC)
    opts = parser.parse_args()
    if opts.export and not opts.study:
        parser.error("--export needs the sealed local study")
    data = aggregate(opts.study) if opts.study else fit.load(opts.report)
    print(verify(data))
    if opts.export:
        with opts.export.open("x", encoding="utf8", newline="\n") as dst:
            dst.write(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
