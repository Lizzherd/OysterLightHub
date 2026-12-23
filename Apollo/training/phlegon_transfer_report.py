"""Cross-dataset evaluation for a Phlegon region study frozen on OpenSurfaces."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import phlegon_fit_regions as fit
from phlegon_transfer import BUILDINGS, DATA, RULES, index


def retrieve(root, run, edge, keys, *, extra=None):
    if extra is not None and (not extra or not set(extra).issubset(BUILDINGS["train"])):
        raise ValueError("Expected a nonempty list of new buildings")
    rows, seen, counts = [], set(), Counter()
    for rec in index(root, additional=extra is not None):
        if extra is not None and rec["building"] not in extra:
            continue
        d = json.loads((run / (rec["key"] + ".json")).read_text(encoding="utf8"))
        if (
            d["protocol"] != DATA
            or d["edge"] != edge
            or d["scene"] != rec["group"]
            or d["slot"] != rec["i"]
            or d["direction"] != rec["d"]
            or d["building"] != rec["building"]
            or d["photo"] in seen
        ):
            raise ValueError("View mismatch")
        seen.add(d["photo"])
        counts[d["building"]] += 1
        for row in d["claims"]:
            if row["key"] in keys:
                if (
                    row["kind"] not in ("scene", "instance")
                    or not 0 <= row["hits"] <= row["n"]
                ):
                    raise ValueError("Unexpected material")
                rows.append(
                    dict(
                        row,
                        author=d["scene"],
                        photo=d["photo"],
                        building=d["building"],
                        truth=row["hits"] / row["n"],
                    )
                )
    expected = (
        {k: 2 * BUILDINGS["train"][k] for k in extra}
        if extra is not None
        else {
            k: 2 * n
            for part in ("test", "validation")
            for k, n in BUILDINGS[part].items()
        }
    )
    if dict(counts) != expected:
        raise ValueError("Incomplete transfer set")
    return rows, counts


def basic(rows):
    summary = fit.basic(rows)
    summary["scenes"] = summary.pop("authors")
    return summary


def comparison(rows, base, chosen):
    raw = np.array([r["confidence"] for r in rows])
    pooled = np.array([fit.score(r, base) for r in rows])
    pred = np.array([fit.score(r, chosen) for r in rows])
    orig, simple, test = [fit.metrics(rows, p) for p in (raw, pooled, pred)]
    return dict(
        n=basic(rows),
        raw=orig,
        pooled=simple,
        proposed=test,
        gainVsRaw=100 * (1 - test["brier"] / orig["brier"]),
        gainVsPooled=100 * (1 - test["brier"] / simple["brier"]),
        **fit.paired(rows, raw, pooled, pred),
    )


def evaluate(rows, counts, model, base, edge):
    r = comparison(rows, base, model)
    r.update(
        version=model["version"], protocol=DATA, edge=edge, policy=RULES, frames=counts
    )
    t = r["proposed"]
    raw = r["raw"]
    checks = {
        "scenes": r["n"]["scenes"] >= RULES["minScenes"],
        "gain": r["gainVsRaw"] >= RULES["minGainRaw"],
        "pooled": r["gainVsPooled"] >= RULES["minGainPooled"],
        "lowerBound": r["gainVsRawCI95"][0] > RULES["pairedLowerBound"],
        "coverage": t["trusted"]["mass"]
        >= raw["trusted"]["mass"] * RULES["minTrustedRetention"],
        "trusted": t["trusted"]["precision"] is not None
        and raw["trusted"]["precision"] is not None
        and t["trusted"]["precision"]
        >= raw["trusted"]["precision"] - RULES["maxLossTrustedPrecision"],
        "ece": t["ece"] <= raw["ece"] + RULES["maxECERise"],
    }
    groups = {}
    for field in ("kind", "building", "key"):
        for k in sorted({r[field] for r in rows}):
            subset = [x for x in rows if x[field] == k]
            pre = fit.metrics(subset, [q["confidence"] for q in subset])
            post = fit.metrics(subset, [fit.score(q, model) for q in subset])
            item = basic(subset)
            item.update(before=pre["brier"], after=post["brier"])
            groups[field + "/" + k] = item
            if field == "key" and item["scenes"] >= RULES["commonScenes"]:
                checks[field + "/" + k] = (
                    item["after"] - item["before"] <= RULES["maxIncreaseCommonBrier"]
                )
    gains = [
        100 * (1 - v["after"] / v["before"])
        for n, v in groups.items()
        if n.startswith("building/")
    ]
    checks["buildings"] = (
        len(gains) == 4
        and sum(g > 0 for g in gains) >= RULES["positiveBuildings"]
        and min(gains) >= RULES["minPerBuildingGain"]
    )
    r.update(
        groups=groups,
        failed=[k for k, v in checks.items() if not v],
        passed=all(checks.values()),
    )
    return r


def report(root, data, locked, edge, outfile):
    study = json.loads((locked / "results.json").read_text(encoding="utf8"))
    if (
        study.get("decision") != "transfer-check"
        or not study["audit"]["passed"]
        or fit.digest(locked / "chosen.json") != study["sha"]
        or fit.digest(locked / "pooled.json") != study["pooledSha"]
    ):
        raise ValueError("Locked model and successful audit required")
    chosen = json.loads((locked / "chosen.json").read_text(encoding="utf8"))
    base = json.loads((locked / "pooled.json").read_text(encoding="utf8"))
    rows, counts = retrieve(root, data, edge, chosen["keys"])
    r = evaluate(rows, counts, chosen, base, edge)
    r.update(candidateSha=study["sha"], pooledSha=study["pooledSha"])
    fit.dump(outfile, r)
    print(r["n"], r["gainVsRaw"], r["gainVsPooled"], r["failed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archives", "run", "lock", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--edge", type=int, choices=(704, 1500), default=1500)
    args = p.parse_args()
    report(args.archives, args.run, args.lock, args.edge, args.out)
