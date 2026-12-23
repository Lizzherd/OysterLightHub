"""One confirmation per sealed alert and a separate paired baseline audit.

These results are image-level prompts. No segmentation change is measured.
Budgets account for misses, class-specific support and posting accounts.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pyrois_occ_fit as fit
from pyrois_review_audit import gates, metric

CODES = ("control", "held", "worn", "hand", "multiple")
PROVIDER = ("bare", "beard", "blocked", "mask")


def rates(rows, votes, author):
    grouped = [
        ((r["account"] if author else i), v)
        for i, (r, v) in enumerate(zip(rows, votes, strict=True))
    ]
    out = metric(grouped)
    if not author:
        out.pop("accounts")
        out.pop("accountRate")
    return out


def classify(rows, votes, cos):
    classes = CODES if cos else PROVIDER
    predicates = {k: (lambda r, i=i: r["label"] == i) for i, k in enumerate(classes)}
    predicates["positive"] = lambda r: r["label"] >= (1 if cos else 2)
    predicates["negative"] = lambda r: r["label"] < (1 if cos else 2)
    scores = {}
    for key, allowed in predicates.items():
        idx = [i for i, r in enumerate(rows) if allowed(r)]
        scores[key] = rates([rows[i] for i in idx], [votes[i] for i in idx], cos)
    return scores


def confirm(root):
    work = root / "pyrois-lab" / fit.DIR
    file = work / "confirmation.json"
    if file.exists():
        raise ValueError("Outcome already recorded")
    seal, params = fit.sealed(work)
    rows, features, meta = fit.cached(work, True)
    parts = np.array([r["part"] for r in rows])
    votes = fit.model.decision(features, params)
    summary = {}
    for label in fit.TEST:
        idx = np.flatnonzero(parts == label)
        group = [rows[i] for i in idx]
        summary[label] = (
            rates(group, votes[idx], False)
            if label == "mask"
            else classify(group, votes[idx], label == "cos")
        )
    per_source = {}
    for source in ("dy", "xhs"):
        idx = [i for i, r in enumerate(rows) if r["part"] == "cos" and r["platform"] == source]
        full = classify([rows[i] for i in idx], votes[idx], True)
        per_source[source] = {k: full[k] for k in ("positive", "negative")}
    check = gates(summary["cos"]["positive"], summary["cos"]["negative"])
    check["maskSupport"] = summary["mask"]["matched"] >= 25
    check["maskSensitivity"] = bool(
        summary["mask"]["frameRate"] is not None and summary["mask"]["frameRate"] >= 0.5
    )
    info = {**fit.read(work / "blind/screen.json")}
    del info["rows"]
    labels = fit.read(work / "blind/labels.json")
    info["visual"] = dict(Counter(map(str, labels)))
    output = {
        "version": fit.model.VERSION,
        "enabled": False,
        "lock": seal,
        "script": fit.digest(Path(__file__)),
        "metrics": fit.digest(Path(__file__).with_name("pyrois_review_audit.py")),
        "features": meta,
        "sourceCounts": info,
        "outcomes": summary,
        "platforms": per_source,
        "gates": check,
        "promising": all(check.values()),
        "scope": "This study of RGB-only face contact alerts uses enriched controls. Only the COS materials are checked by posting account. Aggregated intervals are photo-based Wilson 95%. Repeated subjects, multiple contributors, visual judgement errors, missed face detection and source differences remain possible.",
    }
    fit.write(file, output)
    print("cos", summary["cos"]["positive"], summary["cos"]["negative"])
    print("types", [(k, v["alerts"], v["matched"]) for k, v in summary["cos"].items()])
    print("provider", [(k, v["alerts"], v["matched"]) for k, v in summary["provider_test"].items()])
    print("masks", summary["mask"])
    print("checks", check, flush=True)


def paired(root):
    import pyrois_occ_baseline as base
    import pyrois_review_alert as old
    import pyrois_review_inspect as command

    work = root / "pyrois-lab" / fit.DIR
    dest = work / "paired.json"
    if dest.exists():
        raise ValueError("Paired comparison already completed")
    seal, params = fit.sealed(work)
    report = fit.read(work / "confirmation.json")
    if report["lock"] != seal or report["script"] != fit.digest(Path(__file__)):
        raise ValueError("Changed confirmation code")
    if fit.read(work / "replay/config.json") != base.settings():
        raise ValueError("Baseline dependency drift")
    rows, features, _ = fit.cached(work, True)
    # Reconstruct the predeclared cohort without reading model output classes.
    cases = {r["index"]: r for r in base.records(root)}
    mode = command.selected()
    group = []
    a = []
    b = []
    paired_keys = []
    for i, row in enumerate(rows):
        if row["part"] != "cos":
            continue
        case = cases[row["i"]]
        if (
            row["label"] != case["label"]
            or row["account"] != case["author"]
            or row["sha"] != case["entry"]["sha"]
        ):
            raise ValueError("Pairing mismatch")
        v = base.load(root, case)
        ex = base.example(root, case)
        if str(v.get("state", "absent")) != "ok":
            prev = None
        else:
            result = old.decisions(ex["rgb"], v)
            prev = result[mode] if result is not None else None
        fresh = bool(fit.model.decision(features[i : i + 1], params)[0])
        group.append(row)
        a.append(prev)
        b.append(fresh if prev is not None else None)
        paired_keys.append(
            "missing"
            if prev is None
            else ["silent", "onlyNew", "onlyPrior", "both"][int(prev) * 2 + int(fresh)]
        )
    out = {
        "version": fit.model.VERSION,
        "enabled": False,
        "choice": seal["choice"],
        "prior": old.VERSION,
        "priorRule": mode,
        "confirmation": fit.digest(work / "confirmation.json"),
        "script": fit.digest(Path(__file__)),
        "priorCode": fit.digest(Path(old.__file__)),
        "priorRunner": fit.digest(Path(command.__file__)),
        "old": classify(group, a, True),
        "new": classify(group, b, True),
        "paired": {
            key: dict(
                Counter(
                    v
                    for row, v in zip(group, paired_keys, strict=True)
                    if bool(row["label"]) == target
                )
            )
            for key, target in (("positive", True), ("negative", False))
        },
    }
    fit.write(dest, out)
    print(out["paired"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["confirm", "paired"])
    args = parser.parse_args()
    (confirm if args.phase == "confirm" else paired)(args.root)
